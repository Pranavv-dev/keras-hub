import keras
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.backbone import Backbone
from keras_hub.src.models.moondream.moondream_layers import (
    MoondreamDecoderBlock,
)
from keras_hub.src.models.moondream.moondream_layers import MoondreamEmbedding
from keras_hub.src.models.moondream.moondream_layers import MoondreamRegionHead
from keras_hub.src.models.moondream.moondream_vision_encoder import (
    MoondreamVisionEncoder,
)


@keras_hub_export("keras_hub.models.MoondreamBackbone")
class MoondreamBackbone(Backbone):
    """Moondream2 vision-language backbone.

    The token sequence is one start token, `image_sequence_length` image
    placeholder tokens, and then the text. The placeholders are replaced by the
    encoded image. The start token and the image attend to each other in both
    directions, and the text is causal.

    Args:
        vocabulary_size: int. The size of the token vocabulary.
        num_layers: int. The number of text decoder layers.
        num_heads: int. The number of text attention heads.
        hidden_dim: int. The width of the text decoder.
        intermediate_dim: int. The MLP width of the text decoder.
        image_size: int. The height and width of each image view.
        patch_size: int. The height and width of each image patch.
        vision_num_layers: int. The number of vision encoder layers.
        vision_num_heads: int. The number of vision attention heads.
        vision_hidden_dim: int. The width of the vision encoder.
        vision_intermediate_dim: int. The MLP width of the vision encoder.
        projection_intermediate_dim: int. The MLP width of the projection from
            the vision encoder to the text decoder.
        max_crops: int. The number of local crops, after padding.
        region_intermediate_dim: int. The MLP width of the head that reads and
            writes coordinates and box sizes. If `None`, there is no such head,
            and the model cannot detect or point at objects.
        region_num_bins: int. The number of steps per coordinate and size.
        coordinate_feature_dim: int. The number of coordinate features.
        size_feature_dim: int. The number of box size features.
        rotary_percentage: float. The share of each text attention head that
            uses rotary embeddings.
        rope_max_wavelength: int. The maximum rotary wavelength.
        layer_norm_epsilon: float. The layer normalization epsilon.
        dtype: string or `keras.mixed_precision.DTypePolicy`. The dtype to use
            for model computations and weights.

    Example:
    ```python
    # Randomly initialized Moondream backbone with a custom config.
    model = keras_hub.models.MoondreamBackbone(
        vocabulary_size=1000,
        num_layers=2,
        num_heads=4,
        hidden_dim=64,
        intermediate_dim=128,
        image_size=42,
        patch_size=14,
        vision_num_layers=2,
        vision_num_heads=2,
        vision_hidden_dim=32,
        vision_intermediate_dim=64,
        projection_intermediate_dim=128,
        max_crops=1,
    )
    # One start token, nine image tokens, and five text tokens. The merge
    # weights use the only crop as it is.
    input_data = {
        "pixel_values": np.random.uniform(size=(1, 2, 42, 42, 3)),
        "crop_row_weights": np.eye(3)[None, None],
        "crop_column_weights": np.eye(3)[None, None],
        "token_ids": np.ones(shape=(1, 15), dtype="int32"),
        "padding_mask": np.ones(shape=(1, 15), dtype="int32"),
    }
    model(input_data)

    # Pretrained Moondream backbone.
    model = keras_hub.models.MoondreamBackbone.from_preset(
        "hf://vikhyatk/moondream2"
    )
    ```
    """

    def __init__(
        self,
        vocabulary_size,
        num_layers,
        num_heads,
        hidden_dim,
        intermediate_dim,
        image_size,
        patch_size,
        vision_num_layers,
        vision_num_heads,
        vision_hidden_dim,
        vision_intermediate_dim,
        projection_intermediate_dim,
        max_crops=12,
        region_intermediate_dim=None,
        region_num_bins=1024,
        coordinate_feature_dim=256,
        size_feature_dim=512,
        rotary_percentage=0.5,
        rope_max_wavelength=10000,
        layer_norm_epsilon=1e-5,
        dtype=None,
        **kwargs,
    ):
        # === Layers ===
        self.token_embedding = MoondreamEmbedding(
            vocabulary_size, hidden_dim, dtype=dtype, name="token_embedding"
        )
        self.vision_encoder = MoondreamVisionEncoder(
            image_size=image_size,
            patch_size=patch_size,
            num_layers=vision_num_layers,
            num_heads=vision_num_heads,
            hidden_dim=vision_hidden_dim,
            intermediate_dim=vision_intermediate_dim,
            projection_intermediate_dim=projection_intermediate_dim,
            output_dim=hidden_dim,
            layer_norm_epsilon=layer_norm_epsilon,
            dtype=dtype,
            name="vision_encoder",
        )
        grid_size = self.vision_encoder.grid_size
        image_sequence_length = self.vision_encoder.num_patches
        self.transformer_layers = [
            MoondreamDecoderBlock(
                num_heads=num_heads,
                intermediate_dim=intermediate_dim,
                rotary_dim=int(hidden_dim // num_heads * rotary_percentage),
                prefix_length=1 + image_sequence_length,
                rope_max_wavelength=rope_max_wavelength,
                layer_norm_epsilon=layer_norm_epsilon,
                dtype=dtype,
                name=f"transformer_layer_{i}",
            )
            for i in range(num_layers)
        ]
        self.layer_norm = keras.layers.LayerNormalization(
            epsilon=layer_norm_epsilon, dtype=dtype, name="sequence_output_norm"
        )

        # === Functional Model ===
        weights_shape = (max_crops, grid_size, grid_size)
        pixel_value_input = keras.Input(
            shape=(1 + max_crops, image_size, image_size, 3),
            name="pixel_values",
        )
        row_weight_input = keras.Input(
            shape=weights_shape, name="crop_row_weights"
        )
        column_weight_input = keras.Input(
            shape=weights_shape, name="crop_column_weights"
        )
        token_id_input = keras.Input(
            shape=(None,), dtype="int32", name="token_ids"
        )
        padding_mask_input = keras.Input(
            shape=(None,), dtype="int32", name="padding_mask"
        )
        image_embeddings = self.vision_encoder(
            pixel_value_input, row_weight_input, column_weight_input
        )
        x = self.token_embedding(token_id_input)
        x = ops.concatenate(
            (x[:, :1], image_embeddings, x[:, 1 + image_sequence_length :]),
            axis=1,
        )
        for transformer_layer in self.transformer_layers:
            x = transformer_layer(x, padding_mask=padding_mask_input)
        x = self.layer_norm(x)
        super().__init__(
            inputs={
                "pixel_values": pixel_value_input,
                "crop_row_weights": row_weight_input,
                "crop_column_weights": column_weight_input,
                "token_ids": token_id_input,
                "padding_mask": padding_mask_input,
            },
            outputs=x,
            dtype=dtype,
            **kwargs,
        )

        # The region head is only used by `MoondreamCausalLM.detect()` and
        # `MoondreamCausalLM.point()`, so it is not part of the graph above.
        self.region_head = None
        if region_intermediate_dim is not None:
            region_head = MoondreamRegionHead(
                region_intermediate_dim,
                num_bins=region_num_bins,
                coordinate_feature_dim=coordinate_feature_dim,
                size_feature_dim=size_feature_dim,
                # `fit()` has no loss for it.
                trainable=False,
                dtype=dtype,
                name="region_head",
            )
            region_head.build((None, hidden_dim))
            self.region_head = region_head

        # === Config ===
        self.vocabulary_size = vocabulary_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.vision_num_layers = vision_num_layers
        self.vision_num_heads = vision_num_heads
        self.vision_hidden_dim = vision_hidden_dim
        self.vision_intermediate_dim = vision_intermediate_dim
        self.projection_intermediate_dim = projection_intermediate_dim
        self.max_crops = max_crops
        self.region_intermediate_dim = region_intermediate_dim
        self.region_num_bins = region_num_bins
        self.coordinate_feature_dim = coordinate_feature_dim
        self.size_feature_dim = size_feature_dim
        self.rotary_percentage = rotary_percentage
        self.rope_max_wavelength = rope_max_wavelength
        self.layer_norm_epsilon = layer_norm_epsilon
        self.image_sequence_length = image_sequence_length

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "hidden_dim": self.hidden_dim,
                "intermediate_dim": self.intermediate_dim,
                "image_size": self.image_size,
                "patch_size": self.patch_size,
                "vision_num_layers": self.vision_num_layers,
                "vision_num_heads": self.vision_num_heads,
                "vision_hidden_dim": self.vision_hidden_dim,
                "vision_intermediate_dim": self.vision_intermediate_dim,
                "projection_intermediate_dim": self.projection_intermediate_dim,
                "max_crops": self.max_crops,
                "region_intermediate_dim": self.region_intermediate_dim,
                "region_num_bins": self.region_num_bins,
                "coordinate_feature_dim": self.coordinate_feature_dim,
                "size_feature_dim": self.size_feature_dim,
                "rotary_percentage": self.rotary_percentage,
                "rope_max_wavelength": self.rope_max_wavelength,
                "layer_norm_epsilon": self.layer_norm_epsilon,
            }
        )
        return config
