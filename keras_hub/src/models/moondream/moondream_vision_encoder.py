import keras
from keras import ops

from keras_hub.src.layers.modeling.position_embedding import PositionEmbedding
from keras_hub.src.models.moondream.moondream_layers import MoondreamMLP
from keras_hub.src.models.moondream.moondream_layers import MoondreamVisionBlock


class MoondreamVisionEncoder(keras.layers.Layer):
    """Encode a global view and overlapping crops into image tokens.

    Every view goes through the same vision transformer. The crop features are
    then stitched together, without their overlaps, and average pooled back to
    the grid of a single view. Both steps are separable by axis, so they are
    applied as one weighted sum over a fixed number of crops. The weights come
    from the image converter, and are zero for padded crops.

    Args:
        image_size: int. The height and width of each view.
        patch_size: int. The height and width of each patch.
        num_layers: int. The number of transformer blocks.
        num_heads: int. The number of attention heads.
        hidden_dim: int. The width of the transformer.
        intermediate_dim: int. The MLP width of the transformer.
        projection_intermediate_dim: int. The MLP width of the projection.
        output_dim: int. The width of the returned image tokens.
        layer_norm_epsilon: float. The layer normalization epsilon.
    """

    def __init__(
        self,
        image_size,
        patch_size,
        num_layers,
        num_heads,
        hidden_dim,
        intermediate_dim,
        projection_intermediate_dim,
        output_dim,
        layer_norm_epsilon=1e-5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.projection_intermediate_dim = projection_intermediate_dim
        self.output_dim = output_dim
        self.layer_norm_epsilon = layer_norm_epsilon
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size**2

        self.patch_embedding = keras.layers.Conv2D(
            hidden_dim,
            patch_size,
            strides=patch_size,
            data_format="channels_last",
            dtype=self.dtype_policy,
            name="patch_embedding",
        )
        self.position_embedding = PositionEmbedding(
            self.num_patches,
            dtype=self.dtype_policy,
            name="position_embedding",
        )
        self.blocks = [
            MoondreamVisionBlock(
                num_heads,
                intermediate_dim,
                layer_norm_epsilon=layer_norm_epsilon,
                dtype=self.dtype_policy,
                name=f"block_{i}",
            )
            for i in range(num_layers)
        ]
        self.layer_norm = keras.layers.LayerNormalization(
            epsilon=layer_norm_epsilon,
            dtype=self.dtype_policy,
            name="layer_norm",
        )
        self.projection = MoondreamMLP(
            projection_intermediate_dim,
            output_dim,
            dtype=self.dtype_policy,
            name="projection",
        )

    def build(
        self,
        pixel_values_shape,
        crop_row_weights_shape,
        crop_column_weights_shape,
    ):
        features_shape = (None, self.num_patches, self.hidden_dim)
        self.patch_embedding.build(
            (None, self.image_size, self.image_size, pixel_values_shape[-1])
        )
        self.position_embedding.build(features_shape)
        for block in self.blocks:
            block.build(features_shape)
        self.layer_norm.build(features_shape)
        self.projection.build((None, self.num_patches, 2 * self.hidden_dim))
        self.built = True

    def call(self, pixel_values, crop_row_weights, crop_column_weights):
        num_views = pixel_values.shape[1]
        x = ops.reshape(pixel_values, (-1, *pixel_values.shape[2:]))
        x = self.patch_embedding(x)
        x = ops.reshape(x, (-1, self.num_patches, self.hidden_dim))
        x = x + self.position_embedding(x)
        for block in self.blocks:
            x = block(x)
        x = self.layer_norm(x)

        x = ops.reshape(
            x,
            (-1, num_views, self.grid_size, self.grid_size, self.hidden_dim),
        )
        crops = ops.einsum(
            "bnyxd,bnry,bncx->brcd",
            x[:, 1:],
            ops.cast(crop_row_weights, x.dtype),
            ops.cast(crop_column_weights, x.dtype),
        )
        x = ops.concatenate((x[:, 0], crops), axis=-1)
        x = ops.reshape(x, (-1, self.num_patches, 2 * self.hidden_dim))
        return self.projection(x)

    def compute_output_shape(
        self,
        pixel_values_shape,
        crop_row_weights_shape,
        crop_column_weights_shape,
    ):
        return (pixel_values_shape[0], self.num_patches, self.output_dim)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "image_size": self.image_size,
                "patch_size": self.patch_size,
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "hidden_dim": self.hidden_dim,
                "intermediate_dim": self.intermediate_dim,
                "projection_intermediate_dim": self.projection_intermediate_dim,
                "output_dim": self.output_dim,
                "layer_norm_epsilon": self.layer_norm_epsilon,
            }
        )
        return config
