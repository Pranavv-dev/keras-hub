import math

import keras
from keras import ops

from keras_hub.src.layers.modeling.rotary_embedding import RotaryEmbedding
from keras_hub.src.layers.modeling.transformer_layer_utils import (
    compute_causal_mask,
)


class MoondreamEmbedding(keras.layers.ReversibleEmbedding):
    """Token embedding with a separate, biased output projection."""

    def __init__(self, input_dim, output_dim, tie_weights=False, **kwargs):
        super().__init__(
            input_dim, output_dim, tie_weights=tie_weights, **kwargs
        )

    def build(self, input_shape=None):
        super().build(input_shape)
        self.reverse_bias = self.add_weight(
            shape=(self.input_dim,), initializer="zeros", name="reverse_bias"
        )

    def _add_bias(self, outputs, reverse):
        if not reverse:
            return outputs
        return outputs + ops.cast(self.reverse_bias, outputs.dtype)

    def call(self, inputs, reverse=False):
        return self._add_bias(super().call(inputs, reverse=reverse), reverse)

    def quantized_call(self, inputs, reverse=False):
        outputs = super().quantized_call(inputs, reverse=reverse)
        return self._add_bias(outputs, reverse)

    @property
    def variable_serialization_spec(self):
        spec = super().variable_serialization_spec
        return {k: [*v, "reverse_bias"] for k, v in spec.items()}


class MoondreamAttention(keras.layers.Layer):
    """Multi-head self-attention with optional partial RoPE and caching.

    Args:
        num_heads: int. The number of attention heads.
        rotary_dim: int. How many leading features of each head are rotated.
            `0` disables rotary embeddings, as in the vision encoder.
        rope_max_wavelength: int. The maximum rotary wavelength.
    """

    def __init__(
        self, num_heads, rotary_dim=0, rope_max_wavelength=10000, **kwargs
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.rotary_dim = rotary_dim
        self.rope_max_wavelength = rope_max_wavelength

    def build(self, inputs_shape):
        hidden_dim = inputs_shape[-1]
        self.head_dim = hidden_dim // self.num_heads
        projection_shape = (None, self.num_heads, self.head_dim)
        for name in ("query", "key", "value"):
            dense = keras.layers.EinsumDense(
                "bqm,mnh->bqnh",
                output_shape=projection_shape,
                bias_axes="nh",
                dtype=self.dtype_policy,
                name=name,
            )
            dense.build(inputs_shape)
            setattr(self, f"{name}_dense", dense)
        self.output_dense = keras.layers.EinsumDense(
            "bqnh,nhm->bqm",
            output_shape=(None, hidden_dim),
            bias_axes="m",
            dtype=self.dtype_policy,
            name="attention_output",
        )
        self.output_dense.build((None, *projection_shape))
        if self.rotary_dim:
            self.rotary_embedding = RotaryEmbedding(
                max_wavelength=self.rope_max_wavelength,
                dtype=self.dtype_policy,
                name="rotary_embedding",
            )
        self.softmax = keras.layers.Softmax(dtype="float32", name="softmax")
        self.built = True

    def _rotate(self, x, start_index):
        if not self.rotary_dim:
            return x
        rotated = self.rotary_embedding(
            x[..., : self.rotary_dim], start_index=start_index
        )
        return ops.concatenate((rotated, x[..., self.rotary_dim :]), axis=-1)

    def call(self, x, attention_mask=None, cache=None, cache_update_index=0):
        query = self._rotate(self.query_dense(x), cache_update_index)
        key = self._rotate(self.key_dense(x), cache_update_index)
        value = self.value_dense(x)
        if cache is not None:
            start = [0, cache_update_index, 0, 0]
            key = ops.slice_update(cache[:, 0, ...], start, key)
            value = ops.slice_update(cache[:, 1, ...], start, value)
            cache = ops.stack((key, value), axis=1)

        scores = ops.einsum("bqnh,bknh->bnqk", query, key)
        scores = scores / ops.cast(self.head_dim**0.5, scores.dtype)
        if attention_mask is not None:
            attention_mask = attention_mask[:, None, :, :]
        weights = self.softmax(scores, mask=attention_mask)
        weights = ops.cast(weights, self.compute_dtype)
        x = self.output_dense(ops.einsum("bnqk,bknh->bqnh", weights, value))
        return x if cache is None else (x, cache)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_heads": self.num_heads,
                "rotary_dim": self.rotary_dim,
                "rope_max_wavelength": self.rope_max_wavelength,
            }
        )
        return config


class MoondreamMLP(keras.layers.Layer):
    """Two dense layers with an approximate GELU in between."""

    def __init__(self, intermediate_dim, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.intermediate_dim = intermediate_dim
        self.output_dim = output_dim

    def build(self, inputs_shape):
        self.dense_1 = keras.layers.Dense(
            self.intermediate_dim, dtype=self.dtype_policy, name="dense_1"
        )
        self.dense_1.build(inputs_shape)
        self.dense_2 = keras.layers.Dense(
            self.output_dim, dtype=self.dtype_policy, name="dense_2"
        )
        self.dense_2.build((*inputs_shape[:-1], self.intermediate_dim))
        self.built = True

    def call(self, x):
        x = keras.activations.gelu(self.dense_1(x), approximate=True)
        return self.dense_2(x)

    def compute_output_shape(self, inputs_shape):
        return (*inputs_shape[:-1], self.output_dim)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "intermediate_dim": self.intermediate_dim,
                "output_dim": self.output_dim,
            }
        )
        return config


class MoondreamVisionBlock(keras.layers.Layer):
    """Pre-norm transformer encoder block."""

    def __init__(
        self, num_heads, intermediate_dim, layer_norm_epsilon=1e-5, **kwargs
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.intermediate_dim = intermediate_dim
        self.layer_norm_epsilon = layer_norm_epsilon

    def build(self, inputs_shape):
        self.attention_norm = keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name="attention_norm",
        )
        self.attention_norm.build(inputs_shape)
        self.attention = MoondreamAttention(
            self.num_heads, dtype=self.dtype_policy, name="attention"
        )
        self.attention.build(inputs_shape)
        self.mlp_norm = keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name="mlp_norm",
        )
        self.mlp_norm.build(inputs_shape)
        self.mlp = MoondreamMLP(
            self.intermediate_dim,
            inputs_shape[-1],
            dtype=self.dtype_policy,
            name="mlp",
        )
        self.mlp.build(inputs_shape)
        self.built = True

    def call(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_heads": self.num_heads,
                "intermediate_dim": self.intermediate_dim,
                "layer_norm_epsilon": self.layer_norm_epsilon,
            }
        )
        return config


class MoondreamDecoderBlock(keras.layers.Layer):
    """Parallel attention and MLP block with a bidirectional prefix.

    The first `prefix_length` positions (the start token and the image) attend
    to each other in both directions. Later positions are causal.
    """

    def __init__(
        self,
        num_heads,
        intermediate_dim,
        rotary_dim,
        prefix_length,
        rope_max_wavelength=10000,
        layer_norm_epsilon=1e-5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.intermediate_dim = intermediate_dim
        self.rotary_dim = rotary_dim
        self.prefix_length = prefix_length
        self.rope_max_wavelength = rope_max_wavelength
        self.layer_norm_epsilon = layer_norm_epsilon

    def build(self, inputs_shape):
        self.layer_norm = keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon,
            dtype=self.dtype_policy,
            name="layer_norm",
        )
        self.layer_norm.build(inputs_shape)
        self.attention = MoondreamAttention(
            self.num_heads,
            rotary_dim=self.rotary_dim,
            rope_max_wavelength=self.rope_max_wavelength,
            dtype=self.dtype_policy,
            name="attention",
        )
        self.attention.build(inputs_shape)
        self.mlp = MoondreamMLP(
            self.intermediate_dim,
            inputs_shape[-1],
            dtype=self.dtype_policy,
            name="mlp",
        )
        self.mlp.build(inputs_shape)
        self.built = True

    def _compute_attention_mask(self, x, padding_mask, cache, index):
        output_length = ops.shape(x)[1]
        input_length = output_length if cache is None else ops.shape(cache)[2]
        mask = compute_causal_mask(
            batch_size=ops.shape(x)[0],
            input_length=input_length,
            output_length=output_length,
            cache_index=index,
        )
        mask = ops.cast(mask, "bool")
        rows = ops.arange(output_length) + index < self.prefix_length
        columns = ops.arange(input_length) < self.prefix_length
        prefix = ops.logical_and(rows[:, None], columns[None, :])
        mask = ops.logical_or(mask, prefix[None, :, :])
        if padding_mask is not None:
            padding_mask = ops.cast(padding_mask, "bool")
            mask = ops.logical_and(mask, padding_mask[:, None, :])
        return mask

    def call(self, x, padding_mask=None, cache=None, cache_update_index=0):
        mask = self._compute_attention_mask(
            x, padding_mask, cache, cache_update_index
        )
        normalized = self.layer_norm(x)
        attention = self.attention(
            normalized,
            attention_mask=mask,
            cache=cache,
            cache_update_index=cache_update_index,
        )
        if cache is not None:
            attention, cache = attention
        x = x + attention + self.mlp(normalized)
        return x if cache is None else (x, cache)

    def compute_output_shape(self, inputs_shape):
        return inputs_shape

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "num_heads": self.num_heads,
                "intermediate_dim": self.intermediate_dim,
                "rotary_dim": self.rotary_dim,
                "prefix_length": self.prefix_length,
                "rope_max_wavelength": self.rope_max_wavelength,
                "layer_norm_epsilon": self.layer_norm_epsilon,
            }
        )
        return config


class MoondreamRegionHead(keras.layers.Layer):
    """Read and write coordinates and box sizes in the text decoder.

    The decoder predicts one number at a time. A coordinate is picked from
    `num_bins` even steps in `[0, 1)`. A width and a height are picked from
    `num_bins` steps between `2**-10` and `1` on a log scale. Each number is
    then encoded with Fourier features, and used as the next input embedding.

    Args:
        intermediate_dim: int. The MLP width of the coordinate and size
            decoders.
        num_bins: int. The number of steps per coordinate and per size.
        coordinate_feature_dim: int. The number of coordinate features.
        size_feature_dim: int. The number of size features.
    """

    def __init__(
        self,
        intermediate_dim,
        num_bins=1024,
        coordinate_feature_dim=256,
        size_feature_dim=512,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.intermediate_dim = intermediate_dim
        self.num_bins = num_bins
        self.coordinate_feature_dim = coordinate_feature_dim
        self.size_feature_dim = size_feature_dim

    def build(self, hidden_states_shape):
        hidden_dim = hidden_states_shape[-1]
        self.coordinate_frequencies = self.add_weight(
            shape=(1, self.coordinate_feature_dim // 2),
            initializer="random_normal",
            name="coordinate_frequencies",
        )
        self.size_frequencies = self.add_weight(
            shape=(2, self.size_feature_dim // 2),
            initializer="random_normal",
            name="size_frequencies",
        )
        self.coordinate_encoder = keras.layers.Dense(
            hidden_dim, dtype=self.dtype_policy, name="coordinate_encoder"
        )
        self.coordinate_encoder.build((None, self.coordinate_feature_dim))
        self.size_encoder = keras.layers.Dense(
            hidden_dim, dtype=self.dtype_policy, name="size_encoder"
        )
        self.size_encoder.build((None, self.size_feature_dim))
        self.coordinate_decoder = MoondreamMLP(
            self.intermediate_dim,
            self.num_bins,
            dtype=self.dtype_policy,
            name="coordinate_decoder",
        )
        self.coordinate_decoder.build(hidden_states_shape)
        self.size_decoder = MoondreamMLP(
            self.intermediate_dim,
            2 * self.num_bins,
            dtype=self.dtype_policy,
            name="size_decoder",
        )
        self.size_decoder.build(hidden_states_shape)
        self.built = True

    def _fourier_features(self, x, frequencies):
        # Low precision would round the coordinates.
        x = ops.matmul(x, ops.cast(frequencies, "float32")) * (2 * math.pi)
        x = ops.concatenate((ops.cos(x), ops.sin(x)), axis=-1)
        return ops.cast(x, self.compute_dtype)

    def encode_coordinate(self, coordinate):
        """Embed `(batch_size, 1)` coordinates."""
        return self.coordinate_encoder(
            self._fourier_features(coordinate, self.coordinate_frequencies)
        )

    def encode_size(self, size):
        """Embed `(batch_size, 2)` widths and heights."""
        return self.size_encoder(
            self._fourier_features(size, self.size_frequencies)
        )

    def decode_coordinate(self, hidden_states):
        """Predict `(batch_size, 1)` coordinates."""
        logits = self.coordinate_decoder(hidden_states)
        bins = ops.argmax(logits, axis=-1, keepdims=True)
        return ops.cast(bins, "float32") / self.num_bins

    def decode_size(self, hidden_states):
        """Predict `(batch_size, 2)` widths and heights."""
        logits = self.size_decoder(hidden_states)
        logits = ops.reshape(logits, (-1, 2, self.num_bins))
        bins = ops.cast(ops.argmax(logits, axis=-1), "float32")
        return ops.power(2.0, bins / (self.num_bins - 1) * 10.0 - 10.0)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "intermediate_dim": self.intermediate_dim,
                "num_bins": self.num_bins,
                "coordinate_feature_dim": self.coordinate_feature_dim,
                "size_feature_dim": self.size_feature_dim,
            }
        )
        return config
