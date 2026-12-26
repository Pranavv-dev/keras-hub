"""Convert Moondream2 weights from Hugging Face to KerasHub."""

import numpy as np

from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.utils.preset_utils import load_json

backbone_cls = MoondreamBackbone

# The `tokenizer.json` next to the weights is from an older release. The
# reference code loads this one instead.
TOKENIZER_PRESET = "hf://moondream/starmie-v1"

# `config.json` only stores overrides. These are the defaults of `TextConfig`,
# `VisionConfig` and `RegionConfig` in the `config.py` of the checkpoint.
TEXT_DEFAULTS = {
    "dim": 2048,
    "ff_dim": 8192,
    "n_layers": 24,
    "vocab_size": 51200,
    "n_heads": 32,
}
VISION_DEFAULTS = {
    "enc_dim": 1152,
    "enc_patch_size": 14,
    "enc_n_layers": 27,
    "enc_ff_dim": 4304,
    "enc_n_heads": 16,
    "crop_size": 378,
    "max_crops": 12,
    "overlap_margin": 4,
    "proj_inner_dim": 8192,
}
REGION_DEFAULTS = {
    "coord_feat_dim": 256,
    "coord_out_dim": 1024,
    "size_feat_dim": 512,
    "inner_dim": 8192,
}


def _get_vision_config(transformers_config):
    overrides = transformers_config.get("config", {})
    return {**VISION_DEFAULTS, **overrides.get("vision", {})}


def convert_backbone_config(transformers_config):
    overrides = transformers_config.get("config", {})
    text = {**TEXT_DEFAULTS, **overrides.get("text", {})}
    vision = _get_vision_config(transformers_config)
    region = {**REGION_DEFAULTS, **overrides.get("region", {})}
    if text.get("n_kv_heads", text["n_heads"]) != text["n_heads"]:
        raise ValueError(
            "Moondream checkpoints with grouped query attention are not "
            f"supported. Received: n_heads={text['n_heads']}, "
            f"n_kv_heads={text['n_kv_heads']}"
        )
    if text.get("group_size") is not None:
        raise ValueError(
            "Quantized Moondream checkpoints are not supported. Received: "
            f"group_size={text['group_size']}"
        )
    return {
        "vocabulary_size": text["vocab_size"],
        "num_layers": text["n_layers"],
        "num_heads": text["n_heads"],
        "hidden_dim": text["dim"],
        "intermediate_dim": text["ff_dim"],
        "image_size": vision["crop_size"],
        "patch_size": vision["enc_patch_size"],
        "vision_num_layers": vision["enc_n_layers"],
        "vision_num_heads": vision["enc_n_heads"],
        "vision_hidden_dim": vision["enc_dim"],
        "vision_intermediate_dim": vision["enc_ff_dim"],
        "projection_intermediate_dim": vision["proj_inner_dim"],
        "max_crops": vision["max_crops"],
        "region_intermediate_dim": region["inner_dim"],
        "region_num_bins": region["coord_out_dim"],
        "coordinate_feature_dim": region["coord_feat_dim"],
        "size_feature_dim": region["size_feat_dim"],
    }


def convert_weights(backbone, loader, transformers_config):
    def port(variable, key, hook_fn=None):
        loader.port_weight(variable, f"model.{key}", hook_fn=hook_fn)

    def port_dense(layer, key):
        port(layer.kernel, f"{key}.weight", lambda x, _: np.transpose(x))
        port(layer.bias, f"{key}.bias")

    def port_norm(layer, key):
        port(layer.gamma, f"{key}.weight")
        port(layer.beta, f"{key}.bias")

    def port_mlp(layer, key):
        port_dense(layer.dense_1, f"{key}.fc1")
        port_dense(layer.dense_2, f"{key}.fc2")

    def port_attention(layer, key):
        # The query, key and value projections are stored as one matrix.
        kernels = np.split(loader.get_tensor(f"model.{key}.qkv.weight"), 3)
        biases = np.split(loader.get_tensor(f"model.{key}.qkv.bias"), 3)
        denses = (layer.query_dense, layer.key_dense, layer.value_dense)
        for dense, kernel, bias in zip(denses, kernels, biases):
            dense.kernel.assign(np.reshape(kernel.T, dense.kernel.shape))
            dense.bias.assign(np.reshape(bias, dense.bias.shape))
        port(
            layer.output_dense.kernel,
            f"{key}.proj.weight",
            lambda x, shape: np.reshape(np.transpose(x), shape),
        )
        port(layer.output_dense.bias, f"{key}.proj.bias")

    # === Vision encoder ===
    encoder = backbone.vision_encoder

    def convert_patch_kernel(x, shape):
        # Patches are flattened as `(channels, height, width)`.
        height, width, channels, filters = shape
        x = np.reshape(x, (filters, channels, height, width))
        return np.transpose(x, (2, 3, 1, 0))

    port(
        encoder.patch_embedding.kernel,
        "vision.patch_emb.weight",
        convert_patch_kernel,
    )
    port(encoder.patch_embedding.bias, "vision.patch_emb.bias")
    port(
        encoder.position_embedding.position_embeddings,
        "vision.pos_emb",
        lambda x, _: x[0],
    )
    for i, block in enumerate(encoder.blocks):
        port_norm(block.attention_norm, f"vision.blocks.{i}.ln1")
        port_attention(block.attention, f"vision.blocks.{i}.attn")
        port_norm(block.mlp_norm, f"vision.blocks.{i}.ln2")
        port_mlp(block.mlp, f"vision.blocks.{i}.mlp")
    port_norm(encoder.layer_norm, "vision.post_ln")
    port_mlp(encoder.projection, "vision.proj_mlp")

    # === Text decoder ===
    embedding = backbone.token_embedding
    port(embedding.embeddings, "text.wte")
    port(
        embedding.reverse_embeddings,
        "text.lm_head.weight",
        lambda x, _: np.transpose(x),
    )
    port(embedding.reverse_bias, "text.lm_head.bias")
    for i, layer in enumerate(backbone.transformer_layers):
        port_norm(layer.layer_norm, f"text.blocks.{i}.ln")
        port_attention(layer.attention, f"text.blocks.{i}.attn")
        port_mlp(layer.mlp, f"text.blocks.{i}.mlp")
    port_norm(backbone.layer_norm, "text.post_ln")

    # === Region head ===
    head = backbone.region_head
    port(head.coordinate_frequencies, "region.coord_features")
    port(head.size_frequencies, "region.size_features")
    port_dense(head.coordinate_encoder, "region.coord_encoder")
    port_dense(head.size_encoder, "region.size_encoder")
    port_mlp(head.coordinate_decoder, "region.coord_decoder")
    port_mlp(head.size_decoder, "region.size_decoder")


def convert_tokenizer(cls, preset, **kwargs):
    config = load_json(TOKENIZER_PRESET, "tokenizer.json")
    kwargs.setdefault(
        "unsplittable_tokens",
        [token["content"] for token in config["added_tokens"]],
    )
    return cls(
        vocabulary=config["model"]["vocab"],
        merges=[" ".join(merge) for merge in config["model"]["merges"]],
        **kwargs,
    )


def load_image_converter_config(preset, transformers_config):
    vision = _get_vision_config(transformers_config)
    return {
        "view_size": vision["crop_size"],
        "patch_size": vision["enc_patch_size"],
        "max_crops": vision["max_crops"],
        "overlap_margin": vision["overlap_margin"],
    }
