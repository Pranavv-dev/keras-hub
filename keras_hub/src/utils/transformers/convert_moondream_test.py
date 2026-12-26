import json
import os
from unittest import mock

import numpy as np
from safetensors.numpy import save_file

from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_image_converter import (
    MoondreamImageConverter,
)
from keras_hub.src.models.moondream.moondream_tokenizer import (
    MoondreamTokenizer,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.transformers import convert_moondream


class ConvertMoondreamTest(TestCase):
    def setUp(self):
        text = {
            "dim": 8,
            "ff_dim": 12,
            "n_layers": 1,
            "vocab_size": 10,
            "n_heads": 2,
        }
        vision = {
            "enc_dim": 4,
            "enc_patch_size": 2,
            "enc_n_layers": 1,
            "enc_ff_dim": 6,
            "enc_n_heads": 2,
            "crop_size": 6,
            "max_crops": 2,
            "overlap_margin": 1,
            "proj_inner_dim": 5,
        }
        region = {
            "dim": 8,
            "coord_feat_dim": 6,
            "coord_out_dim": 7,
            "size_feat_dim": 10,
            "size_out_dim": 14,
            "inner_dim": 9,
        }
        self.config = {
            "model_type": "moondream1",
            "config": {"text": text, "vision": vision, "region": region},
        }

    def _dense(self, name, input_dim, output_dim):
        return {
            f"{name}.weight": (output_dim, input_dim),
            f"{name}.bias": (output_dim,),
        }

    def _norm(self, name, dim):
        return {f"{name}.weight": (dim,), f"{name}.bias": (dim,)}

    def _save_checkpoint(self):
        shapes = {"model.text.wte": (10, 8), "model.vision.pos_emb": (1, 9, 4)}
        shapes.update(self._dense("model.text.lm_head", 8, 10))
        shapes.update(self._norm("model.text.post_ln", 8))
        shapes.update(self._dense("model.vision.patch_emb", 12, 4))
        shapes.update(self._norm("model.vision.post_ln", 4))
        shapes.update(self._dense("model.vision.proj_mlp.fc1", 8, 5))
        shapes.update(self._dense("model.vision.proj_mlp.fc2", 5, 8))
        shapes["model.region.coord_features"] = (1, 3)
        shapes["model.region.size_features"] = (2, 5)
        shapes.update(self._dense("model.region.coord_encoder", 6, 8))
        shapes.update(self._dense("model.region.size_encoder", 10, 8))
        shapes.update(self._dense("model.region.coord_decoder.fc1", 8, 9))
        shapes.update(self._dense("model.region.coord_decoder.fc2", 9, 7))
        shapes.update(self._dense("model.region.size_decoder.fc1", 8, 9))
        shapes.update(self._dense("model.region.size_decoder.fc2", 9, 14))
        for name, dim, ff_dim, norms in (
            ("model.text.blocks.0", 8, 12, ("ln",)),
            ("model.vision.blocks.0", 4, 6, ("ln1", "ln2")),
        ):
            for norm in norms:
                shapes.update(self._norm(f"{name}.{norm}", dim))
            shapes.update(self._dense(f"{name}.attn.qkv", dim, 3 * dim))
            shapes.update(self._dense(f"{name}.attn.proj", dim, dim))
            shapes.update(self._dense(f"{name}.mlp.fc1", dim, ff_dim))
            shapes.update(self._dense(f"{name}.mlp.fc2", ff_dim, dim))
        rng = np.random.default_rng(0)
        weights = {
            k: rng.normal(size=shape).astype("float32")
            for k, shape in shapes.items()
        }
        preset = self.get_temp_dir()
        save_file(weights, os.path.join(preset, "model.safetensors"))
        with open(os.path.join(preset, "config.json"), "w") as f:
            json.dump(self.config, f)
        return preset, weights

    def test_convert_weights(self):
        preset, weights = self._save_checkpoint()
        backbone = MoondreamBackbone.from_preset(preset)
        # Every weight is used, and none is left at its initial value.
        self.assertEqual(
            backbone.count_params(), sum(w.size for w in weights.values())
        )
        expected = sorted(np.sum(w) for w in weights.values())
        actual = sum(float(np.sum(np.array(w))) for w in backbone.get_weights())
        self.assertAllClose(actual, sum(expected), atol=1e-3)

        qkv = weights["model.text.blocks.0.attn.qkv.weight"]
        kernel = backbone.transformer_layers[0].attention.key_dense.kernel
        self.assertAllClose(np.reshape(kernel, (8, 8)), qkv[8:16].T)

    def test_released_config(self):
        config = convert_moondream.convert_backbone_config({"config": {}})
        self.assertEqual(config["vocabulary_size"], 51200)
        self.assertEqual(config["num_layers"], 24)
        self.assertEqual(config["vision_num_layers"], 27)

    def test_unsupported_configs(self):
        self.config["config"]["text"]["group_size"] = 128
        with self.assertRaisesRegex(ValueError, "Quantized"):
            convert_moondream.convert_backbone_config(self.config)

    def test_image_converter(self):
        preset, _ = self._save_checkpoint()
        converter = MoondreamImageConverter.from_preset(preset)
        self.assertEqual(converter.view_size, 6)
        self.assertEqual(converter.overlap_margin, 1)

    def test_tokenizer_ignores_outdated_file(self):
        preset, _ = self._save_checkpoint()
        with open(os.path.join(preset, "tokenizer.json"), "w") as f:
            json.dump({"model": {"vocab": {"old": 0}, "merges": []}}, f)
        special = ["<|endoftext|>"]
        special += [f"<|md_reserved_{i}|>" for i in range(20)]
        vocab = {t: i for i, t in enumerate(special + ["a", "t", "at"])}
        config = {
            "added_tokens": [{"content": token} for token in special],
            "model": {"vocab": vocab, "merges": [["a", "t"]]},
        }
        with mock.patch.object(
            convert_moondream, "load_json", return_value=config
        ) as load_json:
            tokenizer = MoondreamTokenizer.from_preset(preset)
        load_json.assert_called_once_with(
            "hf://moondream/starmie-v1", "tokenizer.json"
        )
        self.assertAllEqual(tokenizer("at<|md_reserved_5|>"), [23, 6])
