import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_causal_lm import MoondreamCausalLM
from keras_hub.src.models.moondream.moondream_causal_lm_preprocessor import (
    MoondreamCausalLMPreprocessor,
)
from keras_hub.src.models.moondream.moondream_image_converter import (
    MoondreamImageConverter,
)
from keras_hub.src.models.moondream.moondream_tokenizer import (
    MoondreamTokenizer,
)
from keras_hub.src.tests.test_case import TestCase


class MoondreamCausalLMTest(TestCase):
    def setUp(self):
        special = ["<|endoftext|>"]
        special += [f"<|md_reserved_{i}|>" for i in range(20)]
        vocab = special + ["a", "t", "Ġ", "at"]
        tokenizer = MoondreamTokenizer(
            {token: i for i, token in enumerate(vocab)}, ["a t"]
        )
        converter = MoondreamImageConverter(
            view_size=12, patch_size=4, max_crops=2, overlap_margin=1
        )
        self.preprocessor = MoondreamCausalLMPreprocessor(
            tokenizer, converter, sequence_length=18
        )
        self.backbone = MoondreamBackbone(
            vocabulary_size=len(vocab),
            num_layers=2,
            num_heads=2,
            hidden_dim=16,
            intermediate_dim=32,
            image_size=12,
            patch_size=4,
            vision_num_layers=2,
            vision_num_heads=2,
            vision_hidden_dim=8,
            vision_intermediate_dim=16,
            projection_intermediate_dim=16,
            max_crops=2,
        )
        self.init_kwargs = {
            "backbone": self.backbone,
            "preprocessor": self.preprocessor,
        }
        self.data = {
            "images": np.random.randint(0, 256, (2, 20, 30, 3), dtype="uint8"),
            "prompts": ["at", "at at"],
            "responses": ["a", "t"],
        }

    def test_preprocessor_training(self):
        x, y, sample_weight = self.preprocessor(self.data)
        # One start token, nine image tokens, then the text and end token.
        self.assertAllEqual(
            x["token_ids"][0], [0] + [20] * 9 + [24, 21, 0] + [19] * 5
        )
        self.assertAllEqual(x["padding_mask"][0], [1] * 13 + [0] * 5)
        self.assertAllEqual(y[0][9:13], [24, 21, 0, 19])
        self.assertAllEqual(sample_weight[0], [0] * 10 + [1, 1] + [0] * 6)

    def test_preprocessor_generation(self):
        x = self.preprocessor.generate_preprocess(
            {k: self.data[k] for k in ("images", "prompts")}
        )
        self.assertAllEqual(x["padding_mask"][0], [1] * 11 + [0] * 7)
        self.assertEqual(tuple(x["pixel_values"].shape), (2, 3, 12, 12, 3))

    def test_preprocessor_errors(self):
        with self.assertRaisesRegex(ValueError, "image_converter"):
            MoondreamCausalLMPreprocessor(self.preprocessor.tokenizer)
        with self.assertRaisesRegex(ValueError, "room for text"):
            self.preprocessor(self.data, sequence_length=5)

    def test_causal_lm_basics(self):
        self.run_task_test(
            cls=MoondreamCausalLM,
            init_kwargs=self.init_kwargs,
            train_data=(self.data,),
            expected_output_shape=(2, 18, 25),
        )

    def test_cached_generation_matches_full_forward(self):
        model = MoondreamCausalLM(self.backbone)
        inputs = {k: self.data[k] for k in ("images", "prompts")}
        x = self.preprocessor.generate_preprocess(inputs)
        model.compile(sampler="greedy")
        output = model.generate(x, stop_token_ids=None)["token_ids"]
        # Every generated token is the argmax of an uncached forward pass.
        full = {
            **{k: ops.convert_to_tensor(v) for k, v in x.items()},
            "token_ids": ops.convert_to_tensor(output),
            "padding_mask": ops.ones((2, 18), dtype="int32"),
        }
        expected = ops.convert_to_numpy(ops.argmax(model(full), axis=-1))
        for i, start in enumerate((11, 13)):
            self.assertAllEqual(output[i, start:], expected[i, start - 1 : -1])

    def test_generate_strings(self):
        model = MoondreamCausalLM(**self.init_kwargs)
        inputs = {k: self.data[k] for k in ("images", "prompts")}
        output = model.generate(inputs)
        self.assertEqual(len(output), 2)
        self.assertStartsWith(output[0], "at")
        output = model.generate(
            {"images": self.data["images"][0], "prompts": "at"}
        )
        self.assertStartsWith("".join(output), "at")

    def test_generate_stops_at_end_token_only(self):
        model = MoondreamCausalLM(**self.init_kwargs)
        inputs = {"images": self.data["images"], "prompts": ["at", "at"]}
        for token, expected in (("a", "at" + "a" * 7), ("<|endoftext|>", "at")):
            # Make one token the most likely one everywhere.
            bias = np.zeros(self.backbone.vocabulary_size)
            bias[self.preprocessor.tokenizer.token_to_id(token)] = 100.0
            self.backbone.token_embedding.reverse_bias.assign(bias)
            self.assertEqual(model.generate(dict(inputs)), [expected] * 2)

    def test_answer_token_only_allowed_first(self):
        model = MoondreamCausalLM(**self.init_kwargs)
        answer_token_id = self.preprocessor.tokenizer.answer_token_id
        # Make the answer token the most likely one everywhere.
        bias = np.zeros(self.backbone.vocabulary_size)
        bias[answer_token_id] = 100.0
        self.backbone.token_embedding.reverse_bias.assign(bias)
        inputs = {k: self.data[k] for k in ("images", "prompts")}
        x = self.preprocessor.generate_preprocess(inputs)
        x = {k: ops.convert_to_tensor(v) for k, v in x.items()}
        output = ops.convert_to_numpy(model.generate_step(x)["token_ids"])
        for i, start in enumerate((11, 13)):
            self.assertEqual(output[i, start], answer_token_id)
            self.assertNotIn(answer_token_id, output[i, start + 1 :])

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=MoondreamCausalLM,
            init_kwargs=self.init_kwargs,
            input_data=self.preprocessor(self.data)[0],
        )
