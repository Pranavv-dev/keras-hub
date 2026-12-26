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
        vocab = special + ["a", "t", "Ġ", "at", *"decpoin"]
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
            region_intermediate_dim=16,
            region_num_bins=32,
            coordinate_feature_dim=4,
            size_feature_dim=6,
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
            expected_output_shape=(2, 18, 32),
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

    def _set_likely_token(self, token):
        """Make one token the most likely one everywhere."""
        bias = np.zeros(self.backbone.vocabulary_size)
        bias[self.preprocessor.tokenizer.token_to_id(token)] = 100.0
        self.backbone.token_embedding.reverse_bias.assign(bias)

    def test_detect_and_point(self):
        model = MoondreamCausalLM(**self.init_kwargs)
        inputs = {"images": self.data["images"], "objects": ["at", "a"]}
        self._set_likely_token("a")
        boxes = model.detect(inputs, max_objects=3)
        points = model.point(inputs, max_objects=3)
        self.assertEqual([x.shape for x in boxes], [(3, 4)] * 2)
        self.assertEqual([x.shape for x in points], [(3, 2)] * 2)
        self.assertAllInRange(points[0], 0.0, 1.0)
        self.assertTrue(np.all(boxes[0][:, 2:] > boxes[0][:, :2]))

        # A single image, and no objects.
        single = {"images": self.data["images"][0], "objects": "at"}
        self.assertAllClose(model.detect(single, max_objects=3), boxes[0])
        self._set_likely_token("<|endoftext|>")
        self.assertEqual(model.detect(single).shape, (0, 4))
        self.assertEqual(model.point(single).shape, (0, 2))

    def test_detect_matches_full_forward(self):
        model = MoondreamCausalLM(**self.init_kwargs)
        self._set_likely_token("a")
        image = self.data["images"][:1]
        points = model.point({"images": image, "objects": ["at"]}, 2)[0]

        # Predict the first point again, without a cache.
        prompt = "<|md_reserved_0|>point<|md_reserved_1|> at<|md_reserved_2|>"
        x = self.preprocessor.generate_preprocess(
            {"images": image, "prompts": [prompt]}, sequence_length=32
        )
        x = {k: ops.convert_to_tensor(v) for k, v in x.items()}
        length = int(ops.sum(ops.cast(x["padding_mask"], "int32")))
        embeddings = self.backbone.vision_encoder(
            x["pixel_values"], x["crop_row_weights"], x["crop_column_weights"]
        )
        hidden = model._embed(x["token_ids"][:, :length], embeddings)
        head = self.backbone.region_head
        for expected in points[0]:
            output = hidden
            for layer in self.backbone.transformer_layers:
                output = layer(output)
            value = head.decode_coordinate(output[:, -1])
            self.assertAllClose(value[0, 0], expected)
            hidden = ops.concatenate(
                (hidden, head.encode_coordinate(value)[:, None]), axis=1
            )

    def test_detect_errors(self):
        model = MoondreamCausalLM(self.backbone)
        inputs = {"images": self.data["images"], "objects": ["at"]}
        with self.assertRaisesRegex(ValueError, "preprocessor"):
            model.detect(inputs)
        model = MoondreamCausalLM(**self.init_kwargs)
        with self.assertRaisesRegex(ValueError, "same length"):
            model.detect(inputs)
        config = self.backbone.get_config()
        config["region_intermediate_dim"] = None
        model = MoondreamCausalLM(
            MoondreamBackbone.from_config(config), self.preprocessor
        )
        with self.assertRaisesRegex(ValueError, "region head"):
            model.point(inputs)

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=MoondreamCausalLM,
            init_kwargs=self.init_kwargs,
            input_data=self.preprocessor(self.data)[0],
        )
