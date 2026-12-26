import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.tests.test_case import TestCase


class MoondreamBackboneTest(TestCase):
    def setUp(self):
        self.init_kwargs = {
            "vocabulary_size": 32,
            "num_layers": 2,
            "num_heads": 2,
            "hidden_dim": 16,
            "intermediate_dim": 32,
            "image_size": 12,
            "patch_size": 4,
            "vision_num_layers": 2,
            "vision_num_heads": 2,
            "vision_hidden_dim": 8,
            "vision_intermediate_dim": 16,
            "projection_intermediate_dim": 16,
            "max_crops": 2,
            "region_intermediate_dim": 16,
            "region_num_bins": 32,
            "coordinate_feature_dim": 4,
            "size_feature_dim": 6,
        }
        weights = np.zeros((2, 2, 3, 3), "float32")
        weights[:, 0] = np.eye(3)
        self.input_data = {
            "pixel_values": np.random.uniform(size=(2, 3, 12, 12, 3)).astype(
                "float32"
            ),
            "crop_row_weights": weights,
            "crop_column_weights": weights,
            "token_ids": np.random.randint(0, 32, size=(2, 15)),
            "padding_mask": np.ones((2, 15), dtype="int32"),
        }

    def test_backbone_basics(self):
        input_data = {
            k: ops.convert_to_tensor(v) for k, v in self.input_data.items()
        }
        self.run_backbone_test(
            cls=MoondreamBackbone,
            init_kwargs=self.init_kwargs,
            input_data=input_data,
            expected_output_shape=(2, 15, 16),
            # Only the text length can vary.
            variable_length_data=[
                {
                    **input_data,
                    "token_ids": input_data["token_ids"][:, :length],
                    "padding_mask": input_data["padding_mask"][:, :length],
                }
                for length in (11, 13)
            ],
        )

    def test_padded_crops_are_ignored(self):
        backbone = MoondreamBackbone(**self.init_kwargs)
        expected = backbone(self.input_data)
        pixel_values = self.input_data["pixel_values"].copy()
        pixel_values[:, 2] = 5.0
        actual = backbone({**self.input_data, "pixel_values": pixel_values})
        self.assertAllClose(actual, expected, atol=1e-5)

    def test_prefix_is_bidirectional_and_text_is_causal(self):
        backbone = MoondreamBackbone(**self.init_kwargs)
        expected = ops.convert_to_numpy(backbone(self.input_data))
        pixel_values = self.input_data["pixel_values"].copy()
        pixel_values[:, 0] = 1.0 - pixel_values[:, 0]
        actual = backbone({**self.input_data, "pixel_values": pixel_values})
        self.assertNotAllClose(actual[:, 0], expected[:, 0])

        token_ids = self.input_data["token_ids"].copy()
        token_ids[:, -1] = (token_ids[:, -1] + 1) % 32
        actual = backbone({**self.input_data, "token_ids": token_ids})
        self.assertAllClose(actual[:, :-1], expected[:, :-1], atol=1e-5)
        self.assertNotAllClose(actual[:, -1], expected[:, -1])

    def test_region_head(self):
        backbone = MoondreamBackbone(**self.init_kwargs)
        head = backbone.region_head
        # Make the last bin the most likely one.
        head.coordinate_decoder.dense_2.kernel.assign(np.zeros((16, 32)))
        head.size_decoder.dense_2.kernel.assign(np.zeros((16, 64)))
        bias = np.zeros(32)
        bias[-1] = 1.0
        head.coordinate_decoder.dense_2.bias.assign(bias)
        # The width uses the last bin and the height uses the first one.
        size_bias = np.concatenate([bias, bias[::-1]])
        head.size_decoder.dense_2.bias.assign(size_bias)
        x = ops.ones((2, 16))
        self.assertAllClose(head.decode_coordinate(x), [[31 / 32]] * 2)
        self.assertAllClose(head.decode_size(x), [[1.0, 2.0**-10]] * 2)
        embedding = head.encode_coordinate(ops.ones((2, 1)))
        self.assertEqual(tuple(embedding.shape), (2, 16))
        embedding = head.encode_size(ops.ones((2, 2)))
        self.assertEqual(tuple(embedding.shape), (2, 16))

    def test_region_head_is_optional(self):
        self.init_kwargs["region_intermediate_dim"] = None
        backbone = MoondreamBackbone(**self.init_kwargs)
        self.assertIsNone(backbone.region_head)
        self.assertFalse(any("region" in w.path for w in backbone.weights))

    @pytest.mark.large
    def test_saved_model(self):
        self.run_model_saving_test(
            cls=MoondreamBackbone,
            init_kwargs=self.init_kwargs,
            input_data=self.input_data,
        )
