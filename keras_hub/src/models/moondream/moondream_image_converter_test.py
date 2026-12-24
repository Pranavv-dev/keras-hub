import numpy as np
import pytest
from keras import ops

from keras_hub.src.models.moondream.moondream_image_converter import (
    MoondreamImageConverter,
)
from keras_hub.src.models.moondream.moondream_image_converter import (
    resize_lanczos,
)
from keras_hub.src.models.moondream.moondream_image_converter import (
    select_tiling,
)
from keras_hub.src.tests.test_case import TestCase
from keras_hub.src.utils.tensor_utils import tf


class MoondreamImageConverterTest(TestCase):
    def setUp(self):
        # Five patches per view, one patch of overlap on each side.
        self.init_kwargs = {
            "view_size": 20,
            "patch_size": 4,
            "max_crops": 4,
            "overlap_margin": 1,
        }
        self.image = np.random.randint(0, 256, (40, 60, 3), dtype="uint8")

    def test_output_shapes_and_range(self):
        converter = MoondreamImageConverter(**self.init_kwargs)
        output = converter(self.image)
        self.assertEqual(tuple(output["pixel_values"].shape), (5, 20, 20, 3))
        self.assertEqual(tuple(output["crop_row_weights"].shape), (4, 5, 5))
        self.assertEqual(tuple(output["crop_column_weights"].shape), (4, 5, 5))
        self.assertAllInRange(output["pixel_values"], -1.0, 1.0)

    def test_merge_weights_average_each_output_cell(self):
        converter = MoondreamImageConverter(**self.init_kwargs)
        for size in ((10, 10), (40, 60), (30, 200), (300, 25)):
            output = converter(np.zeros((*size, 3), dtype="uint8"))
            total = ops.einsum(
                "nry,ncx->rc",
                output["crop_row_weights"],
                output["crop_column_weights"],
            )
            self.assertAllClose(total, np.ones((5, 5)), atol=1e-5)

    def test_mixed_sizes_match_single_images(self):
        converter = MoondreamImageConverter(**self.init_kwargs)
        images = [self.image, self.image[:15, :15]]
        batch = converter(images)
        for i, image in enumerate(images):
            single = converter(image)
            for key in single:
                self.assertAllClose(batch[key][i], single[key])

    def test_select_tiling(self):
        self.assertEqual(select_tiling(100, 900, 266, 12), (1, 1))
        self.assertEqual(select_tiling(500, 900, 266, 12), (2, 4))
        self.assertEqual(select_tiling(4000, 3000, 266, 12), (4, 3))
        # Very long images stay within `max_crops`.
        self.assertEqual(select_tiling(400, 20000, 266, 12), (1, 12))
        self.assertEqual(select_tiling(20000, 400, 266, 12), (12, 1))

    def test_resize_matches_pillow(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Requires Pillow.")
        # Sizes where every Pillow version resizes the width first.
        for height, width in ((40, 20), (20, 60), (55, 60), (97, 13)):
            expected = Image.fromarray(self.image).resize(
                (width, height), Image.Resampling.LANCZOS
            )
            actual = resize_lanczos(self.image, height, width)
            self.assertAllEqual(actual, np.asarray(expected))

    @pytest.mark.requires_tf
    def test_tf_data(self):
        converter = MoondreamImageConverter(**self.init_kwargs)
        ds = tf.data.Dataset.from_tensors(self.image).map(converter).batch(1)
        output = next(iter(ds))
        expected = converter(self.image)
        for key in expected:
            self.assertAllClose(output[key][0], expected[key])

    def test_config(self):
        converter = MoondreamImageConverter(**self.init_kwargs)
        clone = MoondreamImageConverter.from_config(converter.get_config())
        self.assertEqual(clone.get_config(), converter.get_config())

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "image_size"):
            MoondreamImageConverter(image_size=(20, 20))
        with self.assertRaisesRegex(ValueError, "height, width, 3"):
            MoondreamImageConverter(**self.init_kwargs)(np.zeros((8, 8, 1)))
