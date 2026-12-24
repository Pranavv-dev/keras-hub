import math

import numpy as np
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.image_converter import ImageConverter
from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.smolvlm2.smolvlm2_image_converter import (
    _PIL_PRECISION_BITS,
)
from keras_hub.src.models.smolvlm2.smolvlm2_image_converter import (
    _pil_lanczos_coeffs,
)
from keras_hub.src.utils.tensor_utils import convert_preprocessing_outputs_grain
from keras_hub.src.utils.tensor_utils import in_grain_data_pipeline
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf


def select_tiling(height, width, crop_size, max_crops):
    """Return the `(rows, columns)` of crops that cover an image."""
    if height <= crop_size or width <= crop_size:
        return 1, 1
    min_rows = math.ceil(height / crop_size)
    min_columns = math.ceil(width / crop_size)
    if min_rows * min_columns > max_crops:
        ratio = math.sqrt(max_crops / (min_rows * min_columns))
        rows = max(1, math.floor(min_rows * ratio))
        columns = max(1, math.floor(min_columns * ratio))
        # Very long images can still exceed `max_crops` after rounding up to
        # one row or column.
        return min(rows, max_crops // columns or 1), min(columns, max_crops)
    rows = math.floor(math.sqrt(max_crops * height / width))
    columns = math.floor(math.sqrt(max_crops * width / height))
    rows = max(rows, min_rows)
    columns = max(columns, min_columns)
    if rows * columns > max_crops:
        if columns > rows:
            columns = math.floor(max_crops / rows)
        else:
            rows = math.floor(max_crops / columns)
    return max(1, rows), max(1, columns)


def compute_axis_weights(num_tiles, grid_size, margin):
    """Weights that stitch and average pool crop patches along one axis.

    Returns an array of shape `(num_tiles, grid_size, grid_size)`. Entry
    `[t, i, j]` is the share of patch `j` of tile `t` in output cell `i`.
    """
    inner = grid_size - 2 * margin
    length = inner * num_tiles + 2 * margin
    weights = np.zeros((num_tiles, grid_size, grid_size), dtype="float32")
    for i in range(grid_size):
        start = (i * length) // grid_size
        end = -((-(i + 1) * length) // grid_size)
        for position in range(start, end):
            tile = min(max((position - margin) // inner, 0), num_tiles - 1)
            weights[tile, i, position - tile * inner] = 1.0 / (end - start)
    return weights


def _resample_width(image, out_width):
    """One 8-bit Pillow Lanczos pass over the width of a uint8 image.

    Taps are applied one at a time, so memory only grows with the output.
    """
    if image.shape[1] == out_width:
        return image
    indices, taps = _pil_lanczos_coeffs(image.shape[1], out_width)
    # Start from half a unit to round to nearest, as Pillow does.
    output = np.full(
        (image.shape[0], out_width, image.shape[2]),
        1 << (_PIL_PRECISION_BITS - 1),
        dtype="int32",
    )
    for i in range(taps.shape[1]):
        output += image[:, indices[:, i]] * taps[None, :, i, None]
    return np.clip(output >> _PIL_PRECISION_BITS, 0, 255).astype("uint8")


def resize_lanczos(image, height, width):
    """Resize a uint8 image like Pillow's `LANCZOS`, width first.

    Pillow 13 resizes the height first for some shapes, which can change the
    result slightly. Moondream predates that, so the older order is kept.
    """
    image = _resample_width(image, width)
    image = _resample_width(image.transpose(1, 0, 2), height)
    return image.transpose(1, 0, 2)


@keras_hub_export("keras_hub.layers.MoondreamImageConverter")
class MoondreamImageConverter(ImageConverter):
    """Image converter for Moondream models.

    Each image becomes one global view and up to `max_crops` overlapping local
    crops. The number of crops depends on the image, so they are padded to
    `max_crops`. Images of different sizes can therefore be batched.

    The output is a dict with:
    - `"pixel_values"`: shape `(1 + max_crops, view_size, view_size, 3)`. The
      global view comes first.
    - `"crop_row_weights"` and `"crop_column_weights"`: shape
      `(max_crops, grid_size, grid_size)`. They tell the vision encoder how to
      merge the crop features, and are zero for padded crops.

    Batched inputs add a leading batch dimension to every output.

    Args:
        view_size: int. The height and width of each view.
        patch_size: int. The height and width of each vision encoder patch.
        max_crops: int. The largest number of local crops.
        overlap_margin: int. The overlap on each side of a crop, in patches.

    Examples:
    ```python
    converter = keras_hub.layers.MoondreamImageConverter()
    # A single image.
    converter(np.random.randint(0, 256, size=(480, 640, 3)))

    # Images of different sizes.
    converter(
        [
            np.random.randint(0, 256, size=(480, 640, 3)),
            np.random.randint(0, 256, size=(900, 700, 3)),
        ]
    )
    ```
    """

    backbone_cls = MoondreamBackbone

    def __init__(
        self,
        view_size=378,
        patch_size=14,
        max_crops=12,
        overlap_margin=4,
        scale=1.0 / 127.5,
        offset=-1.0,
        interpolation="lanczos3",
        antialias=True,
        **kwargs,
    ):
        super().__init__(
            scale=scale,
            offset=offset,
            interpolation=interpolation,
            antialias=antialias,
            **kwargs,
        )
        if self.image_size is not None:
            raise ValueError(
                "`MoondreamImageConverter` does not support `image_size`. Use "
                f"`view_size` instead. Received: image_size={self.image_size}"
            )
        if interpolation != "lanczos3" or not antialias:
            raise ValueError(
                "`MoondreamImageConverter` only supports antialiased "
                f"'lanczos3'. Received: interpolation={interpolation}, "
                f"antialias={antialias}"
            )
        self.view_size = view_size
        self.patch_size = patch_size
        self.max_crops = max_crops
        self.overlap_margin = overlap_margin
        self.grid_size = view_size // patch_size

    def _convert_image(self, image):
        """Convert one image to uint8 views and merge weights, in NumPy."""
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                "`MoondreamImageConverter` expects images of shape "
                f"`(height, width, 3)`. Received shape {image.shape}."
            )
        if image.dtype != np.uint8:
            image = np.clip(np.round(image), 0, 255).astype("uint8")
        margin = self.overlap_margin * self.patch_size
        stride = self.view_size - 2 * margin
        rows, columns = select_tiling(
            image.shape[0] - 2 * margin,
            image.shape[1] - 2 * margin,
            stride,
            self.max_crops,
        )
        resized = resize_lanczos(
            image, rows * stride + 2 * margin, columns * stride + 2 * margin
        )
        size = self.view_size
        views = np.zeros((1 + self.max_crops, size, size, 3), dtype="uint8")
        views[0] = resize_lanczos(image, size, size)
        weights_shape = (self.max_crops, self.grid_size, self.grid_size)
        row_weights = np.zeros(weights_shape, dtype="float32")
        column_weights = np.zeros(weights_shape, dtype="float32")
        row_axis = compute_axis_weights(
            rows, self.grid_size, self.overlap_margin
        )
        column_axis = compute_axis_weights(
            columns, self.grid_size, self.overlap_margin
        )
        for i in range(rows * columns):
            row, column = divmod(i, columns)
            y, x = row * stride, column * stride
            views[1 + i] = resized[y : y + size, x : x + size]
            row_weights[i] = row_axis[row]
            column_weights[i] = column_axis[column]
        return views, row_weights, column_weights

    def _convert(self, images):
        """Convert one image, or stack the outputs of several."""
        if not isinstance(images, (list, tuple)) and len(images.shape) == 3:
            return self._convert_image(images)
        outputs = [self._convert_image(image) for image in images]
        return tuple(np.stack(output) for output in zip(*outputs))

    def _call_python(self, inputs):
        if isinstance(inputs, (list, tuple)):
            inputs = [ops.convert_to_numpy(x) for x in inputs]
        else:
            inputs = ops.convert_to_numpy(inputs)
        views, row_weights, column_weights = self._convert(inputs)
        views = views.astype("float32") * self.scale + self.offset
        outputs = {
            "pixel_values": views.astype("float32"),
            "crop_row_weights": row_weights,
            "crop_column_weights": column_weights,
        }
        if in_grain_data_pipeline():
            return convert_preprocessing_outputs_grain(outputs)
        return {k: ops.convert_to_tensor(v) for k, v in outputs.items()}

    @preprocessing_function
    def _call_tf(self, inputs):
        inputs = tf.convert_to_tensor(inputs)
        views, row_weights, column_weights = tf.numpy_function(
            self._convert, [inputs], ("uint8", "float32", "float32")
        )
        batch_shape = inputs.shape[:-3]
        views.set_shape(
            (*batch_shape, 1 + self.max_crops, *[self.view_size] * 2, 3)
        )
        for weights in (row_weights, column_weights):
            weights.set_shape(
                (*batch_shape, self.max_crops, *[self.grid_size] * 2)
            )
        views = tf.cast(views, "float32") * self.scale + self.offset
        return {
            "pixel_values": views,
            "crop_row_weights": row_weights,
            "crop_column_weights": column_weights,
        }

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "view_size": self.view_size,
                "patch_size": self.patch_size,
                "max_crops": self.max_crops,
                "overlap_margin": self.overlap_margin,
            }
        )
        return config
