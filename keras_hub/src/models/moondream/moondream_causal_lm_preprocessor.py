import keras

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.layers.preprocessing.multi_segment_packer import (
    MultiSegmentPacker,
)
from keras_hub.src.models.causal_lm_preprocessor import CausalLMPreprocessor
from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_image_converter import (
    MoondreamImageConverter,
)
from keras_hub.src.models.moondream.moondream_tokenizer import (
    MoondreamTokenizer,
)
from keras_hub.src.utils.tensor_utils import preprocessing_function


@keras_hub_export("keras_hub.models.MoondreamCausalLMPreprocessor")
class MoondreamCausalLMPreprocessor(CausalLMPreprocessor):
    """Moondream causal LM preprocessor.

    Takes a dict with `"images"`, `"prompts"` and, for training, `"responses"`.
    Each prompt has exactly one image. The token ids are the start token, one
    placeholder per image token, the prompt, and the response.

    Prompts must use the format that the model was trained on, as in the
    examples below. Captions can be `short`, `normal` or `long`. Questions end
    with two answer tokens, as in the reference implementation.

    Args:
        tokenizer: A `keras_hub.models.MoondreamTokenizer`.
        image_converter: A `keras_hub.layers.MoondreamImageConverter`.
        sequence_length: int. The length of the packed token ids, including the
            image placeholders.
        add_start_token: bool. Must be `True`. The start token is part of the
            image prefix.
        add_end_token: bool. Whether to append the end token in training.

    Examples:
    ```python
    preprocessor = keras_hub.models.MoondreamCausalLMPreprocessor.from_preset(
        "hf://vikhyatk/moondream2"
    )
    image = np.random.randint(0, 256, size=(480, 640, 3))
    caption = "<|md_reserved_0|>describe<|md_reserved_1|>short<|md_reserved_2|>"
    question = (
        "<|md_reserved_0|>query<|md_reserved_1|>What is in this image?"
        "<|md_reserved_2|><|md_reserved_2|>"
    )

    # Prepare inputs for training.
    preprocessor(
        {
            "images": [image, image],
            "prompts": [caption, question],
            "responses": ["Random noise.", "Only noise."],
        }
    )

    # Prepare inputs for generation.
    preprocessor.generate_preprocess(
        {"images": [image, image], "prompts": [caption, question]}
    )
    ```
    """

    backbone_cls = MoondreamBackbone
    tokenizer_cls = MoondreamTokenizer
    image_converter_cls = MoondreamImageConverter

    def __init__(
        self,
        tokenizer,
        image_converter=None,
        sequence_length=2048,
        add_start_token=True,
        add_end_token=True,
        **kwargs,
    ):
        if not add_start_token:
            raise ValueError(
                "`add_start_token` must be `True`. The start token is part of "
                "the image prefix of Moondream."
            )
        if image_converter is None:
            raise ValueError(
                "`image_converter` must be provided. Every Moondream prompt "
                "has an image."
            )
        super().__init__(
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            add_start_token=add_start_token,
            add_end_token=add_end_token,
            **kwargs,
        )
        self.image_converter = image_converter

    def build(self, input_shape):
        # Defer packer creation to `build()` so that we can be sure tokenizer
        # assets have loaded when restoring a saved model.
        self.image_sequence_length = self.image_converter.grid_size**2
        self.packer = MultiSegmentPacker(
            start_value=[self.tokenizer.start_token_id]
            + [self.tokenizer.image_token_id] * self.image_sequence_length,
            end_value=self.tokenizer.end_token_id,
            sep_value=[],
            pad_value=self.tokenizer.pad_token_id,
            sequence_length=self.sequence_length,
        )
        self.built = True

    def _pack(self, segments, sequence_length, add_end_value):
        if sequence_length <= 1 + self.image_sequence_length:
            raise ValueError(
                "`sequence_length` must leave room for text after the start "
                f"token and {self.image_sequence_length} image tokens. "
                f"Received: sequence_length={sequence_length}"
            )
        token_ids, segment_ids = self.packer(
            segments,
            sequence_length=sequence_length,
            add_start_value=True,
            add_end_value=add_end_value,
        )
        padding_mask = token_ids != self.tokenizer.pad_token_id
        return token_ids, padding_mask, segment_ids == 1

    def _call_python(self, x, y=None, sample_weight=None, sequence_length=None):
        if not self.built:
            self.build(None)
        sequence_length = sequence_length or self.sequence_length
        segments = (
            self.tokenizer(x["prompts"]),
            self.tokenizer(x["responses"]),
        )
        # Pad with one extra token to account for the truncation below.
        token_ids, padding_mask, response_mask = self._pack(
            segments, sequence_length + 1, self.add_end_token
        )
        # The last token does not have a next token, so we truncate it out.
        inputs = {
            **self.image_converter(x["images"]),
            "token_ids": token_ids[..., :-1],
            "padding_mask": padding_mask[..., :-1],
        }
        # Only compute the loss for labels in the response.
        return keras.utils.pack_x_y_sample_weight(
            inputs, token_ids[..., 1:], response_mask[..., 1:]
        )

    def _generate_preprocess_python(self, x, sequence_length=None):
        if not self.built:
            self.build(None)
        segments = (self.tokenizer(x["prompts"]),)
        if "responses" in x:
            segments += (self.tokenizer(x["responses"]),)
        token_ids, padding_mask, _ = self._pack(
            segments, sequence_length or self.sequence_length, False
        )
        return {
            **self.image_converter(x["images"]),
            "token_ids": token_ids,
            "padding_mask": padding_mask,
        }

    @preprocessing_function
    def _generate_preprocess_tf(self, x, sequence_length=None):
        return self._generate_preprocess_python(
            x, sequence_length=sequence_length
        )
