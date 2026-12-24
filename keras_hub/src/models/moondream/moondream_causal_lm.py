from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_causal_lm_preprocessor import (
    MoondreamCausalLMPreprocessor,
)
from keras_hub.src.utils.tensor_utils import any_equal


@keras_hub_export("keras_hub.models.MoondreamCausalLM")
class MoondreamCausalLM(CausalLM):
    """End-to-end Moondream model for image question answering and captioning.

    This model has a `generate()` method, which generates text from an image and
    a prompt. The generation strategy is controlled by the `sampler` argument of
    `compile()`. By default, `"greedy"` sampling is used. See
    `keras_hub.models.MoondreamCausalLMPreprocessor` for the prompt format.

    The object detection and pointing head of Moondream is not included.

    Args:
        backbone: A `keras_hub.models.MoondreamBackbone` instance.
        preprocessor: A `keras_hub.models.MoondreamCausalLMPreprocessor` or
            `None`. If `None`, inputs should be preprocessed before calling
            the model.

    Examples:

    Use `generate()` to ask a question and to write a caption.
    ```python
    model = keras_hub.models.MoondreamCausalLM.from_preset(
        "hf://vikhyatk/moondream2"
    )
    image = np.random.randint(0, 256, size=(480, 640, 3))
    question = (
        "<|md_reserved_0|>query<|md_reserved_1|>What is in this image?"
        "<|md_reserved_2|><|md_reserved_2|>"
    )
    caption = "<|md_reserved_0|>describe<|md_reserved_1|>short<|md_reserved_2|>"

    # `max_length` includes the 730 tokens of the image prefix.
    model.generate(
        {"images": [image, image], "prompts": [question, caption]},
        max_length=800,
        strip_prompt=True,
    )
    ```

    Use a different sampler.
    ```python
    sampler = keras_hub.samplers.TopPSampler(p=0.3, temperature=0.5)
    model.compile(sampler=sampler)
    model.generate(
        {"images": [image], "prompts": [question]}, max_length=800
    )
    ```
    """

    backbone_cls = MoondreamBackbone
    preprocessor_cls = MoondreamCausalLMPreprocessor

    def __init__(self, backbone, preprocessor=None, **kwargs):
        # === Layers ===
        self.backbone = backbone
        self.preprocessor = preprocessor

        # === Functional Model ===
        inputs = backbone.input
        hidden_states = backbone(inputs)
        outputs = backbone.token_embedding(hidden_states, reverse=True)
        super().__init__(inputs=inputs, outputs=outputs, **kwargs)

    def compile(
        self,
        optimizer="auto",
        loss="auto",
        *,
        weighted_metrics="auto",
        sampler="greedy",
        **kwargs,
    ):
        super().compile(
            optimizer=optimizer,
            loss=loss,
            weighted_metrics=weighted_metrics,
            sampler=sampler,
            **kwargs,
        )

    def call_with_cache(
        self,
        token_ids,
        cache,
        cache_update_index,
        image_embeddings=None,
        padding_mask=None,
    ):
        """Forward pass with cached keys and values.

        Args:
            token_ids: int tensor with shape `(batch_size, length)`.
            cache: float tensor with shape `(batch_size, num_layers, 2,
                max_length, num_heads, head_dim)`.
            cache_update_index: int, or int tensor. The position of the first
                token of `token_ids` in the whole sequence.
            image_embeddings: float tensor with shape `(batch_size,
                image_sequence_length, hidden_dim)`. Only used when
                `token_ids` starts with the image prefix.
            padding_mask: int tensor with shape `(batch_size, max_length)`.

        Returns:
            A `(logits, hidden_states, cache)` tuple.
        """
        x = self.backbone.token_embedding(token_ids)
        if image_embeddings is not None:
            text_start = 1 + self.backbone.image_sequence_length
            x = ops.concatenate(
                (x[:, :1], image_embeddings, x[:, text_start:]), axis=1
            )
        caches = []
        for i, transformer_layer in enumerate(self.backbone.transformer_layers):
            x, next_cache = transformer_layer(
                x,
                padding_mask=padding_mask,
                cache=cache[:, i, ...],
                cache_update_index=cache_update_index,
            )
            caches.append(next_cache)
        cache = ops.stack(caches, axis=1)
        hidden_states = self.backbone.layer_norm(x)
        logits = self.backbone.token_embedding(hidden_states, reverse=True)
        return logits, hidden_states, cache

    def _build_cache(self, token_ids, image_embeddings, padding_mask):
        """Build a cache and fill it with the prompt."""
        backbone = self.backbone
        shape = [
            ops.shape(token_ids)[0],
            backbone.num_layers,
            2,
            ops.shape(token_ids)[1],
            backbone.num_heads,
            backbone.hidden_dim // backbone.num_heads,
        ]
        _, hidden_states, cache = self.call_with_cache(
            token_ids,
            ops.zeros(shape, dtype=self.compute_dtype),
            0,
            image_embeddings=image_embeddings,
            padding_mask=padding_mask,
        )
        return hidden_states, cache

    def generate_step(self, inputs, stop_token_ids=None):
        """A compilable generation function for a single batch of inputs.

        Args:
            inputs: A dictionary with the same structure as the model inputs.
            stop_token_ids: Tuple of ids of end tokens to stop on. If all
                sequences have produced a new stop token, generation will stop.
        """
        token_ids, padding_mask = inputs["token_ids"], inputs["padding_mask"]
        image_inputs = [
            inputs["pixel_values"],
            inputs["crop_row_weights"],
            inputs["crop_column_weights"],
        ]
        if len(ops.shape(image_inputs[0])) == 4:
            # A single image is not batched automatically, unlike a prompt.
            image_inputs = [ops.expand_dims(x, axis=0) for x in image_inputs]
        image_embeddings = self.backbone.vision_encoder(*image_inputs)

        hidden_states, cache = self._build_cache(
            token_ids, image_embeddings, padding_mask
        )
        # Start at the first index that has no user inputted id.
        row_lengths = ops.sum(ops.cast(padding_mask, "int32"), axis=-1)
        index = ops.min(row_lengths)

        answer_token_id = None
        if self.preprocessor is not None:
            answer_token_id = self.preprocessor.tokenizer.answer_token_id
        prompt_mask = ops.cast(padding_mask, "bool")

        def next(prompt, cache, index):
            # The cache index is the index of our previous token.
            cache_update_index = index - 1
            batch_size = ops.shape(prompt)[0]
            prompt = ops.slice(prompt, [0, cache_update_index], [batch_size, 1])
            logits, hidden_states, cache = self.call_with_cache(
                prompt, cache, cache_update_index
            )
            logits = ops.squeeze(logits, axis=1)
            if answer_token_id is not None:
                # As in the reference, an answer cannot contain an answer
                # token after its first token.
                started = ops.logical_not(prompt_mask[:, cache_update_index])
                is_answer_token = ops.arange(logits.shape[-1]) == (
                    answer_token_id
                )
                logits = ops.where(
                    ops.logical_and(started[:, None], is_answer_token[None]),
                    ops.cast(-1e4, logits.dtype),
                    logits,
                )
            return (
                logits,
                ops.squeeze(hidden_states, axis=1),
                cache,
            )

        token_ids = self.sampler(
            next=next,
            prompt=token_ids,
            cache=cache,
            index=index,
            mask=padding_mask,
            stop_token_ids=stop_token_ids,
            hidden_states=hidden_states,
            model=self,
        )

        # Compute an output padding mask with the token ids we updated.
        if stop_token_ids is not None:
            # Find stop tokens that are not in the original prompt.
            end_locations = any_equal(
                token_ids, stop_token_ids, ops.logical_not(padding_mask)
            )
            end_locations = ops.cast(end_locations, "int32")
            # Use cumsum to get ones in all locations after end_locations.
            cumsum = ops.cast(ops.cumsum(end_locations, axis=-1), "int32")
            overflow = cumsum - end_locations
            # Our padding mask is the inverse of these overflow locations.
            padding_mask = ops.logical_not(ops.cast(overflow, "bool"))
        else:
            # Without early stopping, all locations will have been updated.
            padding_mask = ops.ones_like(token_ids, dtype="bool")
        return {"token_ids": token_ids, "padding_mask": padding_mask}
