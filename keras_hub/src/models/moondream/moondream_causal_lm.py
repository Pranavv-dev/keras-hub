from functools import partial

import keras
from keras import ops

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.causal_lm import CausalLM
from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.models.moondream.moondream_causal_lm_preprocessor import (
    MoondreamCausalLMPreprocessor,
)
from keras_hub.src.utils.tensor_utils import any_equal
from keras_hub.src.utils.tensor_utils import tf


@keras_hub_export("keras_hub.models.MoondreamCausalLM")
class MoondreamCausalLM(CausalLM):
    """End-to-end Moondream model for image question answering and captioning.

    This model has a `generate()` method, which generates text from an image and
    a prompt. The generation strategy is controlled by the `sampler` argument of
    `compile()`. By default, `"greedy"` sampling is used. See
    `keras_hub.models.MoondreamCausalLMPreprocessor` for the prompt format.

    Use `detect()` to find the boxes of an object, and `point()` to find its
    center points.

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

    Find objects.
    ```python
    inputs = {"images": [image, image], "objects": ["cat", "red car"]}
    # One `(num_objects, 4)` array of `(x_min, y_min, x_max, y_max)` per image.
    # The values are relative to the image size.
    boxes = model.detect(inputs)
    # One `(num_objects, 2)` array of `(x, y)` per image.
    points = model.point(inputs)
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
        # Clear the compiled function of `detect()` and `point()`.
        self.locate_function = None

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
        x = self._embed(token_ids, image_embeddings)
        x, cache = self._decode_with_cache(
            x, cache, cache_update_index, padding_mask=padding_mask
        )
        hidden_states = self.backbone.layer_norm(x)
        logits = self.backbone.token_embedding(hidden_states, reverse=True)
        return logits, hidden_states, cache

    def _embed(self, token_ids, image_embeddings=None):
        x = self.backbone.token_embedding(token_ids)
        if image_embeddings is None:
            return x
        text_start = 1 + self.backbone.image_sequence_length
        return ops.concatenate(
            (x[:, :1], image_embeddings, x[:, text_start:]), axis=1
        )

    def _decode_with_cache(
        self, x, cache, cache_update_index, padding_mask=None
    ):
        """Run the decoder layers, without the final normalization."""
        caches = []
        for i, transformer_layer in enumerate(self.backbone.transformer_layers):
            x, next_cache = transformer_layer(
                x,
                padding_mask=padding_mask,
                cache=cache[:, i, ...],
                cache_update_index=cache_update_index,
            )
            caches.append(next_cache)
        return x, ops.stack(caches, axis=1)

    def _create_empty_cache(self, token_ids):
        backbone = self.backbone
        shape = [
            ops.shape(token_ids)[0],
            backbone.num_layers,
            2,
            ops.shape(token_ids)[1],
            backbone.num_heads,
            backbone.hidden_dim // backbone.num_heads,
        ]
        return ops.zeros(shape, dtype=self.compute_dtype)

    def _build_cache(self, token_ids, image_embeddings, padding_mask):
        """Build a cache and fill it with the prompt."""
        _, hidden_states, cache = self.call_with_cache(
            token_ids,
            self._create_empty_cache(token_ids),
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

    def detect(self, inputs, max_objects=50):
        """Find the boxes of an object in each image.

        Args:
            inputs: dict with `"images"` and `"objects"`. The objects are short
                descriptions, such as `"cat"` or `"red car"`. Pass one image
                and one string, or a list with one object per image.
            max_objects: int. The largest number of boxes per image.

        Returns:
            A float array of shape `(num_objects, 4)`, or a list with one array
            per image if the inputs are batched. A box is `(x_min, y_min,
            x_max, y_max)`, relative to the image size. This is the
            `"rel_xyxy"` format of `keras.utils.bounding_boxes`. Boxes at the
            edge of an image can reach slightly outside of it.
        """
        return self._locate(inputs, "detect", max_objects)

    def point(self, inputs, max_objects=50):
        """Find the center points of an object in each image.

        Args:
            inputs: dict with `"images"` and `"objects"`, as in `detect()`.
            max_objects: int. The largest number of points per image.

        Returns:
            A float array of shape `(num_objects, 2)`, or a list with one array
            per image if the inputs are batched. A point is `(x, y)`, relative
            to the image size.
        """
        return self._locate(inputs, "point", max_objects)

    def _locate(self, inputs, task, max_objects):
        if self.preprocessor is None:
            raise ValueError(f"`{task}()` requires a `preprocessor`.")
        if self.backbone.region_head is None:
            raise ValueError(
                f"`{task}()` requires a backbone with a region head. Set "
                "`region_intermediate_dim` when creating the backbone."
            )
        images, objects = inputs["images"], inputs["objects"]
        batched = not isinstance(objects, str)
        if not batched:
            images, objects = [images], [objects]
        if len(images) != len(objects):
            raise ValueError(
                "`images` and `objects` must have the same length. Received: "
                f"{len(images)} images and {len(objects)} objects."
            )
        tokenizer = self.preprocessor.tokenizer
        # The numbers that describe one object, plus the token that says if
        # there is another one.
        steps = 3 if task == "detect" else 2
        locate_function = self.make_locate_function()
        outputs = []
        # Every image can have a different number of objects and a different
        # prompt length, so they are processed one at a time.
        for image, name in zip(images, objects):
            prompt = (
                f"{tokenizer.task_start_token}{task}{tokenizer.task_end_token}"
                f" {name}{tokenizer.answer_token}"
            )
            length = 1 + self.backbone.image_sequence_length
            length += len(tokenizer(prompt)) + steps * max_objects
            # Round up, so that similar prompts share a compiled function.
            length = (length + 63) // 64 * 64
            x = self.preprocessor.generate_preprocess(
                {
                    "images": ops.convert_to_numpy(image)[None],
                    "prompts": [prompt],
                },
                sequence_length=length,
            )
            x = {k: ops.convert_to_tensor(v) for k, v in x.items()}
            x = locate_function(x, max_objects, task == "detect")
            count = int(ops.convert_to_numpy(x["count"]))
            outputs.append(ops.convert_to_numpy(x["objects"])[:count])
        return outputs if batched else outputs[0]

    def make_locate_function(self):
        """Create or return the compiled version of `locate_step()`."""
        if self.locate_function is not None:
            return self.locate_function
        backend = keras.config.backend()
        self.locate_function = self.locate_step
        if backend == "torch":
            import torch

            self.locate_function = torch.no_grad()(self.locate_step)
        elif backend == "tensorflow" and not self.run_eagerly:
            self.locate_function = tf.function(
                self.locate_step, jit_compile=getattr(self, "jit_compile", True)
            )
        elif backend == "jax" and not self.run_eagerly:
            import jax

            @partial(jax.jit, static_argnums=(1, 2))
            def compiled_locate_function(x, max_objects, with_size, state):
                with keras.StatelessScope(zip(self.variables, state)):
                    return self.locate_step(x, max_objects, with_size)

            def locate_function(x, max_objects, with_size):
                state = [v.value for v in self.variables]
                return compiled_locate_function(
                    x, max_objects, with_size, state
                )

            self.locate_function = locate_function
        return self.locate_function

    def locate_step(self, inputs, max_objects, with_size):
        """A compilable function that locates objects in a single image.

        Args:
            inputs: A dictionary with the same structure as the model inputs,
                and a batch size of one. `"token_ids"` must have room for three
                more tokens per object, or two if `with_size` is `False`.
            max_objects: int. The largest number of objects to return.
            with_size: bool. Whether to return boxes instead of points.

        Returns:
            A dictionary with `"objects"`, which is padded to `max_objects`,
            and `"count"`, which is the number of objects that were found.
        """
        head = self.backbone.region_head
        end_token_id = self.preprocessor.tokenizer.end_token_id
        token_ids, padding_mask = inputs["token_ids"], inputs["padding_mask"]
        image_embeddings = self.backbone.vision_encoder(
            inputs["pixel_values"],
            inputs["crop_row_weights"],
            inputs["crop_column_weights"],
        )

        def is_end(hidden_states):
            x = self.backbone.layer_norm(hidden_states[:, None, :])
            logits = self.backbone.token_embedding(x, reverse=True)
            return ops.argmax(logits, axis=-1)[0, 0] == end_token_id

        def decode(embedding, cache, index):
            x, cache = self._decode_with_cache(
                embedding[:, None, :], cache, index
            )
            return x[:, 0], cache, index + 1

        hidden_states, cache = self._decode_with_cache(
            self._embed(token_ids, image_embeddings),
            self._create_empty_cache(token_ids),
            0,
            padding_mask=padding_mask,
        )
        index = ops.sum(ops.cast(padding_mask[0], "int32"))
        hidden_states = ops.take(hidden_states, index - 1, axis=1)
        objects = ops.zeros((max_objects, 4 if with_size else 2), "float32")
        count = ops.zeros((), "int32")

        def cond(objects, count, hidden_states, cache, index, done):
            return ops.logical_and(count < max_objects, ops.logical_not(done))

        def body(objects, count, hidden_states, cache, index, done):
            x = head.decode_coordinate(hidden_states)
            hidden_states, cache, index = decode(
                head.encode_coordinate(x), cache, index
            )
            y = head.decode_coordinate(hidden_states)
            embedding = head.encode_coordinate(y)
            output = center = ops.concatenate((x, y), axis=-1)
            if with_size:
                hidden_states, cache, index = decode(embedding, cache, index)
                size = head.decode_size(hidden_states)
                embedding = head.encode_size(size)
                output = ops.concatenate(
                    (center - size / 2, center + size / 2), axis=-1
                )
            objects = ops.slice_update(objects, (count, 0), output)
            hidden_states, cache, index = decode(embedding, cache, index)
            done = is_end(hidden_states)
            return objects, count + 1, hidden_states, cache, index, done

        objects, count, *_ = ops.while_loop(
            cond,
            body,
            (
                objects,
                count,
                hidden_states,
                cache,
                index,
                is_end(hidden_states),
            ),
            maximum_iterations=max_objects,
        )
        return {"objects": objects, "count": count}
