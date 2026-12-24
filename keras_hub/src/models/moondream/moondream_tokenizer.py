import tokenizers
from tokenizers import pre_tokenizers

from keras_hub.src.api_export import keras_hub_export
from keras_hub.src.models.moondream.moondream_backbone import MoondreamBackbone
from keras_hub.src.tokenizers.byte_pair_tokenizer import BytePairTokenizer
from keras_hub.src.utils.tensor_utils import is_string_dtype
from keras_hub.src.utils.tensor_utils import preprocessing_function
from keras_hub.src.utils.tensor_utils import tf

# Copied from the `pre_tokenizer` entry of the checkpoint `tokenizer.json`. It
# splits around numbers, groups digits in threes from the right, and splits
# Markdown table rules. It does not split words, because the vocabulary has
# tokens that span several words.
SPLIT_PATTERN = (
    r"(?<=\d)(?=(?:\d{3})+(?!\d))"
    r"|(?<=\D)(?=\d)"
    r"|(?<=\d)(?=\D)"
    r"|(?<=-)(?=\|)"
    r"|(?<=\|)(?=-)"
)


@keras_hub_export(
    [
        "keras_hub.tokenizers.MoondreamTokenizer",
        "keras_hub.models.MoondreamTokenizer",
    ]
)
class MoondreamTokenizer(BytePairTokenizer):
    """Moondream byte-level BPE tokenizer.

    Unlike most BPE tokenizers, this one does not split text into words first,
    so one token can span several words. `"<|endoftext|>"` is both the start and
    the end token.

    Args:
        vocabulary: string or dict. Maps tokens to integer ids, or the path of
            a JSON file with that mapping.
        merges: string or list. The merge rules, or the path of a file with
            one merge rule per line.
        image_token: str. The placeholder that is replaced by image features.
            The checkpoint reserves no token for this, so an unused one is
            taken.
        pad_token: str. The padding token. The reference has none, because it
            never batches prompts. It must differ from the end token, so that
            padding does not end generation. An unused token is taken.

    Examples:
    ```python
    tokenizer = keras_hub.models.MoondreamTokenizer.from_preset(
        "hf://vikhyatk/moondream2"
    )
    # Unbatched input.
    tokenizer("The quick brown fox jumped.")

    # Batched input.
    tokenizer(["The quick brown fox jumped.", "The fox slept."])

    # Detokenization.
    tokenizer.detokenize(tokenizer("The quick brown fox jumped."))
    ```
    """

    backbone_cls = MoondreamBackbone

    def __init__(
        self,
        vocabulary=None,
        merges=None,
        image_token="<|md_reserved_19|>",
        pad_token="<|md_reserved_18|>",
        **kwargs,
    ):
        self._add_special_token("<|endoftext|>", "start_token")
        self._add_special_token("<|endoftext|>", "end_token")
        self._add_special_token(pad_token, "pad_token")
        # Prompts are `{task_start}task{task_end}text{answer}`.
        self._add_special_token("<|md_reserved_0|>", "task_start_token")
        self._add_special_token("<|md_reserved_1|>", "task_end_token")
        self._add_special_token("<|md_reserved_2|>", "answer_token")
        self._add_special_token(image_token, "image_token")
        super().__init__(vocabulary=vocabulary, merges=merges, **kwargs)

    def _set_vocabulary_and_merges_tokenizers(self, vocabulary, merges):
        super()._set_vocabulary_and_merges_tokenizers(vocabulary, merges)
        self._tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    tokenizers.Regex(SPLIT_PATTERN), behavior="isolated"
                ),
                pre_tokenizers.ByteLevel(
                    add_prefix_space=self.add_prefix_space, use_regex=False
                ),
            ]
        )

    @preprocessing_function
    def _tokenize_tf(self, inputs):
        # TensorFlow regular expressions have no lookaround, so call the
        # `tokenizers` backend from the graph.
        self._maybe_initialized_tokenizers()

        def encode(strings):
            encodings = self._tokenizer.encode_batch(
                [s.decode("utf-8") for s in strings.numpy().tolist()]
            )
            use_strings = is_string_dtype(self.compute_dtype)
            rows = [e.tokens if use_strings else e.ids for e in encodings]
            return tf.RaggedTensor.from_row_lengths(
                tf.constant(
                    [token for row in rows for token in row],
                    dtype=self.compute_dtype,
                    shape=[sum(len(row) for row in rows)],
                ),
                tf.constant([len(row) for row in rows], dtype="int64"),
            )

        inputs = tf.convert_to_tensor(inputs)
        unbatched = inputs.shape.rank == 0
        if unbatched:
            inputs = tf.expand_dims(inputs, 0)
        if inputs.shape.rank != 1:
            raise ValueError(
                "`tokenize()` inputs should be a string, list of strings, or "
                f"string tensor with rank < 2. Received: {inputs}"
            )
        tokens = tf.py_function(
            encode,
            [inputs],
            Tout=tf.RaggedTensorSpec(
                shape=[None, None], dtype=self.compute_dtype, ragged_rank=1
            ),
        )
        if self.sequence_length:
            tokens = tokens.to_tensor(
                shape=[None, self.sequence_length],
                default_value=self._get_pad_value(),
            )
        return tokens[0] if unbatched else tokens

    def get_config(self):
        config = super().get_config()
        config.update(
            {"image_token": self.image_token, "pad_token": self.pad_token}
        )
        return config
