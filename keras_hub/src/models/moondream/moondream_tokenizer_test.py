from keras_hub.src.models.moondream.moondream_tokenizer import (
    MoondreamTokenizer,
)
from keras_hub.src.tests.test_case import TestCase


class MoondreamTokenizerTest(TestCase):
    def setUp(self):
        special = ["<|endoftext|>"]
        special += [f"<|md_reserved_{i}|>" for i in range(20)]
        self.merges = ["Ġ a", "a t", "Ġa t", "Ġat Ġa", "1 2", "3 4"]
        tokens = ["a", "t", "Ġ", "1", "2", "3", "4", "5"]
        tokens += [merge.replace(" ", "") for merge in self.merges]
        self.vocab = {t: i for i, t in enumerate(special + tokens)}
        self.init_kwargs = {"vocabulary": self.vocab, "merges": self.merges}

    def _ids(self, *tokens):
        return [self.vocab[token] for token in tokens]

    def test_tokenizer_basics(self):
        self.run_preprocessing_layer_test(
            cls=MoondreamTokenizer,
            init_kwargs=self.init_kwargs,
            input_data=["at at a", "<|md_reserved_0|>at<|md_reserved_1|>"],
            expected_output=[
                self._ids("at", "ĠatĠa"),
                [1, self.vocab["at"], 2],
            ],
            expected_detokenize_output=[
                "at at a",
                "<|md_reserved_0|>at<|md_reserved_1|>",
            ],
        )

    def test_tokens_can_span_words(self):
        tokenizer = MoondreamTokenizer(**self.init_kwargs)
        self.assertAllEqual(tokenizer(" at a"), self._ids("ĠatĠa"))

    def test_digits_are_grouped_from_the_right(self):
        tokenizer = MoondreamTokenizer(**self.init_kwargs)
        # Split into "1" and "234", so the "1 2" merge never applies.
        self.assertAllEqual(tokenizer("1234"), self._ids("1", "2", "34"))

    def test_missing_special_token(self):
        with self.assertRaisesRegex(ValueError, "special token"):
            MoondreamTokenizer({"a": 0, "t": 1, "at": 2}, ["a t"])
