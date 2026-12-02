from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from meta_harness.runners.generic_transformers import GenericTransformersRunner


class Tensor:
    def __init__(self, values):
        self.values = values
        self.shape = (
            (len(values), len(values[0]))
            if values and isinstance(values[0], list)
            else (len(values),)
        )

    def __getitem__(self, index):
        return Tensor(self.values[index])

    def to(self, device):
        return self

    def tolist(self):
        return self.values


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "right"

    def __call__(self, prompts, **kwargs):
        return {"input_ids": Tensor([[11, 12] for _ in prompts])}

    def decode(self, tokens, **kwargs):
        return "answer"


def predict(*, eos, continuation, pad=0):
    runner = object.__new__(GenericTransformersRunner)
    runner.config = {"max_new_tokens": 2}
    runner.tokenizer = Tokenizer()
    runner.tokenizer.pad_token_id = pad
    runner.torch = SimpleNamespace(inference_mode=nullcontext)
    runner.model = SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=eos),
        parameters=lambda: iter([SimpleNamespace(device="cpu")]),
        generate=lambda **kwargs: Tensor([[11, 12] + continuation]),
    )
    result = runner._qa_predictions(["question"])
    assert runner.tokenizer.padding_side == "right"
    return result


@pytest.mark.parametrize("eos", [9, [2, 9]])
def test_model_stop_tokens_at_the_budget_are_not_reported_as_truncation(eos):
    assert predict(eos=eos, continuation=[7, 9]) == [("answer", False)]


def test_the_tokenizer_fallback_remains_available_without_model_eos():
    assert predict(eos=None, continuation=[7, 2]) == [("answer", False)]


def test_a_full_continuation_without_a_stop_token_is_still_truncated():
    assert predict(eos=[2, 9], continuation=[7, 8]) == [("answer", True)]


def test_a_short_continuation_is_complete():
    assert predict(eos=9, continuation=[7]) == [("answer", False)]


def test_shared_padding_and_stop_tokens_remain_complete():
    assert predict(eos=[2, 9], continuation=[7, 9], pad=9) == [("answer", False)]
