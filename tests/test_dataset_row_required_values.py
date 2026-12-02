import sys
from types import SimpleNamespace

import pytest

from meta_harness.runner_contract import RunnerContractError
from meta_harness.runners.api_inference import ApiInferenceRunner
from meta_harness.runners.generic_transformers import GenericTransformersRunner


def load_rows(monkeypatch, backend, rows, cap=3):
    runner_class = GenericTransformersRunner if backend == "local" else ApiInferenceRunner
    runner = object.__new__(runner_class)
    runner.config = {}
    runner.dataset_revision = "main"
    runner.requirements = SimpleNamespace(
        sample_cap=cap,
        dataset=SimpleNamespace(
            repository_id="org/data", config=None, split="test",
            field_mapping={"prompt": "question", "target": "answer"},
        ),
    )
    monkeypatch.delenv("DEEPGRAPH_RUNNER_EXAMPLE_OFFSET", raising=False)
    if backend == "local":
        monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows))
    else:
        monkeypatch.setitem(sys.modules, "datasets", None)
        monkeypatch.setattr(runner, "_fetch_rows", lambda offset, count: (rows[offset:offset + count], len(rows)))
    return runner.load_dataset()


@pytest.mark.parametrize("backend", ["local", "http"])
@pytest.mark.parametrize(
    "bad_row",
    [{"question": "Missing answer"}, {"answer": "Missing question"},
     {"question": "Null answer", "answer": None},
     {"question": None, "answer": "Null question"}],
)
def test_each_selected_row_is_checked_before_inference(monkeypatch, backend, bad_row):
    with pytest.raises(RunnerContractError, match="dataset_schema_mismatch.*row 1"):
        load_rows(monkeypatch, backend, [{"question": "Valid", "answer": "yes"}, bad_row])


@pytest.mark.parametrize("backend", ["local", "http"])
def test_false_zero_and_empty_text_remain_actual_values(monkeypatch, backend):
    rows = [
        {"question": "Count", "answer": 0, "optional": None},
        {"question": "Truth", "answer": False},
        {"question": "", "answer": ""},
    ]
    assert load_rows(monkeypatch, backend, rows) == rows


@pytest.mark.parametrize("backend", ["local", "http"])
def test_validation_is_limited_to_the_selected_window(monkeypatch, backend):
    selected = {"question": "Valid", "answer": "yes"}
    assert load_rows(monkeypatch, backend, [selected, {"answer": None}], cap=1) == [selected]
