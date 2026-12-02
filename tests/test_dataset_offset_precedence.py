from types import SimpleNamespace
import sys

import pytest

from meta_harness.runner_contract import RunnerContractError
from meta_harness.runners.generic_transformers import GenericTransformersRunner
from meta_harness.runners.api_inference import ApiInferenceRunner


@pytest.mark.parametrize("config,expected", [
    ({"runtime_adjustments": {"example_offset": 0}, "example_offset": 3}, 0),
    ({"example_offset": 0}, 0),
    ({"runtime_adjustments": {"example_offset": "0"}, "example_offset": 3}, 0),
    ({"example_offset": -3}, 0),
    ({"runtime_adjustments": {"example_offset": None}, "example_offset": 2}, 2),
])
@pytest.mark.parametrize("backend", ["local", "http"])
def test_dataset_window_uses_first_explicit_offset(monkeypatch, config, expected, backend):
    monkeypatch.setenv("DEEPGRAPH_RUNNER_EXAMPLE_OFFSET", "4")
    rows = [{"question": str(i), "answer": "answer"} for i in range(8)]
    runner_type = GenericTransformersRunner if backend == "local" else ApiInferenceRunner
    runner = object.__new__(runner_type)
    runner.config = config
    runner.dataset_revision = "revision"
    runner.requirements = SimpleNamespace(
        sample_cap=2,
        dataset=SimpleNamespace(repository_id="org/data", config="default", split="test",
                                field_mapping={"prompt": "question", "target": "answer"}),
    )
    if backend == "local":
        monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *args, **kwargs: rows))
    else:
        def missing_dependency(self):
            raise RunnerContractError("dependency_missing", "datasets")
        monkeypatch.setattr(GenericTransformersRunner, "load_dataset", missing_dependency)
        runner._fetch_rows = lambda offset, cap: (rows[offset:offset + cap], len(rows))
    assert runner.load_dataset() == rows[expected:expected + 2]
    assert runner.example_offset == expected
