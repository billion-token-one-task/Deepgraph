import sys
from typing import get_type_hints

import pytest

from meta_harness.runners.generic_transformers import _load_candidate


SOURCE = '''from __future__ import annotations
from dataclasses import dataclass
Alias = {alias}
@dataclass
class Settings:
    value: Alias
CANDIDATE_METHOD = "candidate"
def candidate_prompt(example, baseline_prompt):
    return baseline_prompt + str(Settings(example["value"]).value)
'''


def test_candidate_dataclass_can_resolve_its_module(tmp_path):
    path = tmp_path / "candidate.py"
    path.write_text(SOURCE.format(alias="str"))
    module, method, hook = _load_candidate(path, "generative_qa")
    assert method == "candidate"
    assert getattr(module, hook)({"value": "answer"}, "prefix ") == "prefix answer"
    assert get_type_hints(module.Settings) == {"value": str}


def test_distinct_candidate_files_keep_distinct_annotation_namespaces(tmp_path):
    modules = []
    for name, alias in (("one", "str"), ("two", "int")):
        path = tmp_path / (name + ".py")
        path.write_text(SOURCE.format(alias=alias))
        modules.append(_load_candidate(path, "generative_qa")[0])
    assert modules[0].__name__ != modules[1].__name__
    assert get_type_hints(modules[0].Settings) == {"value": str}
    assert get_type_hints(modules[1].Settings) == {"value": int}


def test_failed_execution_does_not_leave_a_partial_registered_module(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("raise RuntimeError('broken import')\n")
    before = set(sys.modules)
    with pytest.raises(RuntimeError, match="broken import"):
        _load_candidate(path, "generative_qa")
    assert {name for name in set(sys.modules) - before if name.startswith("deepgraph_candidate_adapter")} == set()
