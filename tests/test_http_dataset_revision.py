from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace

import pytest

from meta_harness.runner_contract import RunnerContractError
from meta_harness.runners import api_inference


PIN = "a" * 40
OTHER = "b" * 40


def fetch(monkeypatch, revisions, requested=PIN):
    runner = object.__new__(api_inference.ApiInferenceRunner)
    runner.dataset_revision = requested
    runner.requirements = SimpleNamespace(dataset=SimpleNamespace(
        repository_id="org/data", config="default", split="test",
    ))
    pages = iter(enumerate(revisions))
    def open_page(*args, **kwargs):
        index, revision = next(pages)
        response = BytesIO(json.dumps({
            "rows": [{"row_idx": index, "row": {"text": str(index)}}],
            "num_rows_total": len(revisions),
        }).encode())
        response.headers = Message()
        if revision is not None:
            response.headers["X-Revision"] = revision
        return response
    monkeypatch.setattr(api_inference.urllib.request, "urlopen", open_page)
    monkeypatch.setattr(api_inference, "MAX_ROWS_PER_REQUEST", 1)
    rows, total = runner._fetch_rows(0, len(revisions))
    return runner, rows, total


@pytest.mark.parametrize("revisions", [[OTHER], [None], ["not-a-revision"], [PIN, OTHER]])
def test_pinned_or_mixed_revision_rows_are_refused(monkeypatch, revisions):
    with pytest.raises(RunnerContractError, match="revision"):
        fetch(monkeypatch, revisions)


def test_main_records_the_observed_commit_instead_of_a_symbolic_label(monkeypatch):
    runner, rows, total = fetch(monkeypatch, [PIN, PIN], requested="main")
    assert runner.dataset_revision == PIN
    assert rows == [{"text": "0"}, {"text": "1"}]
    assert total == 2


def test_nondefault_symbolic_ref_is_not_silently_replaced_by_viewer_main(monkeypatch):
    with pytest.raises(RunnerContractError, match="revision"):
        fetch(monkeypatch, [PIN], requested="experiment-branch")


def test_matching_pinned_revision_is_preserved(monkeypatch):
    runner, rows, _ = fetch(monkeypatch, [PIN])
    assert runner.dataset_revision == PIN
    assert rows == [{"text": "0"}]
