from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from meta_harness.runners import api_inference


def run_fetch(monkeypatch, *, offset, cap, total=3, report_total=True):
    runner = object.__new__(api_inference.ApiInferenceRunner)
    runner.dataset_revision = "a" * 40
    runner.requirements = SimpleNamespace(dataset=SimpleNamespace(
        repository_id="org/data", config="default", split="test",
    ))
    calls = []

    def open_page(request, **kwargs):
        url = getattr(request, "full_url", request)
        query = parse_qs(urlparse(url).query)
        start, length = int(query["offset"][0]), int(query["length"][0])
        calls.append((start, length))
        payload = {"rows": [
            {"row_idx": i, "row": {"text": str(i)}}
            for i in range(start, min(total, start + length))
        ]}
        if report_total:
            payload["num_rows_total"] = total
        response = BytesIO(json.dumps(payload).encode())
        response.headers = Message()
        response.headers["X-Revision"] = "a" * 40
        return response

    monkeypatch.setattr(api_inference.urllib.request, "urlopen", open_page)
    monkeypatch.setattr(api_inference, "MAX_ROWS_PER_REQUEST", 2)
    rows, observed_total = runner._fetch_rows(offset, cap)
    return calls, rows, observed_total


@pytest.mark.parametrize(
    ("offset", "cap", "expected_calls"),
    [(0, 10, [(0, 2), (2, 1)]), (2, 10, [(2, 2)])],
)
def test_pagination_stops_at_the_advertised_split_boundary(
    monkeypatch, offset, cap, expected_calls,
):
    calls, rows, total = run_fetch(monkeypatch, offset=offset, cap=cap)
    assert rows == [{"text": str(i)} for i in range(offset, 3)]
    assert total == 3
    assert calls == expected_calls


def test_an_unknown_total_can_still_be_discovered_by_an_empty_page(monkeypatch):
    calls, rows, total = run_fetch(monkeypatch, offset=0, cap=10, report_total=False)
    assert calls == [(0, 2), (2, 2), (3, 2)]
    assert len(rows) == total == 3


def test_the_requested_cap_remains_the_upper_bound(monkeypatch):
    calls, rows, total = run_fetch(monkeypatch, offset=0, cap=1)
    assert calls == [(0, 1)]
    assert rows == [{"text": "0"}]
    assert total == 3
