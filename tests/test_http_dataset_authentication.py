from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from meta_harness.runners import api_inference


def fetch(monkeypatch, expected_auth):
    runner = object.__new__(api_inference.ApiInferenceRunner)
    runner.dataset_revision = "a" * 40
    runner.requirements = SimpleNamespace(dataset=SimpleNamespace(
        repository_id="org/data", config="default", split="test",
    ))
    requests = []

    def open_page(request, **kwargs):
        requests.append(request)
        auth = request.get_header("Authorization") if isinstance(request, urllib.request.Request) else None
        if auth != expected_auth:
            raise urllib.error.HTTPError("https://datasets-server.huggingface.co/rows", 401,
                                         "Unauthorized", {}, None)
        response = BytesIO(json.dumps({
            "rows": [{"row_idx": 0, "row": {"text": "private data"}}],
            "num_rows_total": 1,
        }).encode())
        response.headers = Message()
        response.headers["X-Revision"] = "a" * 40
        return response

    monkeypatch.setattr(api_inference.urllib.request, "urlopen", open_page)
    assert runner._fetch_rows(0, 1) == ([{"text": "private data"}], 1)
    return requests[0]


@pytest.mark.parametrize(
    ("primary", "alias", "expected"),
    [("test-primary", None, "Bearer test-primary"),
     (None, "test-alias", "Bearer test-alias"),
     ("test-primary", "test-alias", "Bearer test-primary"),
     (None, None, None)],
)
def test_fallback_uses_the_configured_huggingface_credential(monkeypatch, primary, alias, expected):
    for key, value in (("HF_TOKEN", primary), ("HUGGINGFACE_TOKEN", alias)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    fetch(monkeypatch, expected)


def test_authorization_is_not_copied_to_a_redirected_request(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-private-token")
    original = fetch(monkeypatch, "Bearer test-private-token")
    redirected = urllib.request.HTTPRedirectHandler().redirect_request(
        original, None, 302, "Found", {}, "https://other.example/rows",
    )
    assert redirected.get_header("Authorization") is None
