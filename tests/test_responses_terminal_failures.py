import json

import httpx
import pytest

from agents import llm_client


PROVIDER = {
    "name": "test", "base_url": "https://provider.invalid/v1",
    "api_key": "test-key", "model": "test-model", "protocol": "responses",
}


def call_stream(monkeypatch, events):
    body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, content=body, headers={"Content-Type": "text/event-stream"},
    ))
    client_type = httpx.Client
    monkeypatch.setattr(llm_client.httpx, "Client", lambda **kwargs: client_type(
        transport=transport, **kwargs,
    ))
    return llm_client._call_responses_api(PROVIDER, "system", "user", 100)


@pytest.mark.parametrize("terminal,reason", [
    ({"type": "response.failed", "response": {"error": {
        "code": "server_error", "message": "upstream generation failed",
    }}}, "upstream generation failed"),
    ({"type": "response.incomplete", "response": {"incomplete_details": {
        "reason": "max_output_tokens",
    }}}, "max_output_tokens"),
    ({"type": "error", "code": "invalid_prompt", "message": "request rejected"}, "request rejected"),
])
def test_failed_stream_does_not_return_partial_text(monkeypatch, terminal, reason):
    with pytest.raises(RuntimeError, match=reason):
        call_stream(monkeypatch, [
            {"type": "response.output_text.delta", "delta": "plausible but unfinished answer"},
            terminal,
        ])


def test_stream_rate_limit_uses_existing_retry_classification(monkeypatch):
    with pytest.raises(httpx.HTTPStatusError) as caught:
        call_stream(monkeypatch, [{
            "type": "error", "code": "rate_limit_exceeded", "message": "slow down",
        }])
    assert llm_client._is_rate_limit_error(caught.value)


def test_completed_response_still_returns_usage_and_served_model(monkeypatch):
    result = call_stream(monkeypatch, [
        {"type": "response.output_text.delta", "delta": "complete answer"},
        {"type": "response.completed", "response": {
            "model": "served-model", "usage": {"total_tokens": 9, "input_tokens": 6},
        }},
    ])
    assert result == ("complete answer", 9, 0, 6, None, "served-model")
