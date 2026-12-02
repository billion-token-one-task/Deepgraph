"""Unrelated numeric text must not send retryable failures to auth recovery."""

import pytest

from meta_harness.failure_policy import FailureContext, classify_failure, decide_recovery


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("model download timeout after 1.403 seconds", "model_download_timeout"),
        ("model download timeout after 403.5 seconds", "model_download_timeout"),
        ("connection reset for model-401b", "network_transient"),
        ("timed out after 1403 milliseconds", "network_transient"),
        ("No module named 'package401'", "dependency_missing"),
    ],
)
def test_numeric_substrings_preserve_the_actual_failure(message, expected):
    reason = classify_failure(message=message, returncode=1)
    assert reason == expected
    decision = decide_recovery(
        FailureContext(reason, message, "code", "environment", 3600),
        fingerprint_seen=False,
    )
    assert decision.reason_code == expected
    if expected in {"model_download_timeout", "network_transient"}:
        assert decision.retryable


@pytest.mark.parametrize(
    "message",
    [
        "HTTP Error 401: Unauthorized",
        "Client error '403 Forbidden' for url https://example.test/model",
        "status_code=401",
        "request failed with HTTP status 403.",
        "HTTP status 401. Credentials are required.",
        "403",
        "authentication required",
        "gated repo access denied",
    ],
)
def test_actual_authentication_failures_still_require_credentials(message):
    assert classify_failure(message=message, returncode=1) == "authentication_required"
