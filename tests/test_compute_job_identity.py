from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from meta_harness import compute
from meta_harness.compute import (
    BackendCapability, ComputeBackendError, ComputeJob, ComputeScheduler,
    ComputeSubmission, CPUBackend,
)


JOB = ComputeJob("cpu", "job-1", "operation-1", "running")
REQUEST = ComputeSubmission(1, 2, "pilot", 3, "operation-1", "run", "run/1", 60)


@pytest.mark.parametrize("method", ["status", "heartbeat", "cancel"])
def test_transport_cannot_substitute_a_different_job(method):
    transport = Mock()
    getattr(transport, method).return_value = replace(JOB, backend_job_id="job-2")
    with pytest.raises(ComputeBackendError, match="identity"):
        getattr(CPUBackend(transport), method)("job-1")


def test_submission_cannot_substitute_another_operation():
    transport = Mock()
    transport.submit.return_value = replace(JOB, idempotency_key="operation-2")
    with pytest.raises(ComputeBackendError, match="identity"):
        CPUBackend(transport).submit(REQUEST)


@pytest.mark.parametrize("changed", [
    {"backend_job_id": "job-2"},
    {"idempotency_key": "operation-2"},
    {"backend_kind": "local_gpu"},
])
def test_scheduler_rejects_wrong_identity_before_persistence(changed):
    store = Mock()
    backend = SimpleNamespace(kind="cpu", status=Mock(return_value=replace(JOB, **changed)))
    scheduler = ComputeScheduler([backend], job_store=store)
    with pytest.raises(ComputeBackendError, match="identity"):
        scheduler.refresh_and_settle(JOB, requirements=())
    assert store.mock_calls == []


def test_custom_backend_submission_is_checked_before_binding(monkeypatch):
    monkeypatch.setattr(compute, "authorize", lambda *args: None)
    store = Mock()
    store.claim.return_value = compute.ComputeClaim(4, True, "cpu", "operation-1", "submitting")
    backend = SimpleNamespace(
        kind="cpu", capability=lambda: BackendCapability("cpu", True),
        submit=lambda request: replace(JOB, idempotency_key="operation-2"),
    )
    scheduler = ComputeScheduler([backend], job_store=store)
    with pytest.raises(ComputeBackendError, match="outcome_unknown"):
        scheduler.submit(REQUEST, grant=None, preferred_backends=["cpu"])
    store.bind_submitted_job.assert_not_called()
    store.mark_submission_unknown.assert_called_once()


def test_matching_job_still_records_backend_state():
    transport = Mock()
    transport.status.return_value = JOB
    store = Mock()
    scheduler = ComputeScheduler([CPUBackend(transport)], job_store=store)
    assert scheduler.refresh_and_settle(JOB, requirements=()) == JOB
    store.record_backend_state.assert_called_once_with(JOB)
