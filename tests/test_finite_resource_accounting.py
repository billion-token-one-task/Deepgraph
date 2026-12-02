"""NaN and infinity cannot participate in a hard resource budget or usage ledger."""
import unittest

from contracts.agenda import BudgetReservation, ResearchAgenda
from contracts.base import ContractValidationError
from contracts.meta_harness import OutcomeRecord, ResourceGrant


class FiniteResourceAccountingTests(unittest.TestCase):
    def test_agenda_gpu_budget_and_balances_must_be_finite(self):
        for field in ("gpu_hours_budget", "gpu_hours_spent", "gpu_hours_reserved"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    agenda = ResearchAgenda(name="bounded", focus=["ml"], token_budget=1000, **{field: value})
                    with self.assertRaises(ContractValidationError):
                        agenda.validate()

    def test_reservation_gpu_cap_must_be_finite(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                reservation = BudgetReservation(agenda_id=1, operation="test", idempotency_key="one", token_cap=1, gpu_hours_cap=value)
                with self.assertRaises(ContractValidationError):
                    reservation.validate()

    def test_grant_gpu_cap_must_be_finite(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                grant = ResourceGrant(agenda_id=1, idea_id=2, decision_packet_id=3, stage="pilot", token_cap=1, max_gpu_hours=value, backend_allowlist=["cpu"], artifact_requirements=["result"], expires_at="2100-01-01T00:00:00+00:00", grant_reason="test", idempotency_key="one")
                with self.assertRaises(ContractValidationError):
                    grant.validate()

    def test_outcome_gpu_and_wall_usage_must_be_finite(self):
        for field in ("actual_gpu_hours", "wall_seconds"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    outcome = OutcomeRecord(agenda_id=1, idea_id=2, resource_grant_id=3, execution_result="completed", artifact_manifest={"result": "result.json"}, **{field: value})
                    with self.assertRaises(ContractValidationError):
                        outcome.validate()
