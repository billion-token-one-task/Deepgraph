import json

import pytest

from meta_harness.evidence_audit import EvidenceAuditError, build_claim_ledger


def artifacts(path, **overrides):
    final = {
        "metric_name": "accuracy", "baseline_method": "base", "candidate_method": "candidate",
        "baseline_metric_value": 0.5, "metric_value": 0.5, "p_value": 0.2,
    }
    final.update(overrides)
    (path / "final_results.json").write_text(json.dumps(final), encoding="utf-8")
    rows = [
        {"method": method, "prediction": answer, "target": "yes"}
        for method in ("base", "candidate") for answer in ("yes", "no")
    ]
    (path / "raw_predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize("field", ["baseline_metric_value", "metric_value"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "NaN", None, "not-a-number"])
def test_invalid_metric_cannot_produce_verified_ledger(tmp_path, field, value):
    artifacts(tmp_path, **{field: value})
    with pytest.raises(EvidenceAuditError):
        build_claim_ledger(tmp_path)
    assert not (tmp_path / "claim_ledger.json").exists()


@pytest.mark.parametrize("p_value", [-0.1, 1.1])
def test_out_of_range_significance_cannot_produce_verified_ledger(tmp_path, p_value):
    artifacts(tmp_path, p_value=p_value)
    with pytest.raises(EvidenceAuditError, match="p-value"):
        build_claim_ledger(tmp_path)
    assert not (tmp_path / "claim_ledger.json").exists()


def test_valid_measurement_still_builds_ledger(tmp_path):
    artifacts(tmp_path)
    ledger, _ = build_claim_ledger(tmp_path)
    assert json.loads(ledger.read_text())["claims"][0]["p_value"] == 0.2
