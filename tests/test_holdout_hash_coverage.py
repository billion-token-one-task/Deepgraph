import json

import pytest

from meta_harness.evidence_audit import HOLDOUT_OFFSET, holdout_provenance_problem


def write_rows(path, rows):
    path.mkdir()
    (path / "raw_predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


@pytest.mark.parametrize("incomplete", [
    [], [{"prediction": "answer"}], [{"input_sha256": ""}],
    [{"input_sha256": "   "}],
    [{"input_sha256": "present"}, {"prediction": "unidentified"}],
])
@pytest.mark.parametrize("arm", ["audited", "holdout"])
def test_missing_input_identity_cannot_prove_disjointness(tmp_path, incomplete, arm):
    audited, holdout = tmp_path / "audited", tmp_path / "holdout"
    write_rows(audited, incomplete if arm == "audited" else [{"input_sha256": "a"}])
    write_rows(holdout, incomplete if arm == "holdout" else [{"input_sha256": "b"}])
    (holdout / "dataset_manifest.json").write_text(json.dumps({"example_offset": HOLDOUT_OFFSET}))
    assert holdout_provenance_problem(audited, holdout) == f"{arm}_input_hashes_missing"


def test_all_identified_disjoint_rows_still_pass(tmp_path):
    audited, holdout = tmp_path / "audited", tmp_path / "holdout"
    write_rows(audited, [{"input_sha256": "a"}, {"input_sha256": "a"}])
    write_rows(holdout, [{"input_sha256": "b"}])
    (holdout / "dataset_manifest.json").write_text(json.dumps({"example_offset": HOLDOUT_OFFSET}))
    assert holdout_provenance_problem(audited, holdout) == ""
