import json

import pytest

from meta_harness.evidence_audit import _load_results, _raw_input_hashes


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
@pytest.mark.parametrize("ending", ["\n", "\r\n"])
@pytest.mark.parametrize("reader", ["results", "hashes"])
def test_prediction_values_do_not_create_jsonl_records(tmp_path, separator, ending, reader):
    rows = [
        {"prediction": f"first{separator}second", "input_sha256": "hash-1"},
        {"prediction": "中文 evidence", "input_sha256": "hash-2"},
    ]
    path = tmp_path / "raw_predictions.jsonl"
    path.write_bytes((ending.join(json.dumps(row, ensure_ascii=False) for row in rows)).encode("utf-8"))
    (tmp_path / "final_results.json").write_text('{"metric_name": "accuracy"}', encoding="utf-8")
    if reader == "results":
        assert _load_results(tmp_path)["rows"] == rows
    else:
        assert _raw_input_hashes(path) == {"hash-1", "hash-2"}


def test_empty_physical_records_are_ignored(tmp_path):
    path = tmp_path / "raw_predictions.jsonl"
    path.write_text('\n{"input_sha256": "hash"}\n \n', encoding="utf-8")
    assert _raw_input_hashes(path) == {"hash"}
