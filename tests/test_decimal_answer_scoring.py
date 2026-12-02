import pytest

from meta_harness.runner_contract import recompute_metric


@pytest.mark.parametrize("prediction,target", [
    ("9007199254740992", "9007199254740993"),
    ("0.10000000000000000001", "0.10000000000000000002"),
    ("9" * 400, "8" * 400),
    ("1e3", "3"),
])
def test_distinct_decimal_answers_do_not_collapse_to_a_match(prediction, target):
    assert recompute_metric([{"prediction": prediction, "target": target}], "numeric_accuracy") == 0.0


@pytest.mark.parametrize("prediction,target", [
    ("The answer is 1e3", "1000"),
    ("#### -1.25e-3", "-0.00125"),
    (".5", "0.5"),
    ("+2.0E+4", "20,000"),
])
def test_equivalent_decimal_notation_scores_as_equal(prediction, target):
    assert recompute_metric([{"prediction": prediction, "target": target}], "numeric_accuracy") == 1.0


def test_ordinary_marked_answers_remain_supported():
    assert recompute_metric([{"prediction": "#### 1,234", "target": "1234.0"}], "numeric_accuracy") == 1.0
