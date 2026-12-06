"""Numeric zero and boolean labels are values, not missing predictions."""
import unittest

from meta_harness.runner_contract import _numeric, recompute_metric


class MetricZeroValueTests(unittest.TestCase):
    def test_zero_is_scored_as_a_numeric_answer(self):
        self.assertEqual(_numeric(0), 0.0)
        self.assertEqual(recompute_metric([{"prediction": 0, "target": "0"}], "numeric_accuracy"), 1.0)

    def test_zero_class_matches_its_text_representation(self):
        for metric in ("accuracy", "exact_match", "macro_f1", "f1"):
            with self.subTest(metric=metric):
                self.assertEqual(recompute_metric([{"prediction": 0, "target": "0"}], metric), 1.0)

    def test_missing_prediction_cannot_match_zero_class(self):
        for metric in ("accuracy", "exact_match", "macro_f1", "f1"):
            with self.subTest(metric=metric):
                self.assertEqual(recompute_metric([{"prediction": None, "target": 0}], metric), 0.0)

    def test_false_class_matches_false_text_and_not_missing(self):
        self.assertEqual(recompute_metric([{"prediction": False, "target": "false"}], "accuracy"), 1.0)
        self.assertEqual(recompute_metric([{"prediction": None, "target": False}], "accuracy"), 0.0)
