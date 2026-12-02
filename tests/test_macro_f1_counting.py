"""Macro-F1 must preserve corpus scores without rescanning rows for each label."""
import random
import unittest
from unittest import mock

from meta_harness import runner_contract


def reference_f1(rows):
    pairs = [(runner_contract._normalize_text(row.get("target")), runner_contract._normalize_text(row.get("prediction"))) for row in rows]
    labels = sorted({target for target, _ in pairs} | {prediction for _, prediction in pairs})
    scores = []
    for label in labels:
        tp = sum(target == label and prediction == label for target, prediction in pairs)
        fp = sum(target != label and prediction == label for target, prediction in pairs)
        fn = sum(target == label and prediction != label for target, prediction in pairs)
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


class MacroF1CountingTests(unittest.TestCase):
    def test_scores_match_reference_across_class_distributions(self):
        rng = random.Random(20261202)
        labels = [" yes ", "YES", "no", "class-3", "", None, 0, False]
        for size in (1, 2, 17, 101):
            for _ in range(20):
                rows = [{"prediction": rng.choice(labels), "target": rng.choice(labels)} for _ in range(size)]
                self.assertEqual(runner_contract.recompute_metric(rows, "macro_f1"), reference_f1(rows))
                self.assertEqual(runner_contract.recompute_metric(rows, "f1"), reference_f1(rows))

    def test_normalization_work_is_linear_in_rows(self):
        rows = [{"prediction": f"class-{i}", "target": f"class-{i}"} for i in range(100)]
        with mock.patch.object(runner_contract, "_normalize_text", wraps=runner_contract._normalize_text) as normalize:
            self.assertEqual(runner_contract.recompute_metric(rows, "macro_f1"), 1.0)
        self.assertLessEqual(normalize.call_count, 2 * len(rows))
