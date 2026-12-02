"""An answer marker in an invented next question must not override this answer."""
import unittest

from meta_harness.runner_contract import _numeric, recompute_metric


class NumericContinuationMarkerTests(unittest.TestCase):
    def test_only_a_marker_before_the_continuation_can_win(self):
        for marker in ("Question:", "Problem:", "Q:", "QUESTION:"):
            with self.subTest(marker=marker):
                text = f"The answer is 12.\n\n{marker} another example\n#### 500"
                self.assertEqual(_numeric(text), 12.0)

    def test_continuation_cannot_supply_a_missing_answer(self):
        text = "I cannot solve this.\nQuestion: invented question\n#### 7"
        self.assertIsNone(_numeric(text))

    def test_metric_uses_the_original_question_answer(self):
        rows = [
            {"prediction": "The result is 12.\nQuestion: another\n#### 500", "target": "12"},
            {"prediction": "No answer.\nProblem: another\n#### 9", "target": "9"},
        ]
        self.assertEqual(recompute_metric([rows[0]], "numeric_accuracy"), 1.0)
        self.assertEqual(recompute_metric([rows[1]], "numeric_accuracy"), 0.0)

    def test_original_marker_still_has_priority(self):
        self.assertEqual(_numeric("#### 12 then 45\nQuestion: another\n#### 500"), 12.0)
