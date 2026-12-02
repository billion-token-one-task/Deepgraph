"""A paired significance test needs unambiguous examples and identical targets."""
import unittest

from meta_harness.runner_contract import RunnerContractError, paired_permutation_test


def row(index, prediction="yes", target="yes"):
    return {"seed": 0, "sample_index": index, "prediction": prediction, "target": target}


class PermutationPairIdentityTests(unittest.TestCase):
    def test_duplicate_example_keys_are_refused_in_either_arm(self):
        for baseline, candidate in (
            ([row(0), row(0, "no")], [row(0)]),
            ([row(0)], [row(0), row(0, "no")]),
        ):
            with self.subTest(baseline=len(baseline), candidate=len(candidate)):
                with self.assertRaisesRegex(RunnerContractError, "duplicate_pair_keys"):
                    paired_permutation_test(baseline, candidate, "accuracy", permutations=5)

    def test_paired_examples_with_different_targets_are_refused(self):
        with self.assertRaisesRegex(RunnerContractError, "paired_target_mismatch"):
            paired_permutation_test([row(0)], [row(0, target="no")], "accuracy", permutations=5)

    def test_order_does_not_change_a_valid_pairing(self):
        baseline = [row(0, "no"), row(1)]
        candidate = [row(0), row(1)]
        expected = paired_permutation_test(baseline, candidate, "accuracy", permutations=20)
        self.assertEqual(paired_permutation_test(baseline, candidate[::-1], "accuracy", permutations=20), expected)

    def test_existing_partial_pairing_contract_is_preserved(self):
        result = paired_permutation_test([row(0), row(1)], [row(0), row(99)], "accuracy", permutations=5)
        self.assertEqual(result["n_pairs"], 1)
