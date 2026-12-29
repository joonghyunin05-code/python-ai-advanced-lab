"""실습 폴더에서 python exercises/check.py를 실행합니다. 미완성 과제는 일부 검사가 실패합니다."""

import unittest

from challenge import LABELS, SCORES, choose, counts


class CountsTests(unittest.TestCase):
    def test_four_cells_and_equal_score(self):
        """임계값과 같은 0.65를 양성으로 처리해야 합니다."""
        self.assertEqual(counts(LABELS, SCORES, 0.65),
                         {"tp": 2, "fp": 1, "tn": 2, "fn": 1})

    def test_all_positive(self):
        self.assertEqual(counts([1, 0], [0, 0.12], 0),
                         {"tp": 1, "fp": 1, "tn": 0, "fn": 0})

    def test_upper_boundary_and_integers(self):
        result = counts([1, 0, 0], [0.99, 1, 0.3], 1)
        self.assertEqual(result, {"tp": 0, "fp": 1, "tn": 1, "fn": 1})
        self.assertTrue(all(type(n) is int for n in result.values()))

    def test_bad_threshold(self):
        for t in (-0.01, 1.01, float("nan"), float("inf"), "0.5", True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                counts(LABELS, SCORES, t)

    def test_bad_data(self):
        for y, s in [([], []), ([0, 1], [0]), ([2], [0]), ([0.1], [0.9]),
                     ([0], [float("nan")]), ([1], [float("inf")]),
                     ([1], [-1]), ([1], [1.1]), (["0"], [0.2]), ([0], ["x"])]:
            with self.subTest(y=y, s=s):
                with self.assertRaises(ValueError):
                    counts(y, s, 0.5)
                with self.assertRaises(ValueError):
                    choose(y, s)


class SelectionTests(unittest.TestCase):
    def test_default_cost(self):
        self.assertEqual(choose(LABELS, SCORES), 0.39)

    def test_equal_cost_prefers_higher(self):
        """비용 2는 0.39, 0.65, 0.95에서 모두 가능합니다."""
        self.assertEqual(choose(LABELS, SCORES, fn_cost=1), 0.95)

    def test_grid_not_observed_score(self):
        self.assertEqual(choose([1, 0], [0.759, 0.743]), 0.75)

    def test_grid_min(self):
        self.assertEqual(choose([1], [0]), 0.0)

    def test_grid_max(self):
        self.assertEqual(choose([0], [0.7]), 1.0)

    def test_repeated_scores_and_iterators(self):
        self.assertEqual(choose(iter([0, 1]), iter([0.55, 0.55])), 0.55)

    def test_bad_weight(self):
        for weight in (0, -1, 1.2, True, "5", None):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                choose(LABELS, SCORES, fn_cost=weight)


if __name__ == "__main__":
    unittest.main(verbosity=2)
