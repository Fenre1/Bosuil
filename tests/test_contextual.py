import unittest

import numpy as np

from investigation_rag.retrieval.contextual import contextual_scores, select


class ContextualTests(unittest.TestCase):
    def test_continuation_counts_once_and_fits_budget(self):
        scores = np.array([9, 0, 8, 7, 6, 5, 4])
        group = np.zeros(7)
        order = select(scores, group, np.arange(7), 7)
        self.assertEqual([i for i, _ in order], [0, 2, 3, 4, 1, 5, 6])
        self.assertEqual(order[4][1], "neighbor")
        for size in range(1, 8):
            self.assertEqual(select(scores, group, np.arange(7), size), order[:size])

    def test_no_promotion_across_file_or_missing_passage(self):
        scores = np.array([9, 0, 8, 7, 6, 5])
        group = np.zeros(6)
        for files, positions in [(np.array([1, 2, 2, 2, 2, 2]), np.arange(6)),
                                 (group, np.array([0, 2, 3, 4, 5, 6]))]:
            self.assertEqual(select(scores, files, positions, 5)[-1], (5, "primary"))

    def test_local_scores_respect_boundaries_and_empty_fts(self):
        scores = contextual_scores(np.array([1., 0., 0.]), np.zeros(3), np.zeros(3),
                                   np.array([1, 1, 2]), np.array([0, 1, 2]))
        np.testing.assert_allclose(scores, [.975, .05, 0.])

    def test_capped_length_and_lexical_bonus(self):
        scores = contextual_scores(np.zeros(3), np.array([0, 3, 6]), np.array([0, 2500, 5000]),
                                   np.arange(3), np.zeros(3))
        np.testing.assert_allclose(scores, [0., .09, .12])

    def test_arbitrary_depth_is_a_prefix(self):
        rng = np.random.default_rng(42)
        for n in (1, 12, 100):
            scores = rng.random(n)
            files = np.arange(n) // 10
            positions = np.arange(n) % 10
            args = (scores, files, positions)
            full = select(*args, n)
            self.assertEqual(len(set(i for i, role in full)), n)
            for k in (1, 3, 5, 8, 10, 12, 20, 30, 40, 80):
                self.assertEqual(select(*args, k), full[:k])

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            select([], [], [], 0)
