import unittest

from eval_harness import CASES, evaluate, original_overlap_search
from ticket_server import find_tickets


class RetrievalEvaluationTests(unittest.TestCase):
    def test_eval_set_covers_requested_range(self):
        self.assertGreaterEqual(len(CASES), 20)
        self.assertLessEqual(len(CASES), 30)

    def test_normalized_search_improves_ranking_and_no_match_accuracy(self):
        baseline = evaluate(original_overlap_search, k=3)
        current = evaluate(find_tickets, k=3)

        self.assertGreater(current.mean_reciprocal_rank, baseline.mean_reciprocal_rank)
        self.assertGreater(current.no_match_accuracy, baseline.no_match_accuracy)
        self.assertGreaterEqual(current.recall_at_k, baseline.recall_at_k)
        self.assertFalse(current.missed_queries)
        self.assertFalse(current.false_positive_queries)


if __name__ == "__main__":
    unittest.main()
