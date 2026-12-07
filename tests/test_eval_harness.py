import unittest

from eval_cases import DEV_CASES, HELD_OUT_CASES
from eval_harness import evaluate, original_overlap_search
from ticket_server import Ticket, find_tickets


class RetrievalEvaluationTests(unittest.TestCase):
    def test_eval_set_covers_requested_range(self):
        self.assertGreaterEqual(len(DEV_CASES), 20)
        self.assertLessEqual(len(DEV_CASES), 30)
        self.assertEqual(len(HELD_OUT_CASES), 15)

    def test_bm25_eval_reports_precision_at_one_and_query_level_metrics(self):
        baseline = evaluate(original_overlap_search, k=3, cases=DEV_CASES)
        current = evaluate(find_tickets, k=3, cases=DEV_CASES)

        for result in (baseline, current):
            self.assertGreaterEqual(result.precision_at_1, 0)
            self.assertLessEqual(result.precision_at_1, 1)
            self.assertEqual(result.relevant_queries + result.no_match_queries, len(DEV_CASES))

    def test_precision_at_one_penalizes_a_wrong_first_result(self):
        expected = Ticket(
            ticket_id="SYN-1001",
            subject="Expected",
            body="",
            resolution="",
            priority="normal",
            status="resolved",
        )
        distractor = expected.model_copy(update={"ticket_id": "SYN-1002"})

        def search(_query, limit):
            return [distractor, expected][:limit]

        result = evaluate(
            search,
            k=2,
            cases=(("relevant", frozenset({"SYN-1001"})),),
        )

        self.assertEqual(result.recall_at_k, 1.0)
        self.assertEqual(result.mean_reciprocal_rank, 0.5)
        self.assertEqual(result.precision_at_1, 0.0)


if __name__ == "__main__":
    unittest.main()
