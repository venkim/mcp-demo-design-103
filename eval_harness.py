from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import re

from eval_cases import DEV_CASES, HELD_OUT_CASES, REPORTED_CHALLENGES
from ticket_server import SYNTHETIC_TICKETS, Ticket, find_tickets


BASELINE_STOP_WORDS = {
    "a", "after", "an", "and", "are", "for", "from", "i", "in", "is", "it",
    "my", "of", "on", "or", "the", "to", "with",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Evaluation:
    recall_at_k: float
    mean_reciprocal_rank: float
    precision_at_1: float
    no_match_accuracy: float
    relevant_queries: int
    no_match_queries: int
    missed_queries: tuple[str, ...]
    wrong_top1_queries: tuple[str, ...]
    false_positive_queries: tuple[str, ...]


Search = Callable[[str, int], Sequence[Ticket]]


def original_overlap_search(query: str, limit: int = 5) -> list[Ticket]:
    """Reproduce the original lexical-overlap ranker for a stable comparison."""
    query_terms = {
        token for token in TOKEN_PATTERN.findall(query.casefold())
        if token not in BASELINE_STOP_WORDS
    }
    ranked = []
    for ticket in SYNTHETIC_TICKETS:
        ticket_terms = {
            token
            for token in TOKEN_PATTERN.findall(
                f"{ticket.subject} {ticket.body}".casefold()
            )
            if token not in BASELINE_STOP_WORDS
        }
        overlap = len(query_terms & ticket_terms)
        if overlap:
            ranked.append((overlap, ticket.ticket_id, ticket))
    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [ticket.model_copy() for _, _, ticket in ranked[:limit]]


def evaluate(
    search: Search,
    k: int = 3,
    cases: Sequence[tuple[str, frozenset[str]]] = DEV_CASES,
) -> Evaluation:
    if k < 1:
        raise ValueError("k must be at least 1.")

    relevant = [(query, expected) for query, expected in cases if expected]
    no_match = [(query, expected) for query, expected in cases if not expected]
    hits = 0
    top1_hits = 0
    reciprocal_rank_sum = 0.0
    misses = []
    wrong_top1 = []

    for query, expected in relevant:
        ranked_ids = [ticket.ticket_id for ticket in search(query, k)]
        if ranked_ids and ranked_ids[0] in expected:
            top1_hits += 1
        else:
            wrong_top1.append(query)
        first_relevant_rank = next(
            (rank for rank, ticket_id in enumerate(ranked_ids, start=1) if ticket_id in expected),
            None,
        )
        if first_relevant_rank is None:
            misses.append(query)
        else:
            hits += 1
            reciprocal_rank_sum += 1 / first_relevant_rank

    false_positives = [
        query for query, _ in no_match if search(query, k)
    ]
    correct_no_matches = len(no_match) - len(false_positives)

    return Evaluation(
        recall_at_k=hits / len(relevant) if relevant else 0.0,
        mean_reciprocal_rank=(
            reciprocal_rank_sum / len(relevant) if relevant else 0.0
        ),
        precision_at_1=top1_hits / len(relevant) if relevant else 0.0,
        no_match_accuracy=(
            correct_no_matches / len(no_match) if no_match else 0.0
        ),
        relevant_queries=len(relevant),
        no_match_queries=len(no_match),
        missed_queries=tuple(misses),
        wrong_top1_queries=tuple(wrong_top1),
        false_positive_queries=tuple(false_positives),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic ticket retrieval.")
    parser.add_argument(
        "--split",
        choices=("dev", "heldout", "reported", "both"),
        default="dev",
        help="Evaluate dev by default; run heldout only after freezing a ranker.",
    )
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    splits = {
        "dev": ("Dev (frozen)", DEV_CASES),
        "heldout": ("Held-out", HELD_OUT_CASES),
        "reported": ("Previously reported challenges", REPORTED_CHALLENGES),
    }
    selected = ("dev", "heldout") if args.split == "both" else (args.split,)

    for split_name in selected:
        name, cases = splits[split_name]
        baseline = evaluate(original_overlap_search, k=args.k, cases=cases)
        current = evaluate(find_tickets, k=args.k, cases=cases)
        print(
            f"{name}: {len(cases)} queries "
            f"({current.relevant_queries} relevant, {current.no_match_queries} no-match)"
        )
        print("ranker              recall@k  MRR    P@1    no-match accuracy")
        print(
            f"original overlap    {baseline.recall_at_k:.2f}      "
            f"{baseline.mean_reciprocal_rank:.2f}   {baseline.precision_at_1:.2f}   "
            f"{baseline.no_match_accuracy:.2f}"
        )
        print(
            f"BM25                {current.recall_at_k:.2f}      "
            f"{current.mean_reciprocal_rank:.2f}   {current.precision_at_1:.2f}   "
            f"{current.no_match_accuracy:.2f}"
        )
        if current.wrong_top1_queries:
            print("Wrong top-1 on relevant queries:")
            for query in current.wrong_top1_queries:
                print(f"  - {query}")
        if current.false_positive_queries:
            print("Results returned for expected no-match queries:")
            for query in current.false_positive_queries:
                print(f"  - {query}")


if __name__ == "__main__":
    main()
