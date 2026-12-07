from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import re

from ticket_server import SYNTHETIC_TICKETS, Ticket, find_tickets


BASELINE_STOP_WORDS = {
    "a", "after", "an", "and", "are", "for", "from", "i", "in", "is", "it",
    "my", "of", "on", "or", "the", "to", "with",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


CASES: tuple[tuple[str, frozenset[str]], ...] = (
    ("can't log in, authenticator not working", frozenset({"SYN-1001", "SYN-1005"})),
    ("my account is locked after MFA codes", frozenset({"SYN-1001"})),
    ("sign-in keeps failing after repeated authentication challenges", frozenset({"SYN-1001"})),
    ("new phone and lost my 2FA access", frozenset({"SYN-1005"})),
    ("billing charged twice for renewal", frozenset({"SYN-1003"})),
    ("duplicate charge for my subscription renewal", frozenset({"SYN-1003"})),
    ("got two invoices but only renewed once", frozenset({"SYN-1003"})),
    ("payment still pending on my order", frozenset({"SYN-1002"})),
    ("card authorized but order isn't confirmed", frozenset({"SYN-1002"})),
    ("order processing stuck after payment was accepted", frozenset({"SYN-1002"})),
    ("sync hangs on conflicting file after reconnect", frozenset({"SYN-1004"})),
    ("desktop client won't synchronize because of file conflict", frozenset({"SYN-1004"})),
    ("uploads stop after network reconnect and conflict", frozenset({"SYN-1004"})),
    ("HTTP 429 from our integration", frozenset({"SYN-1006"})),
    ("API returns too many requests", frozenset({"SYN-1006"})),
    ("rate limit errors when sending bursts", frozenset({"SYN-1006"})),
    ("account login is locked and my mobile authenticator is broken", frozenset({"SYN-1001", "SYN-1005"})),
    ("I lost access to the authenticator after switching phones", frozenset({"SYN-1005"})),
    ("subscription renewal generated two invoice notices", frozenset({"SYN-1003"})),
    ("where is my order after payment authorization", frozenset({"SYN-1002"})),
    ("desktop sync pauses due file collision", frozenset({"SYN-1004"})),
    ("integration is throttled with too many requests status", frozenset({"SYN-1006"})),
    ("we swapped phones and now can't pass the sign in verification step", frozenset({"SYN-1005"})),
    ("password reset email never arrives", frozenset()),
    ("printer toner keeps smearing", frozenset()),
    ("cancel my flight reservation", frozenset()),
    ("change the color theme on my profile page", frozenset()),
    ("export my spreadsheet as a PDF", frozenset()),
)


@dataclass(frozen=True)
class Evaluation:
    recall_at_k: float
    mean_reciprocal_rank: float
    no_match_accuracy: float
    relevant_queries: int
    no_match_queries: int
    missed_queries: tuple[str, ...]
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


def evaluate(search: Search, k: int = 3) -> Evaluation:
    if k < 1:
        raise ValueError("k must be at least 1.")

    relevant = [(query, expected) for query, expected in CASES if expected]
    no_match = [(query, expected) for query, expected in CASES if not expected]
    hits = 0
    reciprocal_rank_sum = 0.0
    misses = []

    for query, expected in relevant:
        ranked_ids = [ticket.ticket_id for ticket in search(query, k)]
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
        no_match_accuracy=(
            correct_no_matches / len(no_match) if no_match else 0.0
        ),
        relevant_queries=len(relevant),
        no_match_queries=len(no_match),
        missed_queries=tuple(misses),
        false_positive_queries=tuple(false_positives),
    )


def main() -> None:
    k = 3
    baseline = evaluate(original_overlap_search, k=k)
    improved = evaluate(find_tickets, k=k)
    print(f"queries={len(CASES)} relevant={improved.relevant_queries} no_match={improved.no_match_queries}")
    print("                    recall@3  MRR     no-match accuracy")
    print(
        f"original overlap    {baseline.recall_at_k:.2f}      "
        f"{baseline.mean_reciprocal_rank:.2f}    {baseline.no_match_accuracy:.2f}"
    )
    print(
        f"normalized search   {improved.recall_at_k:.2f}      "
        f"{improved.mean_reciprocal_rank:.2f}    {improved.no_match_accuracy:.2f}"
    )
    if improved.missed_queries:
        print("Missed relevant queries:")
        for query in improved.missed_queries:
            print(f"  - {query}")
    if improved.false_positive_queries:
        print("False positives on no-match queries:")
        for query in improved.false_positive_queries:
            print(f"  - {query}")


if __name__ == "__main__":
    main()
