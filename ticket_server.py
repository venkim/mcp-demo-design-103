from __future__ import annotations

import math
import os
import re
from collections import Counter

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

server = MCPServer(
    "Synthetic Support Tickets",
    instructions=(
        "Use search_tickets to find fictional historical cases, get_ticket to retrieve "
        "one known case, and search_kb to find fictional troubleshooting guidance. "
        "Every returned record is synthetic and intended for local demonstrations."
    ),
)


class Ticket(BaseModel):
    ticket_id: str
    subject: str
    body: str
    resolution: str
    priority: str
    status: str
    synthetic: bool = True
    relevance_score: float | None = None


class KnowledgeArticle(BaseModel):
    article_id: str
    title: str
    body: str
    synthetic: bool = True
    relevance_score: float | None = None


SYNTHETIC_TICKETS: tuple[Ticket, ...] = (
    Ticket(
        ticket_id="SYN-1001",
        subject="Account locked after repeated MFA prompts",
        body=(
            "A fictional customer cannot sign in because the account became locked "
            "after several unexpected multi-factor authentication prompts."
        ),
        resolution=(
            "After confirming the account owner through the approved identity "
            "verification process, support cleared the lock and helped re-enroll MFA."
        ),
        priority="high",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1002",
        subject="Order remains pending after payment authorization",
        body=(
            "A fictional customer sees a payment authorization but the order page "
            "continues to show pending."
        ),
        resolution=(
            "The authorization had not settled. Support explained the expected "
            "processing window and advised against placing a duplicate order."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1003",
        subject="Duplicate subscription invoice",
        body=(
            "A fictional customer reports two invoice notifications for one "
            "subscription renewal."
        ),
        resolution=(
            "Billing confirmed there was one captured payment and one duplicate "
            "notification. The notification was corrected; no second charge was found."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1004",
        subject="Desktop app sync stops on a conflicting file",
        body=(
            "A fictional user reports that desktop synchronization repeatedly pauses "
            "on a file conflict after reconnecting to the network."
        ),
        resolution=(
            "Support identified the conflicting filename, confirmed the latest local "
            "copy was backed up, and guided the user through resolving the conflict."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1005",
        subject="Lost phone prevents MFA sign-in",
        body=(
            "A fictional customer replaced a phone and no longer has access to the "
            "authenticator used for multi-factor sign-in."
        ),
        resolution=(
            "Support directed the customer through the approved identity verification "
            "and account recovery process before resetting MFA enrollment."
        ),
        priority="high",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1006",
        subject="API requests intermittently return rate-limit errors",
        body=(
            "A fictional developer reports intermittent HTTP 429 responses from an "
            "API integration sending bursts of requests."
        ),
        resolution=(
            "Support recommended honoring the Retry-After header, applying bounded "
            "exponential backoff, and smoothing request bursts."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1007",
        subject="Unexpected MFA prompts without sign-in attempts",
        body=(
            "A fictional customer receives repeated push authentication prompts "
            "despite not trying to sign in."
        ),
        resolution=(
            "Support advised the customer to deny unrequested prompts, change the "
            "account password, and review active sessions."
        ),
        priority="high",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1008",
        subject="SMS verification code not delivered",
        body=(
            "A fictional customer cannot complete MFA sign-in because the text "
            "message containing a verification code does not arrive."
        ),
        resolution=(
            "Support verified the phone number, checked message delivery settings, "
            "and guided the customer through an alternate approved verification method."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1009",
        subject="Package shipment tracking has stopped updating",
        body=(
            "A fictional customer cannot see the latest courier location or delivery "
            "progress for a package that has shipped."
        ),
        resolution=(
            "Support confirmed the carrier had the parcel and provided the expected "
            "tracking update window."
        ),
        priority="normal",
        status="resolved",
    ),
    Ticket(
        ticket_id="SYN-1010",
        subject="Calendar invitation shows the wrong time zone",
        body=(
            "A fictional user sees a meeting invitation shifted by several hours "
            "because the event and account use different time zones."
        ),
        resolution=(
            "Support helped align the account and calendar time-zone settings and "
            "sent an updated invitation."
        ),
        priority="low",
        status="resolved",
    ),
)

SYNTHETIC_KB_ARTICLES: tuple[KnowledgeArticle, ...] = (
    KnowledgeArticle(
        article_id="KB-2001",
        title="Recovering access when an authenticator is unavailable",
        body=(
            "If a user lost or replaced their authenticator phone, use the approved "
            "identity verification and account recovery process before resetting MFA. "
            "Do not bypass identity checks."
        ),
    ),
    KnowledgeArticle(
        article_id="KB-2002",
        title="Responding to unexpected push authentication prompts",
        body=(
            "Tell users to deny authentication prompts they did not initiate, change "
            "their password through the approved process, and review active sessions. "
            "Escalate suspected account compromise."
        ),
    ),
    KnowledgeArticle(
        article_id="KB-2003",
        title="Troubleshooting missing SMS verification codes",
        body=(
            "Confirm the enrolled phone number and message delivery settings. If a "
            "code still does not arrive, use an approved alternate verification "
            "method; never ask the user to share a one-time code."
        ),
    ),
    KnowledgeArticle(
        article_id="KB-2004",
        title="Handling API HTTP 429 rate limits",
        body=(
            "Honor the Retry-After response header, use bounded exponential backoff, "
            "and smooth request bursts. Do not retry immediately in a tight loop."
        ),
    ),
    KnowledgeArticle(
        article_id="KB-2005",
        title="Checking duplicate subscription invoice notifications",
        body=(
            "Distinguish duplicate invoice notifications from duplicate captured "
            "payments. Confirm payment records with billing before promising a refund "
            "or telling the customer that a second charge occurred."
        ),
    ),
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
BM25_K1 = 1.5
BM25_B = 0.75


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    query_terms = set(_tokenize(query))
    tokenized_documents = [_tokenize(document) for document in documents]
    document_count = len(tokenized_documents)
    if not query_terms or not document_count:
        return [0.0] * document_count

    document_lengths = [len(document) for document in tokenized_documents]
    average_length = sum(document_lengths) / document_count
    document_frequencies = Counter(
        term for document in tokenized_documents for term in set(document)
    )
    scores = []

    for document, length in zip(tokenized_documents, document_lengths):
        term_frequencies = Counter(document)
        score = 0.0
        for term in query_terms:
            frequency = term_frequencies[term]
            if not frequency:
                continue
            inverse_document_frequency = math.log(
                1
                + (document_count - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_normalization = 1 - BM25_B + BM25_B * length / average_length
            score += (
                inverse_document_frequency
                * frequency
                * (BM25_K1 + 1)
                / (frequency + BM25_K1 * length_normalization)
            )
        scores.append(score)

    return scores


def _validate_search(query: str, limit: int, maximum: int = 10) -> None:
    if not query.strip():
        raise ValueError("Search query must not be empty.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= maximum:
        raise ValueError(f"Limit must be an integer between 1 and {maximum}.")


def find_tickets(query: str, limit: int = 5) -> list[Ticket]:
    _validate_search(query, limit)

    ranked = [
        (score, ticket.ticket_id, ticket)
        for score, ticket in zip(
            _bm25_scores(
                query,
                [f"{ticket.subject} {ticket.body}" for ticket in SYNTHETIC_TICKETS],
            ),
            SYNTHETIC_TICKETS,
        )
        if score > 0
    ]
    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [
        ticket.model_copy(update={"relevance_score": score})
        for score, _, ticket in ranked[:limit]
    ]


def get_ticket_by_id(ticket_id: str) -> Ticket:
    for ticket in SYNTHETIC_TICKETS:
        if ticket.ticket_id == ticket_id:
            return ticket.model_copy()
    raise ValueError(f"Ticket '{ticket_id}' was not found.")


def find_kb_articles(query: str, limit: int = 3) -> list[KnowledgeArticle]:
    _validate_search(query, limit, maximum=5)
    ranked = [
        (score, article.article_id, article)
        for score, article in zip(
            _bm25_scores(
                query,
                [f"{article.title} {article.body}" for article in SYNTHETIC_KB_ARTICLES],
            ),
            SYNTHETIC_KB_ARTICLES,
        )
        if score > 0
    ]
    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [
        article.model_copy(update={"relevance_score": score})
        for score, _, article in ranked[:limit]
    ]


@server.tool()
def search_tickets(query: str, limit: int = 5) -> list[Ticket]:
    """Search fictional historical support tickets by issue description."""
    try:
        return find_tickets(query, limit)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def get_ticket(ticket_id: str) -> Ticket:
    """Retrieve one fictional ticket by its exact ID."""
    try:
        return get_ticket_by_id(ticket_id)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@server.tool()
def search_kb(query: str, limit: int = 3) -> list[KnowledgeArticle]:
    """Search synthetic troubleshooting articles by issue description."""
    try:
        return find_kb_articles(query, limit)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def main() -> None:
    host = os.getenv("TICKET_MCP_HOST", "127.0.0.1")
    try:
        port = int(os.getenv("TICKET_MCP_PORT", "8001"))
    except ValueError as exc:
        raise ValueError("TICKET_MCP_PORT must be an integer.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("TICKET_MCP_PORT must be between 1 and 65535.")

    server.run(transport="streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
