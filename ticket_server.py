from __future__ import annotations

import os
import re

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

server = MCPServer(
    "Synthetic Support Tickets",
    instructions=(
        "Search only the included synthetic support tickets. Every ticket is fictional "
        "and intended for local development and demonstrations."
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
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "after", "an", "and", "are", "but", "can", "for", "from", "got",
    "i", "in", "is", "it", "my", "now", "of", "on", "once", "only", "or",
    "page", "the", "to", "t", "we", "with",
}
_TERM_ALIASES = {
    "replace": "replace",
    "replaced": "replace",
    "swap": "replace",
    "swapped": "replace",
    "switch": "replace",
    "switched": "replace",
    "switching": "replace",
}


def _terms(text: str) -> set[str]:
    terms = set()
    for token in _TOKEN_PATTERN.findall(text.casefold()):
        if token in _STOP_WORDS:
            continue
        token = _TERM_ALIASES.get(token, token)
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
            token = token[:-1]
        terms.add(token)
    return terms


def find_tickets(query: str, limit: int = 5) -> list[Ticket]:
    if not query.strip():
        raise ValueError("Search query must not be empty.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10:
        raise ValueError("Limit must be an integer between 1 and 10.")

    query_terms = _terms(query)
    if not query_terms:
        return []

    ranked = []
    for ticket in SYNTHETIC_TICKETS:
        searchable_text = f"{ticket.subject} {ticket.body}"
        overlap = len(query_terms & _terms(searchable_text))
        if overlap:
            ranked.append((overlap, ticket.ticket_id, ticket))

    ranked.sort(key=lambda result: (-result[0], result[1]))
    return [ticket.model_copy() for _, _, ticket in ranked[:limit]]


@server.tool()
def search_tickets(query: str, limit: int = 5) -> list[Ticket]:
    """Search fictional historical support tickets by issue description."""
    try:
        return find_tickets(query, limit)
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
