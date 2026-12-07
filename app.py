from __future__ import annotations

import asyncio
import html
import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx2
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client

logger = logging.getLogger("support_ticket_assist")
app = FastAPI(title="Support Ticket Assist")

FIELD_ALIASES = {
    "message": ("message", "text"),
    "id": ("ticket_id", "case_id", "id", "ticket_number", "number"),
    "subject": ("subject", "title", "summary"),
    "body": ("body", "description", "question", "issue"),
    "resolution": ("resolution", "answer", "solution", "response"),
    "priority": ("priority", "severity"),
    "status": ("status", "state"),
    "url": ("url", "ticket_url", "link"),
    "synthetic": ("synthetic", "is_synthetic"),
}
RESULT_KEYS = ("tickets", "results", "items", "records", "matches", "data", "result")


@dataclass(frozen=True)
class Settings:
    server_url: str | None
    search_tool: str
    search_arguments: dict[str, Any]
    ticket_field_map: dict[str, str]
    request_timeout: float
    bearer_token: str | None

    @classmethod
    def from_env(cls) -> Settings:
        raw_arguments = os.getenv(
            "MCP_SEARCH_ARGUMENTS_JSON",
            '{"query":"{query}","limit":5}',
        )
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("MCP_SEARCH_ARGUMENTS_JSON must be valid JSON.") from exc
        if not isinstance(arguments, dict):
            raise ValueError("MCP_SEARCH_ARGUMENTS_JSON must be a JSON object.")

        raw_field_map = os.getenv("MCP_TICKET_FIELD_MAP_JSON", "{}")
        try:
            field_map = json.loads(raw_field_map)
        except json.JSONDecodeError as exc:
            raise ValueError("MCP_TICKET_FIELD_MAP_JSON must be valid JSON.") from exc
        if not isinstance(field_map, dict) or any(
            field not in FIELD_ALIASES or not isinstance(source, str) or not source.strip()
            for field, source in field_map.items()
        ):
            raise ValueError(
                "MCP_TICKET_FIELD_MAP_JSON must map supported display fields to field names."
            )

        try:
            timeout = float(os.getenv("MCP_REQUEST_TIMEOUT_SECONDS", "15"))
        except ValueError as exc:
            raise ValueError("MCP_REQUEST_TIMEOUT_SECONDS must be a number.") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                "MCP_REQUEST_TIMEOUT_SECONDS must be a finite number greater than zero."
            )

        return cls(
            server_url=os.getenv("MCP_SERVER_URL"),
            search_tool=os.getenv("MCP_SEARCH_TOOL", "search_tickets"),
            search_arguments=arguments,
            ticket_field_map=field_map,
            request_timeout=timeout,
            bearer_token=os.getenv("MCP_BEARER_TOKEN"),
        )


class MCPIntegrationError(Exception):
    pass


def build_search_arguments(template: dict[str, Any], query: str) -> dict[str, Any]:
    def substitute(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace("{query}", query)
        if isinstance(value, list):
            return [substitute(item) for item in value]
        if isinstance(value, dict):
            return {key: substitute(item) for key, item in value.items()}
        return value

    return substitute(template)


def _text_from_result(result: Any) -> str:
    chunks = []
    for block in getattr(result, "content", []):
        text = getattr(block, "text", None)
        if isinstance(text, str):
            chunks.append(text)
    return "\n".join(chunks).strip()


def _decode_payload(result: Any) -> Any:
    if getattr(result, "is_error", False):
        raise MCPIntegrationError("The ticket search tool reported an error.")

    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured

    text = _text_from_result(result)
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"response": text}


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []

    for key in RESULT_KEYS:
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            nested = _records_from_payload(value)
            if nested:
                return nested
        if key == "result" and isinstance(value, str) and value.strip():
            return [{"message": value.strip()}]

    if any(alias in payload for aliases in FIELD_ALIASES.values() for alias in aliases):
        return [payload]
    if isinstance(payload.get("response"), str):
        return [{"message": payload["response"]}]
    return []


def _first_value(record: dict[str, Any], field: str, field_map: dict[str, str]) -> str:
    aliases = ([field_map[field]] if field in field_map else []) + list(FIELD_ALIASES[field])
    for alias in aliases:
        value = record.get(alias)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def normalize_results(
    payload: Any, field_map: dict[str, str] | None = None
) -> list[dict[str, str]]:
    field_map = field_map or {}
    normalized = []
    for record in _records_from_payload(payload):
        item = {
            field: _first_value(record, field, field_map)
            for field in FIELD_ALIASES
        }
        item["details"] = json.dumps(record, ensure_ascii=False, indent=2, default=str)
        normalized.append(item)
    return normalized


def _exception_group_leaves(error: ExceptionGroup) -> list[Exception]:
    leaves = []
    for nested in error.exceptions:
        if isinstance(nested, ExceptionGroup):
            leaves.extend(_exception_group_leaves(nested))
        else:
            leaves.append(nested)
    return leaves


def _valid_ticket_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


async def search_tickets(query: str, settings: Settings | None = None) -> list[dict[str, str]]:
    settings = settings or Settings.from_env()
    if not settings.server_url:
        raise MCPIntegrationError("MCP_SERVER_URL is not configured.")
    if not settings.search_tool.strip():
        raise MCPIntegrationError("MCP_SEARCH_TOOL is not configured.")

    headers = {}
    if settings.bearer_token:
        headers["Authorization"] = f"Bearer {settings.bearer_token}"
    timeout = settings.request_timeout

    async def perform_search() -> list[dict[str, str]]:
        async with httpx2.AsyncClient(
            headers=headers,
            timeout=httpx2.Timeout(timeout, connect=min(timeout, 5.0)),
        ) as http_client:
            transport = streamable_http_client(settings.server_url, http_client=http_client)
            async with Client(transport) as client:
                available_tools = await client.list_tools()
                if not any(tool.name == settings.search_tool for tool in available_tools.tools):
                    raise MCPIntegrationError(
                        f"Configured MCP search tool '{settings.search_tool}' was not found."
                    )
                result = await client.call_tool(
                    settings.search_tool,
                    build_search_arguments(settings.search_arguments, query),
                )
                return normalize_results(_decode_payload(result), settings.ticket_field_map)

    try:
        return await asyncio.wait_for(perform_search(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise MCPIntegrationError("Ticket search timed out. Please try again.") from exc
    except MCPIntegrationError:
        raise
    except ExceptionGroup as exc:
        leaves = _exception_group_leaves(exc)
        integration_error = next(
            (error for error in leaves if isinstance(error, MCPIntegrationError)),
            None,
        )
        if integration_error:
            raise integration_error from exc
        if leaves and all(
            isinstance(error, (MCPError, httpx2.HTTPError, OSError))
            for error in leaves
        ):
            logger.warning("Ticket search failed (ExceptionGroup).")
            raise MCPIntegrationError(
                "Could not reach the ticket search service. Please try again or search manually."
            ) from exc
        raise
    except (MCPError, httpx2.HTTPError, OSError) as exc:
        logger.warning("Ticket search failed (%s).", type(exc).__name__)
        raise MCPIntegrationError(
            "Could not reach the ticket search service. Please try again or search manually."
        ) from exc


def _e(value: str) -> str:
    return html.escape(value, quote=True)


def _page(query: str = "", results: list[dict[str, str]] | None = None, error: str = "") -> str:
    safe_query = _e(query)
    content = ""
    if error:
        content = f'<p class="notice error" role="alert">{_e(error)}</p>'
    elif results is not None and not results:
        content = (
            '<p class="notice">No tickets were returned. This is not evidence that no '
            "similar case exists; try different terms or search your ticket system manually.</p>"
        )
    elif results:
        cards = []
        if any(
            result.get("synthetic", "").casefold() in {"true", "yes", "1"}
            for result in results
        ):
            cards.append(
                '<p class="notice" role="status"><strong>Synthetic demo data:</strong> '
                "These tickets are fictional and are not customer history.</p>"
            )
        for index, result in enumerate(results, start=1):
            if result["message"] and not any(
                result[field] for field in ("id", "subject", "body", "resolution")
            ):
                cards.append(
                    f'<div class="notice"><h2>Ticket search response</h2>'
                    f'<p>{_e(result["message"])}</p></div>'
                )
                continue
            ticket_id = result["id"] or f"Search result {index} (ticket ID not provided)"
            heading = (
                f'<a href="{_e(result["url"])}" target="_blank" rel="noopener noreferrer">'
                f'{_e(ticket_id)}</a>'
                if result["url"] and _valid_ticket_url(result["url"])
                else _e(ticket_id)
            )
            fields = []
            for label, key in (
                ("Subject", "subject"),
                ("Priority", "priority"),
                ("Status", "status"),
                ("Issue", "body"),
                ("Resolution / response", "resolution"),
            ):
                if result[key]:
                    fields.append(
                        f'<div class="field"><h3>{label}</h3><p>{_e(result[key])}</p></div>'
                    )
            if not fields:
                fields.append(
                    f'<div class="field"><h3>Ticket data</h3><pre>{_e(result["details"])}</pre></div>'
                )
            cards.append(f'<article class="ticket"><h2>{heading}</h2>{"".join(fields)}</article>')
        content = (
            '<p class="notice">Results are retrieved from the configured ticket server. '
            "Check the source ticket and confirm it applies before advising the customer.</p>"
            + "".join(cards)
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Support Ticket Assist</title>
  <style>
    :root {{ color-scheme: light; font-family: system-ui, sans-serif; color: #172033; background: #f4f6fa; }}
    body {{ margin: 0; }} main {{ max-width: 860px; margin: 48px auto; padding: 0 20px; }}
    h1 {{ margin-bottom: 8px; }} .intro {{ color: #536078; margin-top: 0; }}
    form, .ticket, .notice {{ background: white; border: 1px solid #dce2ec; border-radius: 12px; padding: 20px; }}
    label {{ display: block; font-weight: 650; margin-bottom: 8px; }}
    textarea {{ box-sizing: border-box; width: 100%; min-height: 130px; padding: 12px; border: 1px solid #aeb9ca; border-radius: 8px; font: inherit; }}
    button {{ margin-top: 12px; padding: 10px 16px; border: 0; border-radius: 8px; color: white; background: #2157c5; font: inherit; font-weight: 650; cursor: pointer; }}
    button:focus-visible, textarea:focus-visible, a:focus-visible {{ outline: 3px solid #f0ad00; outline-offset: 2px; }}
    .notice {{ margin: 20px 0; }} .error {{ border-color: #d33; color: #8c1717; }}
    .ticket {{ margin: 16px 0; }} .ticket h2 {{ font-size: 1.05rem; margin-top: 0; }}
    .field h3 {{ font-size: .9rem; margin: 16px 0 4px; }} .field p, pre {{ margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }}
    a {{ color: #174eae; }} footer {{ margin-top: 24px; color: #536078; font-size: .9rem; }}
  </style>
</head>
<body><main>
  <h1>Support Ticket Assist</h1>
  <p class="intro">Search historical tickets for support-engineer assistance. This tool is read-only.</p>
  <form method="post" action="/search">
    <label for="query">Current customer issue</label>
    <textarea id="query" name="query" required maxlength="8000" placeholder="Describe the issue and relevant symptoms...">{safe_query}</textarea>
    <button type="submit">Find similar tickets</button>
  </form>
  {content}
  <footer>Verify the cited ticket and its resolution before using it. Do not paste secrets or unnecessary personal data.</footer>
</main></body></html>"""


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    return _page()


@app.post("/search", response_class=HTMLResponse)
async def search(query: str = Form(..., max_length=8000)) -> HTMLResponse:
    query = query.strip()
    if not query:
        return HTMLResponse(_page(error="Enter an issue description to search."), status_code=400)
    try:
        results = await search_tickets(query)
    except (MCPIntegrationError, ValueError) as exc:
        return HTMLResponse(_page(query=query, error=str(exc)), status_code=503)
    return HTMLResponse(_page(query=query, results=results))
