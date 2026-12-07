import asyncio
import socket
import unittest
from dataclasses import replace

from mcp import Client
import uvicorn

from app import (
    MCPIntegrationError,
    Settings,
    call_mcp_tool,
    search_tickets as search_tickets_from_app,
)
from ticket_server import (
    SYNTHETIC_KB_ARTICLES,
    SYNTHETIC_TICKETS,
    find_kb_articles,
    find_tickets,
    get_ticket_by_id,
    server,
)


class SyntheticTicketSearchTests(unittest.TestCase):
    def test_ticket_corpus_is_marked_as_synthetic_in_server_instructions(self):
        self.assertIn("synthetic", server.instructions.lower())
        self.assertTrue(all(ticket.ticket_id.startswith("SYN-") for ticket in SYNTHETIC_TICKETS))

    def test_search_ranks_matching_ticket_and_respects_limit(self):
        results = find_tickets("lost phone MFA", limit=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].ticket_id, "SYN-1005")
        self.assertGreater(results[0].relevance_score, 0)

    def test_exact_ticket_lookup_and_kb_search_return_synthetic_evidence(self):
        ticket = get_ticket_by_id("SYN-1006")
        articles = find_kb_articles("HTTP 429 backoff")

        self.assertEqual(ticket.ticket_id, "SYN-1006")
        self.assertIsNone(ticket.relevance_score)
        self.assertEqual(len(SYNTHETIC_KB_ARTICLES), 5)
        self.assertEqual(articles[0].article_id, "KB-2004")
        self.assertGreater(articles[0].relevance_score, 0)
        with self.assertRaisesRegex(ValueError, "was not found"):
            get_ticket_by_id("SYN-9999")

    def test_search_returns_no_results_for_unmatched_terms(self):
        self.assertEqual(find_tickets("volcano submarine"), [])

    def test_search_rejects_empty_query_and_invalid_limit(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            find_tickets("   ")
        with self.assertRaisesRegex(ValueError, "between 1 and 10"):
            find_tickets("account", limit=11)

    def test_mcp_tool_returns_structured_synthetic_tickets(self):
        async def call_tool():
            async with Client(server) as client:
                return await client.call_tool(
                    "search_tickets",
                    {"query": "payment order pending", "limit": 2},
                )

        result = asyncio.run(call_tool())
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_content["result"][0]["ticket_id"], "SYN-1002")

    def test_mcp_exposes_ticket_lookup_and_kb_search_tools(self):
        async def call_tools():
            async with Client(server) as client:
                tools = await client.list_tools()
                ticket = await client.call_tool(
                    "get_ticket",
                    {"ticket_id": "SYN-1006"},
                )
                articles = await client.call_tool(
                    "search_kb",
                    {"query": "HTTP 429 backoff", "limit": 1},
                )
                return tools, ticket, articles

        tools, ticket, articles = asyncio.run(call_tools())
        self.assertTrue({"search_tickets", "get_ticket", "search_kb"}.issubset(
            {tool.name for tool in tools.tools}
        ))
        self.assertFalse(ticket.is_error)
        self.assertEqual(ticket.structured_content["ticket_id"], "SYN-1006")
        self.assertFalse(articles.is_error)
        self.assertEqual(
            articles.structured_content["result"][0]["article_id"],
            "KB-2004",
        )

    def test_mcp_tool_returns_an_error_for_invalid_arguments(self):
        async def call_tool():
            async with Client(server) as client:
                return await client.call_tool(
                    "search_tickets",
                    {"query": "account", "limit": 11},
                )

        result = asyncio.run(call_tool())
        self.assertTrue(result.is_error)


class StreamableHTTPIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_web_adapter_searches_local_mcp_server_over_http(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(5)
        port = listener.getsockname()[1]
        http_server = uvicorn.Server(
            uvicorn.Config(
                server.streamable_http_app(),
                log_level="critical",
            )
        )
        server_task = asyncio.create_task(http_server.serve(sockets=[listener]))

        try:
            for _ in range(200):
                if server_task.done():
                    server_task.result()
                if http_server.started:
                    break
                await asyncio.sleep(0.01)
            else:
                self.fail("Local Streamable HTTP MCP server did not start.")

            settings = Settings(
                server_url=f"http://127.0.0.1:{port}/mcp",
                search_tool="search_tickets",
                search_arguments={"query": "{query}", "limit": 5},
                ticket_field_map={},
                request_timeout=5,
                bearer_token=None,
            )
            results = await search_tickets_from_app(
                "payment authorization order pending", settings
            )
            ticket_payload = await call_mcp_tool(
                "get_ticket",
                {"ticket_id": "SYN-1006"},
                settings,
            )
            article_payload = await call_mcp_tool(
                "search_kb",
                {"query": "HTTP 429 backoff", "limit": 1},
                settings,
            )
            with self.assertRaisesRegex(MCPIntegrationError, "was not found"):
                await search_tickets_from_app(
                    "payment authorization",
                    replace(settings, search_tool="unknown_tool"),
                )
            with self.assertRaisesRegex(MCPIntegrationError, "reported an error"):
                await search_tickets_from_app(
                    "payment authorization",
                    replace(
                        settings,
                        search_arguments={"query": "{query}", "limit": 11},
                    ),
                )
        finally:
            http_server.should_exit = True
            if not server_task.done():
                await server_task
            listener.close()

        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "SYN-1002")
        self.assertTrue(results[0]["score"])
        self.assertIn("processing window", results[0]["resolution"])
        self.assertEqual(ticket_payload["ticket_id"], "SYN-1006")
        self.assertEqual(article_payload["result"][0]["article_id"], "KB-2004")

    async def test_unconfigured_mcp_server_fails_explicitly(self):
        settings = Settings(
            server_url=None,
            search_tool="search_tickets",
            search_arguments={"query": "{query}"},
            ticket_field_map={},
            request_timeout=1,
            bearer_token=None,
        )
        with self.assertRaisesRegex(MCPIntegrationError, "MCP_SERVER_URL is not configured"):
            await search_tickets_from_app("account login", settings)

    async def test_unreachable_mcp_server_fails_explicitly(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        settings = Settings(
            server_url=f"http://127.0.0.1:{port}/mcp",
            search_tool="search_tickets",
            search_arguments={"query": "{query}"},
            ticket_field_map={},
            request_timeout=0.5,
            bearer_token=None,
        )
        with self.assertRaisesRegex(MCPIntegrationError, "Could not reach|timed out"):
            await search_tickets_from_app("account login", settings)

    async def test_unresponsive_mcp_server_times_out(self):
        release_handler = asyncio.Event()

        async def stall_request(reader, writer):
            try:
                await reader.read(4096)
                await release_handler.wait()
            finally:
                writer.close()
                await writer.wait_closed()

        sink = await asyncio.start_server(stall_request, "127.0.0.1", 0)
        port = sink.sockets[0].getsockname()[1]
        settings = Settings(
            server_url=f"http://127.0.0.1:{port}/mcp",
            search_tool="search_tickets",
            search_arguments={"query": "{query}"},
            ticket_field_map={},
            request_timeout=0.2,
            bearer_token=None,
        )
        try:
            with self.assertRaisesRegex(MCPIntegrationError, "timed out"):
                await search_tickets_from_app("account login", settings)
        finally:
            release_handler.set()
            sink.close()
            await sink.wait_closed()
            await asyncio.sleep(0)


if __name__ == "__main__":
    unittest.main()
