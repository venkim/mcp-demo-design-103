import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from agent import AgentError, AgentResult, AgentSettings, TOOL_SCHEMAS, _ollama_chat, run_agent


class OllamaHttpClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_posts_chat_and_tool_schemas_to_local_api(self):
        captured = {}

        async def handler(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            header_lines = headers.decode("ascii").split("\r\n")
            content_length = next(
                int(line.split(":", 1)[1].strip())
                for line in header_lines
                if line.casefold().startswith("content-length:")
            )
            request_body = await reader.readexactly(content_length)
            captured["path"] = header_lines[0].split()[1]
            captured["body"] = json.loads(request_body)
            response_body = json.dumps(
                {"message": {"role": "assistant", "content": '{"status":"clarify"}'}}
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(response_body)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + response_body
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            message = await _ollama_chat(
                [{"role": "user", "content": "issue"}],
                TOOL_SCHEMAS,
                AgentSettings(f"http://127.0.0.1:{port}", "test-model", 2),
            )
        finally:
            server.close()
            await server.wait_closed()

        self.assertEqual(message["content"], '{"status":"clarify"}')
        self.assertEqual(captured["path"], "/api/chat")
        self.assertEqual(captured["body"]["model"], "test-model")
        self.assertEqual(captured["body"]["format"], "json")
        self.assertFalse(captured["body"]["stream"])
        self.assertEqual(
            {tool["function"]["name"] for tool in captured["body"]["tools"]},
            {"search_tickets", "get_ticket", "search_kb"},
        )


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings = AgentSettings(
            ollama_base_url="http://127.0.0.1:11434",
            model="test-model",
            timeout=1,
        )

    async def test_agent_uses_allowlisted_tool_and_accepts_retrieved_citation(self):
        ticket = {
            "id": "SYN-1006",
            "subject": "API rate limits",
            "body": "HTTP 429 responses",
            "score": "3.2",
        }
        chat_client = AsyncMock(
            side_effect=[
                {
                    "content": json.dumps(
                        {
                            "name": "search_tickets",
                            "arguments": {"query": "HTTP 429", "limit": 3},
                        }
                    )
                },
                {
                    "content": json.dumps(
                        {
                            "status": "answer",
                            "answer": "Honor Retry-After and use bounded backoff.",
                            "question": "",
                            "citations": ["SYN-1006"],
                        }
                    )
                },
            ]
        )
        tool_caller = AsyncMock(return_value=[ticket])

        result = await run_agent(
            "API receives HTTP 429",
            tool_caller,
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "answer")
        self.assertEqual(result.citations, ["SYN-1006"])
        self.assertEqual(result.tickets, [ticket])
        self.assertEqual(result.trace["steps"][0]["ids_retrieved"], ["SYN-1006"])
        self.assertNotIn("API receives HTTP 429", json.dumps(result.trace))
        tool_caller.assert_awaited_once_with(
            "search_tickets",
            {"query": "HTTP 429", "limit": 3},
        )

    async def test_agent_accepts_a_retrieved_kb_citation(self):
        article = {
            "id": "KB-2003",
            "subject": "Troubleshooting missing SMS verification codes",
            "body": "Check delivery settings and use an approved alternate method.",
            "score": "4.1",
        }
        chat_client = AsyncMock(
            side_effect=[
                {
                    "content": json.dumps(
                        {
                            "name": "search_kb",
                            "arguments": {
                                "query": "missing SMS verification codes",
                                "limit": 3,
                            },
                        }
                    )
                },
                {
                    "content": json.dumps(
                        {
                            "status": "answer",
                            "answer": "Check the phone number and delivery settings.",
                            "question": "",
                            "citations": ["KB-2003"],
                        }
                    )
                },
            ]
        )

        result = await run_agent(
            "Troubleshooting missing SMS verification codes",
            AsyncMock(return_value=[article]),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "answer")
        self.assertEqual(result.citations, ["KB-2003"])
        self.assertEqual([item["id"] for item in result.articles], ["KB-2003"])

    async def test_agent_rejects_citation_for_unretrieved_ticket(self):
        chat_client = AsyncMock(
            return_value={
                "content": json.dumps(
                    {
                        "status": "answer",
                        "answer": "This was fixed before. (SYN-9999)",
                        "question": "",
                        "citations": ["SYN-9999"],
                    }
                )
            }
        )

        result = await run_agent(
            "login issue",
            AsyncMock(),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.trace["validation"], "rejected_unretrieved_citation")

    async def test_agent_abstains_on_unsupported_model_status(self):
        chat_client = AsyncMock(
            return_value={
                "content": json.dumps(
                    {
                        "status": "answer|clarify|insufficient_evidence",
                        "answer": "Unsupported response.",
                        "question": "",
                        "citations": [],
                    }
                )
            }
        )

        result = await run_agent(
            "verification code issue",
            AsyncMock(),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.citations, [])
        self.assertEqual(result.trace["validation"], "rejected_unsupported_status")

    async def test_agent_rejects_non_allowlisted_tool_without_invoking_it(self):
        chat_client = AsyncMock(
            return_value={
                "tool_calls": [
                    {
                        "function": {
                            "name": "close_ticket",
                            "arguments": {"ticket_id": "SYN-1001"},
                        }
                    }
                ]
            }
        )
        tool_caller = AsyncMock()

        with self.assertRaisesRegex(AgentError, "not allowlisted"):
            await run_agent("close the ticket", tool_caller, self.settings, chat_client)
        tool_caller.assert_not_awaited()

    async def test_agent_requires_search_evidence_before_ticket_lookup(self):
        chat_client = AsyncMock(
            return_value={
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_ticket",
                            "arguments": {"ticket_id": "SYN-1001"},
                        }
                    }
                ]
            }
        )
        tool_caller = AsyncMock()

        with self.assertRaisesRegex(AgentError, "already retrieved"):
            await run_agent("look up SYN-1001", tool_caller, self.settings, chat_client)
        tool_caller.assert_not_awaited()

    async def test_agent_can_fetch_a_ticket_found_by_search(self):
        ticket = {"id": "SYN-1005", "subject": "Lost phone MFA"}
        chat_client = AsyncMock(
            side_effect=[
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_tickets",
                                "arguments": {"query": "lost phone"},
                            }
                        }
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_ticket",
                                "arguments": {"ticket_id": "SYN-1005"},
                            }
                        }
                    ]
                },
                {
                    "content": json.dumps(
                        {
                            "status": "answer",
                            "answer": "Follow approved identity verification.",
                            "question": "",
                            "citations": ["SYN-1005"],
                        }
                    )
                },
            ]
        )
        tool_caller = AsyncMock(side_effect=[[ticket], [ticket]])

        result = await run_agent("lost phone MFA", tool_caller, self.settings, chat_client)

        self.assertEqual(result.status, "answer")
        self.assertEqual(tool_caller.await_count, 2)
        self.assertEqual(
            [step["tool"] for step in result.trace["steps"]],
            ["search_tickets", "get_ticket"],
        )

    async def test_agent_uses_safe_abstention_text(self):
        chat_client = AsyncMock(
            return_value={
                "content": json.dumps(
                    {
                        "status": "insufficient_evidence",
                        "answer": "The customer was hacked.",
                        "question": "",
                        "citations": [],
                    }
                )
            }
        )

        result = await run_agent(
            "unknown issue",
            AsyncMock(),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertNotIn("hacked", result.answer)

    async def test_agent_abstains_when_no_match_is_retrieved(self):
        chat_client = AsyncMock(
            side_effect=[
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_tickets",
                                "arguments": {"query": "workstation Wi-Fi"},
                            }
                        }
                    ]
                },
                {
                    "content": json.dumps(
                        {
                            "status": "insufficient_evidence",
                            "answer": "Maybe the user should reset MFA.",
                            "question": "",
                            "citations": [],
                        }
                    )
                },
            ]
        )

        result = await run_agent(
            "workstation Wi-Fi is down",
            AsyncMock(return_value=[]),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.tickets, [])
        self.assertNotIn("reset MFA", result.answer)
        self.assertEqual(result.trace["steps"][0]["ids_retrieved"], [])

    async def test_agent_can_return_a_clarifying_question(self):
        chat_client = AsyncMock(
            return_value={
                "content": json.dumps(
                    {
                        "status": "clarify",
                        "answer": "",
                        "question": "Are you using an authenticator app or SMS code?",
                        "citations": [],
                    }
                )
            }
        )

        result = await run_agent(
            "login fails",
            AsyncMock(),
            self.settings,
            chat_client,
        )

        self.assertEqual(result.status, "clarify")
        self.assertEqual(result.question, "Are you using an authenticator app or SMS code?")

    def test_agent_rejects_non_local_ollama_endpoints(self):
        with patch.dict(
            "os.environ",
            {"OLLAMA_BASE_URL": "https://model.example.com"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "local HTTP URL"):
                AgentSettings.from_env()

    async def test_agent_stops_after_four_tool_steps(self):
        chat_client = AsyncMock(
            return_value={
                "tool_calls": [
                    {
                        "function": {
                            "name": "search_kb",
                            "arguments": {"query": "login", "limit": 2},
                        }
                    }
                ]
            }
        )
        tool_caller = AsyncMock(return_value=[])

        result = await run_agent("login fails", tool_caller, self.settings, chat_client)

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(len(result.trace["steps"]), 4)
        self.assertEqual(result.trace["max_steps"], 4)
        self.assertEqual(tool_caller.await_count, 4)

    async def test_agent_error_retains_evidence_retrieved_before_failure(self):
        ticket = {"id": "SYN-1006", "subject": "Rate limit"}
        chat_client = AsyncMock(
            side_effect=[
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_tickets",
                                "arguments": {"query": "429"},
                            }
                        }
                    ]
                },
                AgentError("Local model timed out."),
            ]
        )

        with self.assertRaisesRegex(AgentError, "timed out") as raised:
            await run_agent(
                "HTTP 429",
                AsyncMock(return_value=[ticket]),
                self.settings,
                chat_client,
            )

        partial_result = raised.exception.partial_result
        if partial_result is None:
            self.fail("Agent error did not preserve partial evidence.")
        self.assertIsInstance(partial_result, AgentResult)
        self.assertEqual(partial_result.tickets, [ticket])


if __name__ == "__main__":
    unittest.main()
