import unittest
from unittest.mock import AsyncMock, patch

import app as app_module
from app import Settings, build_search_arguments, normalize_results, _page
from fastapi.testclient import TestClient


class SearchAdapterTests(unittest.TestCase):
    def test_rejects_non_finite_request_timeout(self):
        with patch.dict("os.environ", {"MCP_REQUEST_TIMEOUT_SECONDS": "nan"}, clear=True):
            with self.assertRaisesRegex(ValueError, "finite number"):
                Settings.from_env()

    def test_builds_configurable_search_arguments(self):
        self.assertEqual(
            build_search_arguments(
                {"text": "{query}", "filters": {"contains": "{query}"}, "page_size": 4},
                "login issue",
            ),
            {
                "text": "login issue",
                "filters": {"contains": "login issue"},
                "page_size": 4,
            },
        )

    def test_normalizes_ticket_fields_and_retains_source_record(self):
        results = normalize_results(
            {
                "results": [
                    {
                        "ticket_id": "CASE-17",
                        "title": "Login issue",
                        "description": "Cannot sign in",
                        "solution": "Reset the account lock",
                    }
                ]
            }
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "CASE-17")
        self.assertEqual(results[0]["subject"], "Login issue")
        self.assertEqual(results[0]["body"], "Cannot sign in")
        self.assertEqual(results[0]["resolution"], "Reset the account lock")
        self.assertIn("CASE-17", results[0]["details"])

    def test_normalizes_text_wrapped_in_mcp_result_field(self):
        results = normalize_results({"result": "No ticket match found."})
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["message"], "No ticket match found.")

    def test_normalizes_configured_ticket_field_names(self):
        results = normalize_results(
            {"results": [{"case_number": "C-8", "final_action": "Replace the device."}]},
            {"id": "case_number", "resolution": "final_action"},
        )
        self.assertEqual(results[0]["id"], "C-8")
        self.assertEqual(results[0]["resolution"], "Replace the device.")

    def test_empty_search_results_are_not_presented_as_proof_of_no_match(self):
        page = _page("login problem", results=[])
        self.assertIn("not evidence that no similar case exists", page)

    def test_synthetic_tickets_are_visibly_labeled(self):
        page = _page(
            results=[
                {
                    "message": "",
                    "id": "SYN-1001",
                    "subject": "Synthetic account issue",
                    "body": "",
                    "resolution": "Fictional resolution",
                    "priority": "",
                    "status": "resolved",
                    "url": "",
                    "synthetic": "True",
                    "details": "{}",
                }
            ]
        )
        self.assertIn("Synthetic demo data", page)
        self.assertIn("not customer history", page)

    def test_ticket_content_is_html_escaped(self):
        page = _page(
            results=[
                {
                    "message": "",
                    "id": "<script>alert(1)</script>",
                    "subject": "",
                    "body": "",
                    "resolution": "<img src=x>",
                    "priority": "",
                    "status": "",
                    "url": "",
                    "details": "",
                }
            ]
        )
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<img src=x>", page)


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)

    def test_home_page_exposes_read_only_search_form(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Find similar tickets", response.text)
        self.assertIn("read-only", response.text)

    def test_search_shows_ticket_reference_and_resolution(self):
        ticket = {
            "message": "",
            "id": "CASE-17",
            "subject": "Login issue",
            "body": "Cannot sign in",
            "resolution": "Unlock the account",
            "priority": "",
            "status": "resolved",
            "url": "",
            "details": "{}",
        }
        with patch.object(app_module, "search_tickets", new=AsyncMock(return_value=[ticket])):
            response = self.client.post("/search", data={"query": "login issue"})

        self.assertEqual(response.status_code, 200)
        self.assertIn("CASE-17", response.text)
        self.assertIn("Unlock the account", response.text)

    def test_search_failure_is_shown_without_fabricating_results(self):
        with patch.object(
            app_module,
            "search_tickets",
            new=AsyncMock(side_effect=app_module.MCPIntegrationError("Search timed out.")),
        ):
            response = self.client.post("/search", data={"query": "login issue"})

        self.assertEqual(response.status_code, 503)
        self.assertIn("Search timed out.", response.text)
        self.assertNotIn("Resolution / response", response.text)


if __name__ == "__main__":
    unittest.main()
