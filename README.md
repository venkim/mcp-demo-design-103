# Support Ticket Assist

A read-only web app for support engineers. It searches historical tickets through a Streamable HTTP MCP server and displays returned ticket references and resolutions. It does not modify tickets or send customer messages.

## Run locally

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

In the first terminal, start the local MCP server. It listens only on `127.0.0.1:8001` by default:

```powershell
python -m ticket_server
```

In a second terminal, start the support assistant:

```powershell
$env:MCP_SERVER_URL = "http://127.0.0.1:8001/mcp"
$env:MCP_SEARCH_TOOL = "search_tickets"
python -m uvicorn app:app --reload
```

```
If 8001 is busy choose the port that is free
in a separate terminal -- just for test - start the synthetic ticket server
(typically i name it server - synthetic ticket server)
$env:TICKET_MCP_PORT = "8002"
.\.venv\Scripts\python.exe -m ticket_server

And to test - start the client in a new terminal 
I typically name my terminals ctrl-shift-P (rename terminal) - client - ticket server (or something that tells quickly it is the client)
$env:MCP_SERVER_URL = "http://127.0.0.1:8002/mcp"
$env:MCP_SEARCH_TOOL = "search_tickets"
.\.venv\Scripts\python.exe -m uvicorn app:app --reload

With these two running, go to http://127.0.0.1:8000
and that brings up a page that helps the agent - find similar tickets to what they type. 
In a prod system - we would have authentication, more robust validation, search etc.,
```

Open <http://127.0.0.1:8000>.

The included MCP server has six fictional tickets covering account/MFA access, order processing, billing notices, file synchronization, and API rate limits. Search is a simple lexical match intended for local demos, not a production retrieval system. The server exposes only a read-only `search_tickets` tool; it does not store or modify tickets and requires no authentication on loopback.

To change the local MCP server bind address or port, set `TICKET_MCP_HOST` or `TICKET_MCP_PORT` before running it. Keep the host on loopback for local development.

## Retrieval evaluation

Run the local retrieval benchmark from the project root:

```powershell
python eval_harness.py
```

It evaluates 28 fixed queries (23 relevant queries and 5 expected no-match queries) at `k=3`, reporting query-level recall@3, MRR over relevant queries, and no-match accuracy. It compares the original token-overlap ranker with the current normalized ranker. These are small, hand-authored synthetic-data checks—not production-quality or statistically independent evaluation results. The automated test suite also checks missing configuration, unreachable and unresponsive MCP endpoints, unknown tools, and tool-reported errors.

## MCP configuration

Set these environment variables before starting the app:

| Variable | Default | Description |
| --- | --- | --- |
| `MCP_SERVER_URL` | unset | Streamable HTTP MCP endpoint. Required to search. |
| `MCP_SEARCH_TOOL` | `search_tickets` | Read-only MCP tool name to invoke. |
| `MCP_SEARCH_ARGUMENTS_JSON` | `{"query":"{query}","limit":5}` | JSON object for tool arguments. Replace `{query}` where needed; other values are passed through as configured. |
| `MCP_TICKET_FIELD_MAP_JSON` | `{}` | Optional mapping from display fields (`id`, `subject`, `body`, `resolution`, `priority`, `status`, `url`) to your MCP result’s field names. Example: `{"id":"case_number","resolution":"final_action"}`. |
| `MCP_REQUEST_TIMEOUT_SECONDS` | `15` | Overall timeout for connecting and searching. |
| `MCP_BEARER_TOKEN` | unset | Optional bearer token if the server is later configured to require one. |

The MCP tool should return ticket records (a list, or an object containing a list under `tickets`, `results`, `items`, `records`, `matches`, `data`, or `result`). Common ticket field names such as `ticket_id`, `subject`, `body`, `resolution`, `priority`, and `status` are displayed automatically. Use `MCP_TICKET_FIELD_MAP_JSON` to map other field names. A truthy `synthetic` or `is_synthetic` field triggers a visible warning in the web app. If a record has no recognized fields, its raw data is shown for inspection.

The app intentionally does not generate or infer resolutions: it presents the MCP server's results for an engineer to verify. Empty results are not treated as proof that no related case exists. Ticket content is treated as untrusted data and HTML-escaped. Search calls are read-only and no ticket content is written to app logs.

For production, place the app behind your organization’s identity-aware access layer and ensure the MCP server enforces the signed-in engineer’s ticket permissions. A shared bearer token is not a substitute for per-user authorization.

## Tests

```powershell
python -m unittest discover -s tests
```
