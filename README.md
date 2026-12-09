# Support Ticket Assist

A read-only web app for support engineers. It searches historical tickets through a Streamable HTTP MCP server and can use a local agent to draft evidence-cited guidance. It does not modify tickets or send customer messages.

In a real system, the ticket server MCP would probably use more advanced vector databases and classify tickets(entities) in a number of dimensions and rate similiarity based on vector similarity.

The server auth - intentionally weak. The main aim is to get familiar with the process and know the general flow. The auth is not there - as this is pure synthetic data. The MCP server usually has auth credentials built in - that is intentionally skipped here.

Logging has to be careful not to log sensitive data, but leave enough traces to troubleshoot. At a high level, there is agent loop that takes the UI input, then goes to an MCP client, that calls the MCP server with synthetic data. The UI button to find similar tickets is deterministic. 

The agent is intentionally simple and the prompt gives a clear direction on what to do and what not. Guardrails are specific and intentioanally tells it not to trust the user written description - to avoid getting hijacked, or injection attacks.

I have not delved into auth, logging, monitoring etc., for simplicity
A production system - it is a must to handle those.
Auth - by individual user - every action logged without PII info
Logging - clear logging tracing actions --->
monitoring ---> should be a way to pull using a correlationID or similar.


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

To use **Ask local agent**, install Ollama and pull the default local model in a terminal:

```powershell
ollama pull qwen2.5:3b
```

Ollama must be running on `http://127.0.0.1:11434` (its default). The agent sends the
issue, retrieved ticket text, and article text only to this loopback service; non-loopback
Ollama URLs are rejected. Set `OLLAMA_MODEL` or `OLLAMA_BASE_URL` only if you use a
different local model or local Ollama port. Agent requests have a 45-second default timeout.

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint. Must resolve to `localhost` or a loopback IP. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Locally installed Ollama model with tool-calling support. |
| `AGENT_MODEL_TIMEOUT_SECONDS` | `45` | Timeout for each local model request. |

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

If port 8001 is already in use, start the ticket server on another free port, such as 8002:

```powershell
$env:TICKET_MCP_PORT = "8002"
python -m ticket_server
```

Set `MCP_SERVER_URL` to `http://127.0.0.1:8002/mcp` in the assistant terminal before starting or restarting Uvicorn.

The included MCP server has ten fictional tickets and five synthetic troubleshooting articles. Its read-only tools are `search_tickets` (with a BM25 relevance score on each result), `get_ticket` (exact-ID lookup), and `search_kb` (BM25 article search). It does not store or modify tickets and requires no authentication on loopback.

The **Find similar tickets** button preserves the direct search flow. **Ask local agent**
runs a maximum of four model/tool steps and only exposes those three allowlisted tools;
`get_ticket` is limited to IDs already returned by search. Each MCP call uses the configured
request timeout. The agent can draft an evidence-cited
answer, ask a clarifying question, or abstain when evidence is insufficient. Every cited
ID is checked against retrieved records; invalid citations are rejected. The page places
the agent response and JSON run trace beside the raw ticket results so the engineer can
verify the source. Traces record tool names, retrieved IDs, step latency, total latency,
and outcome—not the query or ticket/article text.

To change the local MCP server bind address or port, set `TICKET_MCP_HOST` or `TICKET_MCP_PORT` before running it. Keep the host on loopback for local development.

## Retrieval evaluation

Run the development benchmark from the project root while changing retrieval:

```powershell
python eval_harness.py --split dev
```

The existing 28 queries are frozen as the development set in `eval_cases.py`; do not change them when comparing rankers. The separate 15-query holdout is kept in the same file and is excluded by default. After choosing a ranker using only dev results, run the holdout:

```powershell
python eval_harness.py --split heldout
```

The holdout is not a tuning set. `python eval_harness.py --split both` reports both splits, and `python eval_harness.py --split reported` checks the five challenge queries already reported during development; those are not holdout data. Metrics at `k=3` include query-level recall@3, MRR, precision@1 on relevant queries, and accuracy on expected no-match queries. The harness compares the original token-overlap ranker with BM25.

Initial measured results on the included synthetic data:

| Split | Ranker | Recall@3 | MRR | P@1 | No-match accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Dev (23 relevant, 5 no-match) | Original overlap | 1.00 | 0.95 | 0.91 | 0.80 |
| Dev | BM25 | 1.00 | 0.98 | 0.96 | 0.60 |
| Holdout (13 relevant, 2 no-match) | Original overlap | 1.00 | 0.96 | 0.92 | 0.50 |
| Holdout | BM25 | 1.00 | 1.00 | 1.00 | 0.50 |
| Reported challenges (3 relevant, 2 no-match) | Original overlap | 0.33 | 0.33 | 0.33 | 0.50 |
| Reported challenges | BM25 | 0.33 | 0.33 | 0.33 | 0.50 |

Interpret these scores cautiously: although the 15-query holdout was not used for tuning, it was authored after inspecting this synthetic corpus, so it is not an independently authored blind test. BM25's perfect positive-query scores there are not strong evidence of generalization. The reported challenges still expose failures: BM25 misses “hitting throttling on our REST calls” and “login fails,” returns unrelated tickets for “customer cannot access subscription portal,” and only matches “billed two times.” It also performs worse than the overlap baseline on dev no-match accuracy. Use an independently authored hidden set before making quality claims. This is a small synthetic benchmark, not a production-quality evaluation. The automated test suite also checks missing configuration, unreachable and unresponsive MCP endpoints, unknown tools, and tool-reported errors.

## MCP configuration

Set these environment variables before starting the app:

| Variable | Default | Description |
| --- | --- | --- |
| `MCP_SERVER_URL` | unset | Streamable HTTP MCP endpoint. Required to search. |
| `MCP_SEARCH_TOOL` | `search_tickets` | Read-only MCP tool name to invoke. |
| `MCP_SEARCH_ARGUMENTS_JSON` | `{"query":"{query}","limit":5}` | JSON object for tool arguments. Replace `{query}` where needed; other values are passed through as configured. |
| `MCP_TICKET_FIELD_MAP_JSON` | `{}` | Optional mapping from display fields (`id`, `subject`, `body`, `resolution`, `score`, `priority`, `status`, `url`) to your MCP result’s field names. Example: `{"id":"case_number","resolution":"final_action"}`. |
| `MCP_REQUEST_TIMEOUT_SECONDS` | `15` | Overall timeout for connecting and searching. |
| `MCP_BEARER_TOKEN` | unset | Optional bearer token if the server is later configured to require one. |

The MCP tool should return ticket records (a list, or an object containing a list under `tickets`, `results`, `items`, `records`, `matches`, `data`, or `result`). Common ticket field names such as `ticket_id`, `subject`, `body`, `resolution`, `priority`, and `status` are displayed automatically. Use `MCP_TICKET_FIELD_MAP_JSON` to map other field names. A truthy `synthetic` or `is_synthetic` field triggers a visible warning in the web app. If a record has no recognized fields, its raw data is shown for inspection.

The local agent may draft a response from retrieved evidence, but it does not take actions
or modify tickets; engineers must verify its citations and wording against the raw results.
Empty results are not treated as proof that no related case exists. Ticket and article
content is treated as untrusted input to the model and the UI: the prompt tells the model
to ignore instructions inside retrieved text, and HTML output is escaped. Search calls
are read-only, and ticket/article text is not written to the JSON run trace.

For production, place the app behind your organization’s identity-aware access layer and ensure the MCP server enforces the signed-in engineer’s ticket permissions. A shared bearer token is not a substitute for per-user authorization.

## Tests

```powershell
python -m unittest discover -s tests
```
