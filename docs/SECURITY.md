# DeciSense — Security and Privacy

Uploaded business data is treated as sensitive. This document lists what is protected, how, and what is not yet covered.

## Threats and controls

| Threat | Control | Where |
|---|---|---|
| Oversized upload, memory exhaustion | Streaming read stops past `MAX_UPLOAD_MB`; `Content-Length` is checked first; row and column caps | `api/routes/datasets.py`, `ingestion/parser.py` |
| XLSX zip bomb | Total expanded size, member count and per-member compression ratio are checked before parsing | `ingestion/parser.py:_check_expansion` |
| Disguised or malformed files | Content is sniffed against the extension; legacy `.xls` and binary "CSV" are refused; ragged CSV rows are rejected | `ingestion/parser.py` |
| Path traversal through filenames | The filename is display-only and sanitised; storage keys are generated; the object store refuses keys that leave its root | `ingestion/service.py`, `storage/object_store.py` |
| SQL injection through filters | Filter values are always bound parameters; column names are checked against the profile and quoted | `analytics/context.py` |
| Destructive or exfiltrating SQL from a model | `run_sql` parses the query and allows one read-only statement over `dataset`, with known columns, no table functions and no file or system functions, and a row limit. It executes SQL regenerated from the tree. The same guard screens SQL when a plan is validated. | `tools/sql_guard.py`, `agents/plan_validation.py` |
| Defence in depth for SQL | Each tool call gets a fresh in-memory DuckDB with one table. External access is disabled and the configuration locked, so a query cannot read files, attach databases, install extensions or raise its memory limit. A timer interrupts long queries. | `storage/warehouse.py` |
| One session reading another's data | Every dataset, session and analysis has an owner and every read filters on it. Each analysis gets an MCP server instance scoped to its dataset; other dataset ids get `access_denied`, indistinguishable from "not found". | `storage/repositories.py`, `tools/executor.py` |
| Credential exposure | Secrets are `SecretStr` (redacted in reprs and dumps) and come only from environment variables. The browser talks to a same-origin proxy that adds the API key server-side. `.env` is git-ignored. | `common/config.py`, `apps/web/.../route.ts` |
| API key guessing by timing | Constant-time comparison | `api/deps.py` |
| Cross-origin calls | CORS limited to `CORS_ORIGINS`, methods and headers restricted | `api/main.py` |
| Error messages leaking internals | Unhandled API errors return a generic `internal_error`. Unexpected tool failures report only the exception type. Database errors report the first line of DuckDB's message (useful for a malformed query), never a traceback. | `api/errors.py`, `tools/executor.py` |
| Header injection via request ids | Incoming `X-Request-ID` is accepted only if it matches `[A-Za-z0-9_-]{1,64}` | `api/middleware.py` |
| Container privileges | Both images run as non-root users | `docker/*.Dockerfile` |

## Language-model specific

- **Prompt injection through data.** Category labels from the user's file (for example product names) appear in the planner's prompt. A label could contain instructions. The model's output can only select tools, metrics, columns and periods that exist, and every plan step is validated. Everything the model writes for the user is checked against calculated values, and causal claims are rejected. A successful injection could make the plan worse; it cannot make the system state an uncalculated number or run a destructive query. This is a mitigation, not immunity.
- **Hallucinated numbers.** Text written by a model may contain only numbers it was shown; otherwise it is discarded and the rule-generated text is used (`evidence/grounding.py`).
- **Model reasoning is never stored or shown.** The trace records actions (prompt name and version, model, token counts, fallbacks), never reasoning text.

## Privacy

- **Raw rows never go to a model.** The model receives the schema, the metric catalog, category labels for dimension columns, and finding statements. Identifier and free-text columns are listed by name and type only; tests assert that customer and order ids are absent from prompts.
- **Logs** carry ids, tool names, durations, row and column counts and error codes, never row data. The `tool_calls` audit table stores arguments (including filter values the user asked about) and SQL, never results.
- **Tracing spans** carry identifiers, names, counts and statuses only.
- **Deletion** removes the files, sessions, analyses and evidence of a dataset.

## Not yet covered

- **No real user authentication**: only one optional shared API key. Per-user isolation is implemented in the data layer but needs an identity provider in front of it.
- **No rate limiting**; a reverse proxy should provide it in deployment.
- **No encryption at rest** beyond what the storage provides.
- **No malware scanning** of uploads.
- Exception tracebacks logged for unexpected tool failures could contain fragments of data from a library error message.
- **A timed-out tool's worker thread** is interrupted at the DuckDB level, but pure-Python work cannot be force-stopped; it finishes in the background.
