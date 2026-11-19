# DeciSense — HTTP API

Base path `/api/v1`. All bodies are JSON except the upload, which is `multipart/form-data`. Request and response models are the Pydantic classes in `src/decisense/contracts/api.py`. The live OpenAPI schema is served at `/docs` and `/openapi.json`.

## Authentication

If `API_KEY` is set, every request must carry `X-API-Key: <key>`, compared in constant time; otherwise the caller is `anonymous`. The resolved principal is the owner of everything it creates, and every read filters on it. Real authentication replaces one function, `api/deps.py:get_principal`.

The web app never sends the key from the browser. Its server-side proxy (`apps/web/src/app/api/v1/[...path]/route.ts`) adds it.

## Errors

Every failure uses one envelope:

```json
{ "error": { "code": "not_found", "message": "Analysis not found.", "details": {}, "request_id": "req_…" } }
```

| Status | Codes |
|---|---|
| 400 | `invalid_request` |
| 401 | `unauthenticated` |
| 404 | `not_found` |
| 409 | `conflict` (e.g. cancelling a finished analysis) |
| 413 | `upload_too_large` |
| 422 | `upload_rejected` (bad file), `invalid_request` (body validation, with `details.issues`) |
| 500 | `internal_error` (no internals in the message) |

Every response carries `X-Request-ID`. A safe incoming value is echoed; otherwise a new id is generated.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `HealthResponse`: status, version, database, LLM provider, tool transport, tool count |
| GET | `/tools` | | The tool catalog with input and output JSON schemas (the same ones MCP serves) |
| POST | `/datasets` | multipart `file` (.csv/.xlsx), optional `name` | `201 {dataset}` with the full profile. Uploading identical bytes returns the existing dataset. |
| POST | `/datasets/sample` | `{"name": "retail"}` | `201 {dataset}`: the bundled synthetic dataset |
| GET | `/datasets` | | `{datasets: [DatasetSummary]}` |
| GET | `/datasets/{id}` | | `{dataset}`: profile, metric catalog, transformations |
| DELETE | `/datasets/{id}` | | `204`; removes files, sessions, analyses and evidence |
| POST | `/sessions` | `{dataset_id, title?}` | `201 Session` |
| GET | `/sessions` | | `{sessions}` |
| GET | `/sessions/{id}` | | `Session` (with analysis count and latest question) |
| GET | `/sessions/{id}/analyses` | | `{analyses: [AnalysisSummary]}` |
| POST | `/sessions/{id}/questions` | `{question}` (3–1000 chars) | `202 {analysis_id, session_id, status: "queued"}` |
| GET | `/analyses/{id}` | | `{analysis: AnalysisRecord}`: status, progress, plan, task outcomes, critiques, result, trace, run metadata |
| GET | `/analyses/{id}/evidence` | | `{evidence, findings, graph}` |
| GET | `/analyses/{id}/trace` | | `{status, trace}` |
| GET | `/analyses/{id}/explain/{recommendation_id}` | | `Explanation`: chains recommendation → finding → evidence → tool call → dataset |
| POST | `/analyses/{id}/cancel` | | The record, now `cancelled` (cooperative: the run stops at the next graph step) |

## Asking a question

```bash
curl -s -X POST localhost:8000/api/v1/datasets/sample -H 'content-type: application/json' -d '{"name":"retail"}'
curl -s -X POST localhost:8000/api/v1/sessions -H 'content-type: application/json' -d '{"dataset_id":"ds_…"}'
curl -s -X POST localhost:8000/api/v1/sessions/se_…/questions -H 'content-type: application/json' \
     -d '{"question":"Why did revenue decline in Q3?"}'
# → 202 {"analysis_id":"an_…","status":"queued"}; poll:
curl -s localhost:8000/api/v1/analyses/an_…
```

`status` moves through `queued → running → completed | failed | cancelled`. While running, `progress` lists the plan's steps with `pending/running/done/failed/skipped`; the record is saved after every graph step.

### The result

`analysis.result`:

| Field | Meaning |
|---|---|
| `outcome` | `answered`, `partial` (material limits), `insufficient_data`, `unsupported` |
| `executive_answer` | Two to several sentences; `answer_authored_by` is `rules` or `llm` (verified) |
| `findings[]` | `{id, type: fact/inference/forecast/assumption, statement, evidence_ids, derived_from, caveats}` |
| `recommendations[]` | `{id, priority, action, reason, finding_ids, evidence_ids, expected_impact, impact: {scenario, value, formula, inputs}, assumptions, risk, monitor, confidence, rule, authored_by}` |
| `charts[]` | `{type, title, x_key, series, data, unit, evidence_id}`: every value copied from evidence |
| `confidence` | `{score, level, factors: [{name, score, weight, explanation}], summary}` |
| `limitations[]`, `assumptions[]` | Stated limits of the answer |

`analysis.metadata` records the app version, LLM provider and the models that actually answered, prompt versions, tool versions, dataset content hashes, tool transport and token counts. Together with the plan's recorded tool inputs, that is enough to reproduce an analysis.
