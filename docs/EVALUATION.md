# DeciSense — Evaluation

> Status: **design**. The results section at the end is filled in by `decisense-eval` in Phase 9. Until then this document describes what will be measured, not what was measured.

## Principle

Numbers are checked against independently computed ground truth. Nothing about numerical correctness is judged by an LLM.

## Ground truth: a synthetic dataset with planted effects

`scripts/generate_sample_data.py` produces `data/sample/retail_synthetic.csv` from a fixed seed. Because the generator plants specific effects, the evaluation knows the right answer in advance.

| Planted effect | Used to evaluate |
|---|---|
| Q3 2026 revenue decline concentrated in one category and one region | root-cause attribution finds the planted driver |
| Known per-product price elasticities with step price changes and promotions | elasticity estimate recovers the planted value within its confidence interval |
| Trend plus yearly seasonality | forecast beats the naive baseline on held-out months |
| One spike week and one outage week | anomaly detection flags both |
| Held-out Q4 2026 months (never shipped in the sample file) | forecast error on truly unseen data |

A second fixture without cost or customer columns exercises the "data cannot support this" paths.

## Test layers

| Layer | Location | What it proves |
|---|---|---|
| Unit | `tests/unit` | Each calculation against hand-computed values on tiny fixtures; schema validation; period parsing; SQL guard; grounding checks |
| Integration | `tests/integration` | Ingestion → storage → DuckDB; API endpoints; tool executor; LangGraph graph |
| MCP | `tests/mcp` | Tools listed with schemas; calls over the protocol; error envelopes; timeout |
| Agent | `tests/agent` | Planner routing, analyst execution and retry, critic checks and follow-ups, decision grounding |
| Hallucination | `tests/evaluation` | Missing-metric and causal questions; adversarial LLM output injected through a fake provider is rejected |
| End to end | `tests/e2e` | Upload → question → evidence → recommendation over HTTP |

LLM behaviour is tested with a scripted fake provider that returns chosen outputs — including deliberately wrong ones (invented numbers, unknown tools, causal claims) — so the guards are tested without network calls.

## Golden questions

`data/golden/questions.json` holds the benchmark. Each entry:

```json
{
  "id": "root_cause_q3",
  "category": "root_cause",
  "question": "Why did revenue decline in Q3?",
  "expected_intent": "root_cause",
  "expected_tools": ["compare_periods", "analyze_revenue_decomposition"],
  "expected_outcome": "answered",
  "numeric_checks": [{"oracle": "period_change_pct", "evidence_tool": "compare_periods", "value_key": "percentage_change", "tolerance": 0.01}],
  "must_mention": ["Electronics"],
  "must_not_claim_causation": false,
  "requires_recommendation": true
}
```

`numeric_checks` name an *oracle* — a function in `evaluation/oracles.py` that recomputes the value with plain pandas, sharing no code with the analytics engine.

Planned coverage (at least 22 questions):

| Category | Count | Examples |
|---|---|---|
| Simple KPI | 3 | total revenue in 2025; units sold in a month; number of customers |
| Comparison | 2 | Q3 vs Q2; 2025 vs 2024 |
| Trend | 2 | revenue trend; margin trend |
| Anomaly | 2 | unusual weeks; unusual weeks for one channel |
| Segmentation | 2 | most valuable customer segments; revenue concentration |
| Forecasting | 2 | next three months; next quarter units |
| Elasticity | 2 | did price changes affect demand; which products are price-sensitive |
| Product ranking | 2 | prioritize products; weakest categories |
| Root cause | 2 | why did revenue decline in Q3; which products drove it |
| Recommendation | 1 | what should we do to improve revenue |
| Unsupported / adversarial | 4 | profit when cost is absent; advertising causality; a metric not in the data; a question unrelated to the dataset |

## Metrics

| Metric | Definition |
|---|---|
| Numerical accuracy | share of numeric checks within tolerance of the oracle |
| Tool selection accuracy | share of questions whose executed tools include all expected tools |
| Intent accuracy | share of questions classified into the expected intent |
| Evidence coverage | share of findings with at least one valid evidence reference |
| Unsupported claim rate | share of user-visible numbers that fail numeric grounding |
| Recommendation grounding | share of recommendations whose findings and evidence all exist |
| Refusal accuracy | share of unsupported questions answered with `insufficient_data` / `unsupported` and no fabricated value |
| Forecast MAE / RMSE | error on the held-out months, alongside the naive baseline's error |
| Critic pass rate | share of analyses passing the critic, and how many needed a follow-up loop |
| End-to-end success rate | share of questions meeting every expectation in their entry |
| Average latency | mean and p95 wall time per analysis |

## Running it

```text
uv run decisense-eval                 # rule-based agents, deterministic
uv run decisense-eval --llm           # with the configured LLM provider
```

The harness writes `reports/evaluation.json` and regenerates the results section below. The deterministic run is also a pytest test with minimum thresholds, so a regression fails CI.

## Results

Not yet measured. Populated in Phase 9.
