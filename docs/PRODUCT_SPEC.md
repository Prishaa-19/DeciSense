# DeciSense — Product Specification

## What it is

DeciSense turns an uploaded business table (CSV or XLSX) into evidence-backed decisions. A user asks a question in plain language; the system plans an investigation, runs deterministic analyses, checks its own findings, and returns a recommendation in which every number can be traced back to the calculation and dataset that produced it.

**Central principle: AI proposes and orchestrates analysis. Deterministic systems calculate the facts.**

## Who it is for

Business, product, strategy, pricing and operations analysts and the managers they report to. They do not write Python or SQL. They need an answer they can defend in a meeting, which means they need to see where each number came from.

## The problem

Dashboards answer "what happened?". Chat assistants answer "what should I do?" but often with numbers that were never computed. DeciSense closes that gap: the language model decides *which* analyses to run and explains the results, but it is never the source of a number.

## User journey

1. Upload a CSV or XLSX file (or load the bundled synthetic retail dataset).
2. The file is validated, typed and profiled. Any change made during ingestion (a renamed column, a parsed date) is recorded and shown.
3. The user opens an analysis session on the dataset and asks a question.
4. The system shows its plan, then live progress as each analysis runs.
5. The result page shows the executive answer, key findings (each labelled fact, inference, forecast or assumption), charts, recommendations, a confidence assessment with its factors, and limitations.
6. On any recommendation the user can click **Why?** and walk the chain: recommendation → findings → evidence → calculation (tool, inputs, SQL) → dataset.
7. The full execution trace (plan, tool calls, critique, decision) is available for inspection.

## Questions the MVP answers

| Type | Example | What runs |
|---|---|---|
| KPI | "What was total revenue in 2025?" | `calculate_kpi` |
| Comparison | "How did Q3 compare with Q2?" | `compare_periods` |
| Trend | "How has revenue trended?" | `analyze_trend` |
| Root cause | "Why did revenue decline in Q3?" | comparison, year-over-year check, decomposition by dimension, price/volume/mix bridge, anomaly scan |
| Anomaly | "Were there unusual weeks?" | `detect_anomalies` |
| Forecast | "What happens to revenue over the next three months?" | backtested model selection, forecast with intervals |
| Pricing | "Did price changes appear to affect demand?" | `calculate_elasticity`, with an explicit non-causal label |
| Prioritization | "Which products should we prioritize?" | `analyze_dimension_performance` (size, growth, margin, stability) |
| Segmentation | "Which customer segments are most valuable?" | `segment_customers` (RFM, concentration) |
| Unsupported | "What was our advertising ROI?" (no advertising data) | none — the system says the data is insufficient |

## What the answer must contain

Every result separates:

- **Facts** — observed or calculated directly from the data.
- **Inferences** — conclusions that combine several facts.
- **Forecasts** — model predictions, always with an interval and the backtest behind the model choice.
- **Assumptions** — stated wherever the data is incomplete.
- **Recommendations** — what to do, why, the supporting evidence, expected impact, risk, and what to monitor.
- **Confidence** — computed from evidence coverage, data completeness, statistical strength, model skill, consistency and the critic's score. It is never the model's self-reported confidence.

When the data cannot support an answer the system says so: *"The available data is insufficient to answer this reliably."*

## MVP scope

In scope: CSV/XLSX ingestion and profiling; KPI, period comparison, trend, contribution and price/volume/mix decomposition, anomaly detection, dimension ranking, RFM segmentation, forecasting with model selection, price elasticity, OLS regression; planner, data analyst, ML analyst, critic and decision agents on LangGraph; an analytics MCP server; evidence objects, claim-to-evidence mapping, evidence graph and execution trace; a Next.js interface; golden-question evaluation with deterministic, routing, grounding and hallucination tests.

Out of scope for the MVP (see roadmap in the README): external research agent, user accounts, multi-dataset joins, scenario simulation, scheduled analyses, enterprise connectors, causal inference methods.

## Non-goals

DeciSense is not a general chatbot, not a RAG system, and not a BI dashboard builder. It has no vector database and no knowledge graph because nothing in the MVP needs one.

## Success criteria

The acceptance checklist in the build brief (section 68) is the definition of done. The evaluation report (`docs/EVALUATION.md`) is the evidence that it is met.
