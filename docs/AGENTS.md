# DeciSense — Agents and Orchestration

## Graph

```text
START
  │
  ▼
plan ──(unsupported / nothing to run)──────────────► finalize ─► END
  │
  ▼
data_analyst ─► ml_analyst ─► critic ──(passed, or budget exhausted)──► decision ─► finalize ─► END
      ▲                         │
      └──(follow-up tasks)──────┘      at most MAX_CRITIC_LOOPS times
```

The graph is a LangGraph `StateGraph` over the Pydantic model `AnalysisState` (`orchestration/state.py`). Nodes run sequentially; each returns a partial state update. The runner persists the record after every node, which is how the UI gets live progress.

Loops are bounded twice: `MAX_CRITIC_LOOPS` (default 2) caps critic round-trips, and `MAX_TOOL_CALLS` (default 24) caps total tool executions in one analysis. LangGraph's own recursion limit is set as a third backstop.

## Agents

Each agent has one responsibility and a fixed tool allowlist. An agent that needs no tools has none.

### Planner

- **Input:** the question, the dataset profile summary and metric catalog, the tool catalog.
- **Output:** `AnalysisPlan` — an `Intent` and an ordered list of `PlanTask`s (`tool`, `arguments`, `agent`, `rationale`, `required`).
- **How:** with an LLM configured, the planner requests the plan as structured output. Without one, or if the LLM call or validation fails, the rule-based planner classifies the question by keyword and expands a per-intent template. Both paths go through the same validator: unknown tools, columns and metrics are rejected; arguments are checked against the tool's input model; the number of tasks is capped.
- **Period resolution is deterministic** in both paths. "Q3" with no year resolves to the most recent Q3 in the data; "last quarter" resolves to the last complete quarter. The LLM is not trusted to do date arithmetic.
- **Refusal:** if the question needs a metric or concept the dataset has no columns for (profit without cost, advertising without any advertising column), the planner records `missing_concepts`. If nothing useful can be computed the intent is `unsupported` and the graph goes straight to `finalize`.
- **Tools:** none (it reads the profile that ingestion already produced).

### Data analyst

- **Responsibility:** descriptive and diagnostic analysis — KPIs, period comparisons, trends, decomposition, anomalies, dimension ranking, customer segmentation, guarded SQL.
- **Tools:** `inspect_dataset`, `profile_data`, `run_sql`, `calculate_kpi`, `compare_periods`, `analyze_trend`, `analyze_revenue_decomposition`, `detect_anomalies`, `analyze_dimension_performance`, `segment_customers`.
- **How:** executes its tasks through the `ToolClient`, retries transient failures with exponential backoff (never validation errors), converts each `ToolResult` into `Evidence`, and renders findings from evidence with templates.

### ML analyst

- **Responsibility:** predictive and statistical modelling — forecasting with model selection, price elasticity, regression.
- **Tools:** `forecast`, `calculate_elasticity`, `run_regression`.
- **How:** same execution contract as the data analyst. Its findings are typed `forecast` or `inference`, never `fact`, and always carry the model's caveats (interval, backtest error, non-causal warning).

The two analysts are deliberately *bounded executors*, not free-roaming tool loops: the plan says what to run, the agent runs it, handles failure and turns results into evidence and findings. Deciding what to run next is the planner's and critic's job. This keeps tool use auditable and the number of calls predictable.

### Critic

Runs deterministic checks first; they alone decide pass or fail.

| Check | Fails when |
|---|---|
| `evidence_exists` | a finding cites an evidence id that does not exist |
| `finding_has_evidence` | a finding has no evidence |
| `numbers_grounded` | a number in a statement does not match any value in its cited evidence |
| `claim_typing` | a forecast is typed as fact; an inference has no supporting facts |
| `causal_language` | causal wording ("caused", "because of", "led to") appears without a causal method |
| `required_tasks` | a required task failed and nothing covers it |
| `intent_coverage` | the evidence types the intent needs are missing (e.g. root cause without a decomposition) |
| `data_sufficiency` | tools reported too few periods or observations |
| `conflicts` | two pieces of evidence disagree (e.g. quarter-over-quarter down, year-over-year up) — reported, not hidden |

If evidence is missing and a tool could supply it, the critic emits follow-up `PlanTask`s (origin `critic_followup`) and the graph loops. If nothing can supply it, the issue becomes a stated limitation and lowers confidence.

With an LLM configured the critic may add advisory issues (`source: "llm"`). Advisory issues can lower the score; they cannot turn a deterministic failure into a pass.

### Decision

1. Builds the decision context: question, validated findings, forecast, assumptions, risks, evidence.
2. Generates recommendation candidates from decision rules keyed on finding topics (for example: a concentrated negative contributor → targeted recovery action sized from the measured shortfall; an inelastic price response → a controlled price test; a forecast decline → a monitoring threshold). Expected-impact figures are computed from evidence values.
3. With an LLM configured, asks it to rewrite and prioritize the candidates and to draft the executive answer. The output must cite finding ids; every number must match evidence. A failed check discards the rewrite and keeps the rule-generated text; the fallback is recorded in the trace.
4. Computes the confidence assessment (below).

The decision agent cannot create findings or evidence.

## Confidence

`confidence = Σ weight × factor`, with each factor in 0..1 and shown to the user:

| Factor | Measures |
|---|---|
| Evidence coverage | share of planned required tasks that produced evidence |
| Data completeness | missing-value rate of the columns used, partial periods |
| Statistical strength | p-values, sample sizes, interval widths where the analysis has them |
| Model performance | forecast skill versus the naive baseline (when a forecast is used) |
| Consistency | absence of conflicting evidence |
| Assumptions | penalty per stated assumption |
| Critic score | the critic's final score |

Factors that do not apply to an analysis are dropped and the remaining weights renormalized. Levels: below 0.5 low, 0.5–0.75 moderate, above 0.75 high.

## LLM abstraction

```python
class LLMProvider(Protocol):
    name: str
    model: str
    async def generate(self, request: LLMRequest) -> LLMResponse: ...
    async def generate_structured(self, request: LLMRequest, schema: type[T]) -> StructuredResponse[T]: ...
```

Implementations: `AnthropicProvider`, `OpenAICompatibleProvider`, and `FallbackProvider`, which wraps a primary and a secondary provider, retries transient errors with backoff, and records which model answered. Agents receive `LLMProvider | None`; `None` selects the rule-based baseline. Model name, prompt version and token usage for every call go into the trace and `RunMetadata`.

## Trace, not chain-of-thought

Agents emit `TraceEvent`s: plan produced, tool called (inputs, duration, status), finding generated, critique result, fallback taken, recommendation generated. Model reasoning text is never stored or shown.
