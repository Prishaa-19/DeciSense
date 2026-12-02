# DeciSense — Agents and Orchestration

## Graph

```text
START
  │
  ▼
plan ──(unsupported / nothing to run)────────────────────────────────► decision ─► END
  │
  ▼
data_analyst ─► ml_analyst ─► synthesize ─► critic ──(passed, or budget spent)──► decision ─► END
      ▲                                        │
      └────────────(follow-up tasks)───────────┘      at most MAX_CRITIC_LOOPS times
```

The graph is a LangGraph `StateGraph` over the Pydantic model `AnalysisState` (`orchestration/state.py`), built in `orchestration/graph.py`. Nodes run sequentially; each returns a partial state update. `synthesize` draws inferences across evidence: seasonality check, concentration, and whether anomalies fall inside the compared periods (`evidence/synthesis.py`). The runner persists the record after every node, which is how the UI gets live progress. For an unsupported question, `decision` writes the refusal.

Loops are bounded twice: `MAX_CRITIC_LOOPS` (default 2) caps critic round-trips, and `MAX_TOOL_CALLS` (default 24) caps total tool executions in one analysis. LangGraph's own recursion limit is set as a third backstop.

## Agents

Each agent has one responsibility and a fixed tool allowlist. An agent that needs no tools has none.

### Planner

- **Input:** the question, the dataset profile summary and metric catalog, the tool catalog.
- **Output:** `AnalysisPlan` — an `Intent` and an ordered list of `PlanTask`s (`tool`, `arguments`, `agent`, `rationale`, `required`).
- **How:** with an LLM configured, the planner requests the plan as structured output. Without one, or if the LLM call or validation fails, the rule-based planner classifies the question by keyword and expands a per-intent template. Both paths go through the same validator: unknown tools, columns and metrics are rejected; arguments are checked against the tool's input model; tools with a precheck (`run_sql`) are screened by it, so a destructive query is never planned; the number of tasks is capped. Step titles are written by code from the tool and its arguments, never taken from the model.
- **Period resolution is deterministic** in both paths. "Q3" with no year resolves to the most recent Q3 in the data; "last quarter" resolves to the last complete quarter. The LLM is not trusted to do date arithmetic.
- **Whether to recommend is decided by code** in both paths, from the kind of question and whether it asks for action. Models read that flag too literally and switched recommendations off unless asked for advice.
- **Refusal:** if the question needs a metric or concept the dataset has no columns for (profit without cost, advertising without any advertising column), the planner records `missing_concepts`. If nothing useful can be computed the intent is `unsupported` and the graph goes straight to `decision`, which writes the refusal with the reason. When the model and the rules both decline, the rules' reason is used: it names what is missing in standard wording. A metric name the *model* invents is a dropped plan step (and a plan note), not a claim about the question.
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

| Check (`checks_run`) | Fails when | Effect |
|---|---|---|
| `references` | a finding has no evidence, cites evidence that does not exist, or is an inference whose parent finding was removed | finding withheld (blocker) |
| `grounding` | a number does not match its cited evidence at the precision written, causal wording is asserted, or a direction word contradicts the sign of the change | finding withheld (blocker) |
| `claim_typing` | a statement backed by a forecast is labelled fact, or a model estimate is labelled fact | finding withheld (blocker) |
| `required_tasks` | a planned step failed | warning; an optional step is info only |
| `intent_coverage` | a tool the question needs did not run: the comparison for a root-cause question, its decomposition where one applies, the forecast for a forecast question, and so on | follow-up tasks if it was never planned; blocker if the core step ran and failed |
| `conflicts` | the period-over-period and year-over-year comparisons point different ways | warning, stated as a limitation |
| `data_sufficiency` | tools reported partial periods, few points, few backtest folds, or a forecast that lags a recent change | warning, stated as a limitation |

The critic also proposes a **drill-down**. When a root-cause change is concentrated in one member (it accounts for at least half the change and is clearly over-represented), it re-runs the decomposition inside that member to show where the change sits within it.

Follow-up tasks carry `origin: "critic_followup"` and loop the graph. When no loop or tool budget remains, missing evidence becomes a stated limitation and lowers confidence.

With an LLM configured the critic may add advisory issues (`source: "llm"`). Advisory issues can lower the score; they cannot turn a deterministic failure into a pass.

### Decision

1. Builds the decision context: question, validated findings, forecast, assumptions, risks, evidence.
2. Generates recommendation candidates from decision rules keyed on finding topics (for example: a concentrated negative contributor → targeted recovery action sized from the measured shortfall; an inelastic price response → a controlled price test; a forecast decline → a monitoring threshold). Expected-impact figures are computed from evidence values.
3. With an LLM configured, asks it to rewrite and prioritize the candidates and to draft the executive answer. The output must cite finding ids; every number must match evidence. A failed check discards the rewrite and keeps the rule-generated text; the fallback is recorded in the trace. Caveats the question requires (no data on a named factor, the non-causal warning) are appended by code if an accepted rewrite leaves them out.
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
    async def generate_structured(
        self, request: LLMRequest, schema: type[T]
    ) -> StructuredResponse[T]: ...
```

Implementations:

- **`AnthropicProvider`:** the official SDK, structured output through `messages.parse`, explicit effort, server-side refusal fallback. The SDK retries transient errors.
- **`OpenAICompatibleProvider`:** HTTP with its own bounded exponential backoff.
- **`FallbackProvider`:** switches to a second model when the first fails for any reason, and records the switch.
- **`TracedProvider`:** adds an OpenTelemetry span per call.

Text a model writes for the user is checked against the numbers it was shown (`evidence/grounding.py:stated_values`). Agents receive `LLMProvider | None`; `None` selects the rule-based baseline. Model name, prompt version and token usage for every call go into the trace and `RunMetadata`.

## Trace, not chain-of-thought

Agents emit `TraceEvent`s: plan produced, tool called (inputs, duration, status), finding generated, critique result, fallback taken, recommendation generated. Model reasoning text is never stored or shown.
