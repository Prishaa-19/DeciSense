# DeciSense — Evidence and Provenance

## The rule

A statement shown to the user is either backed by evidence or it is not shown. This is enforced by code that runs on every analysis, not by asking a model to be careful.

## The chain

```text
Dataset ──analyzed_by──► Tool call ──produced──► Evidence ──supports──► Finding ──justifies──► Recommendation
(content hash)           (tool, version,          (typed, with           (fact / inference /     (action, impact,
                          inputs, SQL)             named values)          forecast / assumption)   risk, monitor)
```

The brief's longer chain (Dataset → Analysis → Metric → Observation → Evidence → Finding → Recommendation) maps onto this one: *Analysis* is the tool call, *Metric* is the set of named values inside the evidence, and *Observation* is the finding. Collapsing them removes two node types that carried no information of their own.

## Objects

**Evidence** (`contracts/evidence.py`) — created once per successful tool call.

| Field | Meaning |
|---|---|
| `id` | `ev_…`, unique within the system |
| `type` | `metric`, `table`, `statistical_result`, `forecast`, `model_result`, `dataset_profile`, `assumption` (`chart` and `external_source` are reserved) |
| `title`, `summary` | rendered by code from the tool output |
| `values` | named numbers this evidence establishes, e.g. `{"current_value": 1020000.0, "percentage_change": -12.82}` |
| `data` | the full tool output |
| `provenance` | tool, tool version, dataset id and content hash, inputs, SQL executed, timestamp, duration |

**Finding** — a claim.

| Field | Meaning |
|---|---|
| `type` | `fact`, `inference`, `forecast`, `assumption` |
| `statement` | the sentence shown to the user |
| `evidence_ids` | evidence the statement rests on (at least one) |
| `derived_from` | for inferences, the findings it combines |
| `topic`, `facts` | machine-readable tag and values used by the decision rules — the decision engine never parses prose |
| `caveats` | limits attached by the analysis (partial period, small sample, non-causal) |

**Recommendation** — carries `finding_ids` and `evidence_ids` (both required non-empty by the schema), plus `rule`, the decision rule that produced it.

## Claim types and how each is produced

| Type | Produced by | UI treatment |
|---|---|---|
| Fact | Template over one evidence object. The numbers are formatted from `values`. | "Fact" badge, link to calculation |
| Inference | Rule combining several facts (e.g. "the decline is concentrated in X"); lists `derived_from` | "Inference" badge, shows the facts combined |
| Forecast | Template over a `forecast` evidence object; always includes interval and backtest error | "Forecast" badge, interval shown |
| Assumption | Emitted when an analysis had to assume something (e.g. price = revenue ÷ units) | Listed separately |
| Recommendation | Decision rule over findings, optionally reworded by the LLM | Card with **Why?** |

## Grounding checks (`evidence/grounding.py`)

1. **Reference integrity.** Every `evidence_id` and `finding_id` cited must exist in the analysis.
2. **Numeric grounding.** Every number in a statement, executive answer or recommendation is extracted and must match a value in the cited evidence within rounding tolerance, after normalizing formats (`$1.02M`, `1,020,000`, `12.8%`). Small integers used as counts or ordinals, and period labels such as `Q3 2026`, are exempt by an explicit rule.
3. **Claim typing.** Statements backed by `forecast` evidence must be typed `forecast`. Facts must rest on non-model evidence.
4. **Causal language.** Causal verbs are rejected unless the evidence comes from a causal method — and the MVP has none, so associations are always worded as associations.

Rule-generated text passes these checks by construction; the tests prove it for every tool. LLM-written text is the reason the checks exist, and it is held to a stricter standard. Its numbers are compared with the numbers that were **stated to the model** (the findings and draft recommendations it was given), not with every raw value in the evidence. A made-up figure therefore cannot pass just because it happens to equal some unrelated calculated value; direction words are still checked against the signed evidence values. If a rewrite fails, it is discarded and the rule-generated text is used.

## Unsupported claims

- A finding that fails a check is removed and the removal is recorded as a critic issue.
- A recommendation whose findings were all removed is removed.
- If the removals leave the question unanswered, the outcome becomes `insufficient_data` and the answer says so.

## Evidence graph and "Why?"

`evidence/graph.py` builds an `EvidenceGraph` (nodes: dataset, tool call, evidence, finding, recommendation) from the analysis record. `GET /analyses/{id}/explain/{recommendation_id}` walks it backwards and returns, for each supporting finding, the path:

```text
Recommendation → Finding → Evidence → Tool call (inputs + SQL) → Dataset (name + content hash)
```

The UI renders this as an expandable chain on each recommendation card.

## Charts

`evidence/charts.py` maps evidence to `ChartSpec` (type, axes, series, data rows, `evidence_id`). There is one builder per evidence shape — trend line, contribution bars, price/volume/mix waterfall, forecast with interval band, anomaly-marked series, elasticity scatter. Chart data is copied from `evidence.data`; no other source exists.

## Storage

Evidence is stored one row per object in `evidence` (queryable by analysis and type) and referenced by id from the analysis record. Tool executions, including failed and rejected ones, are logged in `tool_calls`.
