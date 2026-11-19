# ADR-0003: Every agent has a deterministic baseline; the LLM is optional and always verified

**Status:** accepted

## Context

The product principle is that the LLM proposes and orchestrates while deterministic code computes. Three practical needs follow from taking that seriously:

1. Tests and evaluation must be repeatable and must not need an API key.
2. A model outage must not take the product down.
3. LLM output must never be the only thing standing between the user and an invented number.

## Decision

Each agent step that can use an LLM also has a rule-based implementation that produces the same output type:

| Step | Rule-based baseline | LLM version |
|---|---|---|
| Plan | keyword intent classifier + per-intent task templates | structured-output plan |
| Findings | templates over evidence (the only implementation — no LLM) | — |
| Critique | deterministic checks | additional advisory issues |
| Recommendations and executive answer | decision rules + templates | rewrite and prioritization |

Both versions pass through the same validators. If the LLM output fails validation or grounding, the baseline output is used and a `fallback` event is written to the trace. `LLM_PROVIDER=none` runs the baseline alone.

## Consequences

- The system is fully demonstrable offline, and the default evaluation run is deterministic.
- The value the LLM adds is measurable: the evaluation harness can run both modes on the same questions.
- The rule-based planner understands a limited vocabulary. Questions phrased outside it are classified less reliably without an LLM. This is a stated limitation, and it is the reason the LLM planner exists.
- More code than an LLM-only design. The extra code is the guard rail, so it is not optional.
