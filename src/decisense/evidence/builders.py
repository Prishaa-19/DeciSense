"""Turn a successful tool result into an `Evidence` object.

`Evidence.values` holds every number the tool returned, keyed by its path in
the output, plus the method's fixed constants (interval levels, significance
thresholds). Those are the only numbers a claim citing this evidence may state.
"""

from __future__ import annotations

from typing import Any

from decisense.common.clock import utcnow
from decisense.common.ids import new_id
from decisense.contracts.evidence import Evidence, EvidenceType
from decisense.contracts.tools import ToolResult
from decisense.evidence.formatting import (
    GRAIN_ADJECTIVE,
    column_text,
    filters_text,
    join_names,
    period_text,
)
from decisense.evidence.grounding import numeric_leaves

# Fixed numbers that belong to a method, not to the data. A sentence may quote them.
CONSTANTS: dict[str, dict[str, float]] = {
    "forecast": {"interval_level_80": 80, "interval_level_95": 95, "parsimony_tolerance_pct": 5},
    "calculate_elasticity": {
        "confidence_level": 95, "significance_level": 0.05, "p_floor": 0.001, "unit_price_change_pct": 1,
    },
    "run_regression": {"confidence_level": 95, "significance_level": 0.05, "p_floor": 0.001},
    "analyze_trend": {"significance_level": 0.05, "p_floor": 0.001},
    "segment_customers": {"top_decile_pct": 10},
}  # fmt: skip


def _title(tool: str, out: dict[str, Any], arguments: dict[str, Any]) -> str:
    label = str(out.get("label") or out.get("metric") or "")
    scope = filters_text(arguments.get("filters"))

    def periods() -> str:
        current = period_text(out["current_period"]["label"])
        comparison = period_text(out["comparison_period"]["label"])
        return f"{current} vs {comparison}"

    if tool == "inspect_dataset":
        return "Dataset structure"
    if tool == "profile_data":
        return "Data profile"
    if tool == "run_sql":
        return "Custom query"
    if tool == "calculate_kpi":
        period = out.get("period")
        when = f", {period_text(period['label'])}" if period else ""
        by = f" by {column_text(out['group_by'])}" if out.get("group_by") else ""
        return f"{label}{by}{when}{scope}"
    if tool == "compare_periods":
        return f"{label}: {periods()}{scope}"
    if tool == "analyze_trend":
        return f"{GRAIN_ADJECTIVE[out['grain']].capitalize()} {label.lower()} trend{scope}"
    if tool == "analyze_revenue_decomposition":
        return f"What changed in {label.lower()}: {periods()}{scope}"
    if tool == "detect_anomalies":
        return f"Unusual {out['grain']}s in {label.lower()}{scope}"
    if tool == "analyze_dimension_performance":
        return f"{column_text(out['dimension']).capitalize()} ranking by {label.lower()}{scope}"
    if tool == "segment_customers":
        return f"Customer segments (recency, frequency, spend){scope}"
    if tool == "forecast":
        return f"{label} forecast: next {out['horizon']} {out['grain']}(s){scope}"
    if tool == "calculate_elasticity":
        return f"Price elasticity of demand{scope}"
    if tool == "run_regression":
        return f"Regression of {out['target']} on {join_names(list(out['features']))}{scope}"
    return tool.replace("_", " ").capitalize()


def build_evidence(
    result: ToolResult,
    *,
    analysis_id: str,
    task_id: str | None,
    evidence_type: EvidenceType,
) -> Evidence:
    if not result.ok or result.output is None or result.provenance is None:
        raise ValueError("Evidence can only be built from a successful tool result.")
    output = result.output
    values = numeric_leaves(output)
    for name, constant in CONSTANTS.get(result.tool, {}).items():
        values[f"constant.{name}"] = constant
    if isinstance(output.get("columns"), list):
        values["column_count"] = float(len(output["columns"]))

    title = _title(result.tool, output, result.provenance.input)
    return Evidence(
        id=new_id("ev"),
        analysis_id=analysis_id,
        type=evidence_type,
        title=title,
        summary=f"Calculated by {result.tool} v{result.provenance.tool_version}.",
        values=values,
        data=output,
        task_id=task_id,
        provenance=result.provenance,
        created_at=utcnow(),
    )
