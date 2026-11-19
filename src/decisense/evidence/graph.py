"""The evidence graph and the answer to "Why?".

    dataset --analyzed_by--> tool call --produced--> evidence --supports--> finding
                                                                              |
                               finding --combined_into--> inference --justifies--> recommendation

`explain` walks it backwards from one recommendation to the dataset.
"""

from __future__ import annotations

from typing import Any

from decisense.contracts.analysis import Recommendation
from decisense.contracts.evidence import (
    Evidence,
    EvidenceGraph,
    Explanation,
    ExplanationStep,
    Finding,
    GraphEdge,
    GraphNode,
)


def _call_id(evidence: Evidence) -> str:
    return f"call:{evidence.id}"


def _call_detail(evidence: Evidence) -> dict[str, Any]:
    prov = evidence.provenance
    if prov is None:
        return {}
    return {
        "tool": prov.tool,
        "tool_version": prov.tool_version,
        "input": prov.input,
        "queries": prov.queries,
        "executed_at": prov.executed_at.isoformat(),
        "duration_ms": prov.duration_ms,
    }


def _dataset_detail(evidence: Evidence, dataset_name: str) -> dict[str, Any]:
    prov = evidence.provenance
    return {
        "name": dataset_name,
        "dataset_id": prov.dataset_id if prov else None,
        "content_hash": prov.dataset_version if prov else None,
    }


def build_graph(
    *,
    dataset_id: str,
    dataset_name: str,
    evidence: list[Evidence],
    findings: list[Finding],
    recommendations: list[Recommendation],
) -> EvidenceGraph:
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []
    known_evidence = {e.id for e in evidence}
    known_findings = {f.id for f in findings}

    if evidence:
        nodes.append(
            GraphNode(
                id=dataset_id, kind="dataset", label=dataset_name,
                detail=_dataset_detail(evidence[0], dataset_name),
            )
        )  # fmt: skip
    for item in evidence:
        tool = item.provenance.tool if item.provenance else "calculation"
        nodes.append(
            GraphNode(id=_call_id(item), kind="tool_call", label=tool, detail=_call_detail(item))
        )
        nodes.append(
            GraphNode(
                id=item.id, kind="evidence", label=item.title, detail={"type": item.type.value}
            )
        )
        edges.append(GraphEdge(source=dataset_id, target=_call_id(item), relation="analyzed_by"))
        edges.append(GraphEdge(source=_call_id(item), target=item.id, relation="produced"))
    for finding in findings:
        nodes.append(
            GraphNode(
                id=finding.id, kind="finding", label=finding.statement,
                detail={"type": finding.type.value, "topic": finding.topic},
            )
        )  # fmt: skip
        if finding.derived_from:
            # An inference is drawn as resting on its parent findings, which rest on evidence.
            edges += [
                GraphEdge(source=parent, target=finding.id, relation="combined_into")
                for parent in finding.derived_from
                if parent in known_findings
            ]
        else:
            edges += [
                GraphEdge(source=evidence_id, target=finding.id, relation="supports")
                for evidence_id in finding.evidence_ids
                if evidence_id in known_evidence
            ]
    for recommendation in recommendations:
        nodes.append(
            GraphNode(
                id=recommendation.id, kind="recommendation", label=recommendation.action,
                detail={"priority": recommendation.priority, "rule": recommendation.rule},
            )
        )  # fmt: skip
        edges += [
            GraphEdge(source=finding_id, target=recommendation.id, relation="justifies")
            for finding_id in recommendation.finding_ids
            if finding_id in known_findings
        ]
    return EvidenceGraph(nodes=nodes, edges=edges)


def explain(
    recommendation: Recommendation,
    *,
    findings: list[Finding],
    evidence: list[Evidence],
    dataset_name: str,
) -> Explanation:
    """One chain per (finding, evidence) pair supporting the recommendation."""
    finding_by_id = {f.id: f for f in findings}
    evidence_by_id = {e.id: e for e in evidence}
    head = ExplanationStep(
        kind="recommendation",
        id=recommendation.id,
        label=recommendation.action,
        detail={
            "reason": recommendation.reason,
            "rule": recommendation.rule,
            "impact": recommendation.impact.model_dump(mode="json")
            if recommendation.impact
            else None,
        },
    )
    chains: list[list[ExplanationStep]] = []
    for finding_id in recommendation.finding_ids:
        finding = finding_by_id.get(finding_id)
        if finding is None:
            continue
        finding_step = ExplanationStep(
            kind="finding",
            id=finding.id,
            label=finding.statement,
            detail={
                "type": finding.type.value,
                "caveats": finding.caveats,
                "derived_from": finding.derived_from,
            },
        )
        for evidence_id in finding.evidence_ids:
            item = evidence_by_id.get(evidence_id)
            if item is None:
                continue
            chains.append(
                [
                    head,
                    finding_step,
                    ExplanationStep(
                        kind="evidence", id=item.id, label=item.title,
                        detail={"type": item.type.value, "summary": item.summary},
                    ),
                    ExplanationStep(
                        kind="tool_call", id=_call_id(item),
                        label=item.provenance.tool if item.provenance else "calculation",
                        detail=_call_detail(item),
                    ),
                    ExplanationStep(
                        kind="dataset",
                        id=item.provenance.dataset_id if item.provenance else "",
                        label=dataset_name,
                        detail=_dataset_detail(item, dataset_name),
                    ),
                ]
            )  # fmt: skip
    return Explanation(
        recommendation_id=recommendation.id, action=recommendation.action, chains=chains
    )
