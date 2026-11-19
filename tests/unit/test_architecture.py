"""The layering described in docs/ARCHITECTURE.md, enforced.

Each top-level subpackage of `decisense` may import only the subpackages listed
for it here. The test reads the source with `ast`, so an import that is never
executed still counts.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "decisense"

# layer -> layers it may import
ALLOWED: dict[str, set[str]] = {
    "contracts": set(),
    "common": {"contracts"},
    "storage": {"contracts", "common"},
    "ingestion": {"contracts", "common", "storage"},
    "analytics": {"contracts", "common"},
    "tools": {"contracts", "common", "storage", "analytics"},
    "mcp_server": {"contracts", "common", "storage", "tools"},
    "llm": {"contracts", "common"},
    "evidence": {"contracts", "common"},
    "agents": {"contracts", "common", "llm", "evidence", "tools"},
    "orchestration": {
        "contracts", "common", "storage", "tools", "mcp_server", "llm", "evidence", "agents",
    },
    "evaluation": {
        "contracts", "common", "storage", "ingestion", "analytics", "tools", "mcp_server", "llm",
        "evidence", "agents", "orchestration",
    },
    "api": {
        "contracts", "common", "storage", "ingestion", "tools", "mcp_server", "llm", "evidence",
        "agents", "orchestration",
    },
}  # fmt: skip

# Agents reach analytics only through the ToolClient protocol and the tool catalog.
AGENT_TOOL_MODULES = {"decisense.tools.client", "decisense.tools.registry"}


def _imports(path: Path) -> set[str]:
    """Fully qualified `decisense.*` modules imported by a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.startswith("decisense"))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.level == 0
            and node.module.startswith("decisense")
        ):
            found.add(node.module)
            if node.module == "decisense":
                found.update(f"decisense.{a.name}" for a in node.names)
    return found


def _layer(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in ALLOWED else None


def _modules() -> list[tuple[str, Path]]:
    return sorted(
        (path.relative_to(SRC).parts[0], path)
        for path in SRC.rglob("*.py")
        if len(path.relative_to(SRC).parts) > 1
    )


def test_every_subpackage_is_a_known_layer() -> None:
    packages = {p.name for p in SRC.iterdir() if p.is_dir() and not p.name.startswith("__")}
    assert packages <= set(ALLOWED), f"Unlisted subpackage(s): {sorted(packages - set(ALLOWED))}"


@pytest.mark.parametrize(
    ("layer", "path"), _modules(), ids=lambda v: str(v) if isinstance(v, str) else v.name
)
def test_module_respects_layer_boundaries(layer: str, path: Path) -> None:
    violations = []
    for module in _imports(path):
        target = _layer(module)
        if target is None or target == layer:
            continue
        if target not in ALLOWED[layer]:
            violations.append(module)
    assert not violations, (
        f"{path.relative_to(SRC.parent)} ({layer}) must not import {sorted(violations)}. "
        f"Allowed layers: {sorted(ALLOWED[layer])}"
    )


def test_agents_use_tools_only_through_the_client_and_catalog() -> None:
    agents_dir = SRC / "agents"
    if not agents_dir.is_dir():
        pytest.skip("agents layer not built yet")
    offenders = {}
    for path in agents_dir.rglob("*.py"):
        bad = {
            m
            for m in _imports(path)
            if m.startswith("decisense.tools") and m not in AGENT_TOOL_MODULES
        }
        if bad:
            offenders[path.name] = sorted(bad)
    assert not offenders, f"Agents may import only {sorted(AGENT_TOOL_MODULES)}: {offenders}"


def test_api_contains_no_analysis_logic() -> None:
    for path in (SRC / "api").rglob("*.py"):
        imported = _imports(path)
        assert not any(m.startswith("decisense.analytics") for m in imported), path.name
        # Heavy numerical libraries have no business in request handlers.
        tree = ast.parse(path.read_text(encoding="utf-8"))
        third_party = {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        } | {
            a.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
        }
        assert not third_party & {"pandas", "numpy", "duckdb", "statsmodels", "scipy"}, path.name


def test_analytics_never_touches_an_llm_or_the_network() -> None:
    forbidden = {"anthropic", "openai", "httpx", "requests", "langgraph", "langchain", "fastmcp"}
    for layer in ("analytics", "ingestion", "storage", "contracts"):
        for path in (SRC / layer).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            roots = {
                (n.module or "").split(".")[0]
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom)
            } | {
                a.name.split(".")[0]
                for n in ast.walk(tree)
                if isinstance(n, ast.Import)
                for a in n.names
            }
            assert not roots & forbidden, f"{layer}/{path.name} imports {sorted(roots & forbidden)}"
