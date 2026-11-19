# ADR-0001: One Python distribution with enforced layers

**Status:** accepted

## Context

The brief suggests `apps/{api,web,mcp-server}` and seven separately packaged libraries. The goal behind that layout is separation of concerns. The system is built and explained by one engineer.

## Decision

Ship one distribution, `decisense`, under `src/decisense/`, with one subpackage per layer (`contracts`, `common`, `storage`, `ingestion`, `analytics`, `tools`, `mcp_server`, `llm`, `evidence`, `agents`, `orchestration`, `evaluation`, `api`). The web client lives in `apps/web`. Allowed imports between layers are listed in `docs/ARCHITECTURE.md` and enforced by `tests/unit/test_architecture.py`, which fails if a forbidden import appears.

## Consequences

- One `pyproject.toml`, one lockfile, one virtual environment, no inter-package version management.
- The separation the brief wanted is still real, because a test enforces it; with separate packages it would be enforced by packaging instead.
- The API and the MCP server are two entry points (`decisense-api`, `decisense-mcp`) of the same distribution and can be deployed as separate processes.
- If a layer ever needs an independent release cycle, the enforced boundaries make extracting it mechanical.
