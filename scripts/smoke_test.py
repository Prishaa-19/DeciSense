"""Smoke test of a running DeciSense stack, through the web app's API proxy.

    python3 scripts/smoke_test.py http://localhost:3000

Standard library only, so it runs on a bare CI runner. Checks that the API is up
on the expected database, that a dataset loads, that a question is analysed to a
grounded answer with recommendations, and that the evidence and the Why? chain
resolve. Exits non-zero on the first failure.
"""

from __future__ import annotations

import http.cookiejar
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:3000").rstrip("/") + "/api/v1"
EXPECTED_DATABASE = sys.argv[2] if len(sys.argv) > 2 else "postgresql"
QUESTION = "Why did revenue decline in Q3?"
# Keeps the web app's visitor cookie, as a browser does, so every call uses one workspace.
OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def call(method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 120) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"content-type": "application/json"}
    )
    try:
        with OPENER.open(request, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"FAIL {method} {path}: HTTP {exc.code} {exc.read()[:500]!r}") from exc


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL {message}")
    print(f"ok   {message}")


def wait_for_health(deadline: float) -> dict[str, Any]:
    last = ""
    while time.monotonic() < deadline:
        try:
            health: dict[str, Any] = call("GET", "/health", timeout=10)
            if health.get("status") == "ok":
                return health
            last = str(health)
        except (SystemExit, OSError) as exc:
            last = str(exc)
        time.sleep(2)
    raise SystemExit(f"FAIL the API did not become healthy: {last}")


def main() -> None:
    health = wait_for_health(time.monotonic() + 180)
    check(
        health["database"] == f"{EXPECTED_DATABASE}:up",
        f"API healthy on {health['database']} with {health['tools']} tools",
    )
    check(health["tools"] == 13, "all 13 analytics tools registered")

    dataset = call("POST", "/datasets/sample", {"name": "retail"})["dataset"]
    check(
        dataset["profile"]["row_count"] > 40_000,
        f"sample dataset loaded ({dataset['profile']['row_count']:,} rows)",
    )
    check(dataset["is_synthetic"] is True, "sample dataset marked synthetic")

    session = call("POST", "/sessions", {"dataset_id": dataset["id"]})
    accepted = call("POST", f"/sessions/{session['id']}/questions", {"question": QUESTION})
    check(accepted["status"] == "queued", "question accepted and queued")

    analysis: dict[str, Any] = {}
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        analysis = call("GET", f"/analyses/{accepted['analysis_id']}")["analysis"]
        if analysis["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(1)
    status = analysis.get("status")
    detail = "" if status == "completed" else f" (status {status}: {analysis.get('error')})"
    check(status == "completed", f"analysis completed{detail}")

    result = analysis["result"]
    check(result["outcome"] == "answered", "question answered")
    check(
        "Electronics" in result["executive_answer"], "answer names the planted driver (Electronics)"
    )
    check(len(result["recommendations"]) >= 1, "at least one recommendation")
    check(bool(result["charts"]), "charts produced")
    check(analysis["metadata"]["tool_transport"] == "mcp", "tools called over MCP")

    evidence = call("GET", f"/analyses/{analysis['id']}/evidence")
    stored = {e["id"] for e in evidence["evidence"]}
    check(bool(stored), f"{len(stored)} evidence objects stored")
    check(
        all(set(f["evidence_ids"]) <= stored for f in evidence["findings"]),
        "every finding cites stored evidence",
    )
    check(
        all(len(e["provenance"]["dataset_version"]) == 64 for e in evidence["evidence"]),
        "every evidence object records the dataset hash",
    )

    recommendation = result["recommendations"][0]
    why = call("GET", f"/analyses/{analysis['id']}/explain/{recommendation['id']}")
    check(bool(why["chains"]), "Why? chain resolves")
    check(
        all(chain[3]["detail"].get("queries") for chain in why["chains"]),
        "every Why? chain reaches the SQL that was run",
    )
    print("smoke test passed")


if __name__ == "__main__":
    main()
