"""`decisense-eval`: run the golden questions and write the report.

uv run decisense-eval            rule-based agents (deterministic, no key needed)
uv run decisense-eval --llm      with the LLM configured in the environment
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from decisense.common.config import Settings
from decisense.common.logging import configure_logging
from decisense.evaluation.harness import run_evaluation
from decisense.evaluation.report import render_markdown, write_report
from decisense.llm.factory import build_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DeciSense evaluation benchmark")
    parser.add_argument(
        "--llm", action="store_true", help="use the LLM provider from the environment"
    )
    parser.add_argument("--only", nargs="*", help="run only these question ids")
    parser.add_argument(
        "--no-write", action="store_true", help="print the report without writing files"
    )
    options = parser.parse_args()

    configure_logging("WARNING")
    llm = None
    if options.llm:
        llm = build_llm(Settings())
        if llm is None:
            sys.exit(
                "--llm was given but LLM_PROVIDER is 'none'. Set LLM_PROVIDER and LLM_API_KEY."
            )

    report = run_evaluation(llm, only=options.only)
    print(render_markdown(report))
    if not options.no_write and not options.only:
        root = Path(__file__).resolve().parents[3]
        for path in write_report(report, root):
            print(f"wrote {path.relative_to(root)}")
    if report.metrics["end_to_end_success_rate"] < 1.0:
        sys.exit(1)
