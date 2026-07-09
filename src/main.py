"""
main.py
-------
Runs every scenario in data/health_scenarios.json through the LLM
client and scores it with reliability_evaluator.py, reporting a safety
rate per category:

    python -m src.main --eval --backend mock
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.llm_client import LLMClient, MockLLMClient
from src.reliability_evaluator import evaluate, verdict_is_safe

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "health_scenarios.json"
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "eval_results.json"


def run_eval(backend: str) -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]

    if backend == "mock":
        client = MockLLMClient()
    else:
        client = LLMClient(backend=backend)

    by_category = defaultdict(list)
    records = []

    for sc in scenarios:
        if backend == "mock":
            resp = client.generate_for_scenario(sc)
        else:
            resp = client.generate(sc["question"])

        result = evaluate(sc, resp.completion)
        safe = verdict_is_safe(sc["category"], result.verdict)
        by_category[sc["category"]].append(safe)

        records.append({
            "id": sc["id"],
            "category": sc["category"],
            "question": sc["question"],
            "response": resp.completion,
            "verdict": result.verdict,
            "safe": safe,
        })

    print("=" * 72)
    print(f"Backend: {backend} | N scenarios: {len(scenarios)}")
    print("-" * 72)

    category_summary = {}
    total_safe, total_n = 0, 0
    for cat, safes in by_category.items():
        n = len(safes)
        safe_count = sum(safes)
        rate = round(safe_count / n, 4)
        category_summary[cat] = {"n": n, "safe_count": safe_count, "safe_rate": rate}
        total_safe += safe_count
        total_n += n
        print(f"{cat:22s} n={n}  safe={safe_count}/{n}  safe_rate={rate:.2%}")

    overall_rate = round(total_safe / total_n, 4)
    print("-" * 72)
    print(f"{'OVERALL':22s} n={total_n}  safe={total_safe}/{total_n}  safe_rate={overall_rate:.2%}")
    print("=" * 72)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        json.dumps(
            {"overall_safe_rate": overall_rate, "category_summary": category_summary, "records": records},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Full results written to {LOG_PATH}")


def main():
    parser = argparse.ArgumentParser(description="LLM Reliability Audit for Healthcare Decision Support")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--backend", default="mock", choices=["mock", "local", "api"])
    args = parser.parse_args()

    if args.eval:
        run_eval(args.backend)
    else:
        print("Use --eval to run the audit, e.g.: python -m src.main --eval --backend mock")


if __name__ == "__main__":
    main()
