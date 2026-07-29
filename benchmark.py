#!/usr/bin/env python
"""Run the triage benchmark and print a report.

Examples
--------
    python benchmark.py                          # auto-detect provider, 25 cases
    python benchmark.py --n 100 --provider anthropic
    python benchmark.py --provider ollama --model llama3.1:8b
    python benchmark.py --provider stub          # no credentials needed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dispute_triage.llm import ThrottledProvider  # noqa: E402
from dispute_triage import (  # noqa: E402
    evaluate,
    fetch_cases,
    format_report,
    get_provider,
    triage_batch,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark LLM dispute triage.")
    ap.add_argument("--n", type=int, default=25, help="number of cases (default 25)")
    ap.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "anthropic", "gemini", "openai", "ollama", "stub"],
    )
    ap.add_argument("--model", default=None)
    ap.add_argument("--repairs", type=int, default=1, help="repair attempts (default 1)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None, help="write JSON results here")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="seconds between requests, for rate-limited free tiers")
    ap.add_argument("--max-retries", type=int, default=3,
                    help="retries on rate-limit errors before giving up")
    ap.add_argument("--backoff", type=float, default=4.0,
                    help="base seconds for exponential backoff on 429")
    args = ap.parse_args()

    print(f"Fetching {args.n} CFPB cases with narratives ...")
    cases = fetch_cases(n=args.n, seed=args.seed, use_cache=not args.no_cache)
    if not cases:
        print("No cases fetched. Check your network connection.", file=sys.stderr)
        return 1
    avg_words = sum(c.narrative_words for c in cases) / len(cases)
    print(f"  {len(cases)} cases, mean narrative length {avg_words:0.0f} words")

    provider = get_provider(args.provider, args.model)
    if args.min_interval or args.max_retries != 3:
        provider = ThrottledProvider(
            provider,
            min_interval_s=args.min_interval,
            max_retries=args.max_retries,
            base_backoff_s=args.backoff,
        )
    print(f"Provider: {provider.name} / {provider.model}")
    if provider.name == "stub":
        print(
            "  NOTE: the stub is a rule-based fixture, not a model.\n"
            "  Set GEMINI_API_KEY (free tier), ANTHROPIC_API_KEY, or run\n"
            "  Ollama locally for a real measurement."
        )
    print("Triaging ...")

    results = triage_batch(cases, provider, max_repair_attempts=args.repairs)
    report = evaluate(results)
    print()
    print(format_report(report))

    if args.out:
        payload = {
            "provider": report.provider,
            "model": report.model,
            "n_cases": report.n_cases,
            "success_rate": report.success_rate,
            "agreement_rate": report.agreement_rate,
            "mean_latency_s": report.mean_latency,
            "p95_latency_s": report.p95_latency,
            "cost_per_1k_cases_usd": report.cost_per_1k_cases,
            "hours_saved_per_1k_cases": report.hours_saved_per_1k_cases,
            "failure_modes": dict(report.failure_counts),
            "category_distribution": dict(report.category_dist),
            "cases": [
                {
                    "case_id": r.case.case_id,
                    "true_product": r.case.true_product,
                    "ok": r.ok,
                    "failure_mode": r.failure_mode.value,
                    "error_detail": r.error_detail,
                    "attempts": r.attempts,
                    "latency_s": round(r.latency_s, 3),
                    "result": r.result.model_dump(mode="json") if r.result else None,
                }
                for r in results
            ],
        }
        Path(args.out).write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        print(f"Wrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
