"""Measurement.

The job advert asks for tools that are instrumented: usage captured, time saved
or quality gained measured. So this module answers three questions with numbers
rather than adjectives.

  1. Reliability - what share of cases produce a valid record, and when it
     fails, how does it fail?
  2. Speed and cost - latency per case, tokens, and dollars per thousand cases.
  3. Quality - does the model's category agree with the regulator's own
     classification of the same case?

Question 3 is the one most portfolio projects cannot answer, because they have
no ground truth. CFPB ships labels, so agreement is measurable rather than
asserted.
"""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from .schema import DisputeCategory
from .triage import FailureMode, TriagedCase

# Baseline for the time-saved calculation. 4 minutes is a deliberately
# conservative read of manual triage: open the case, read a few hundred words of
# narrative, decide a bucket and a priority, write a note. Change this constant
# and the headline number changes with it, which is the honest way to present it.
MANUAL_SECONDS_PER_CASE = 240.0

# Published per-million-token prices, USD. Update alongside provider pricing.
PRICING = {
    ("anthropic", "claude-sonnet-4-5"): (3.00, 15.00),
    ("openai", "gpt-4o-mini"): (0.15, 0.60),
    ("gemini", "gemini-2.0-flash"): (0.10, 0.40),
    ("gemini", "gemini-flash-latest"): (0.30, 2.50),
    ("gemini", "gemini-flash-lite-latest"): (0.10, 0.40),
    ("gemini", "gemini-2.5-flash"): (0.30, 2.50),
    ("gemini", "gemini-2.5-pro"): (1.25, 10.00),
}

# Which of our triage buckets are defensible for a given CFPB Product value.
# Several CFPB products map to more than one reasonable bucket, so agreement is
# scored against a set rather than a single label.
PRODUCT_TO_CATEGORIES: dict[str, set[str]] = {
    "credit reporting": {DisputeCategory.CREDIT_REPORTING.value},
    "credit reporting or other personal consumer reports": {
        DisputeCategory.CREDIT_REPORTING.value
    },
    "debt collection": {
        DisputeCategory.DEBT_COLLECTION.value,
        DisputeCategory.CREDIT_REPORTING.value,
    },
    "mortgage": {DisputeCategory.LOAN_SERVICING.value, DisputeCategory.FEES_AND_CHARGES.value},
    "student loan": {DisputeCategory.LOAN_SERVICING.value},
    "vehicle loan or lease": {DisputeCategory.LOAN_SERVICING.value},
    "payday loan, title loan, or personal loan": {DisputeCategory.LOAN_SERVICING.value},
    "credit card": {
        DisputeCategory.BILLING_ERROR.value,
        DisputeCategory.UNAUTHORISED_TRANSACTION.value,
        DisputeCategory.FEES_AND_CHARGES.value,
    },
    "credit card or prepaid card": {
        DisputeCategory.BILLING_ERROR.value,
        DisputeCategory.UNAUTHORISED_TRANSACTION.value,
        DisputeCategory.FEES_AND_CHARGES.value,
    },
    "checking or savings account": {
        DisputeCategory.ACCOUNT_ACCESS.value,
        DisputeCategory.FEES_AND_CHARGES.value,
        DisputeCategory.UNAUTHORISED_TRANSACTION.value,
    },
    "bank account or service": {
        DisputeCategory.ACCOUNT_ACCESS.value,
        DisputeCategory.FEES_AND_CHARGES.value,
    },
    "money transfer, virtual currency, or money service": {
        DisputeCategory.UNAUTHORISED_TRANSACTION.value,
        DisputeCategory.ACCOUNT_ACCESS.value,
    },
}


@dataclass
class BenchmarkReport:
    n_cases: int
    provider: str
    model: str

    n_ok: int = 0
    failure_counts: Counter = field(default_factory=Counter)
    repaired: int = 0

    latencies: list[float] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    n_scored: int = 0
    n_agreed: int = 0
    category_dist: Counter = field(default_factory=Counter)
    flagged_for_review: int = 0

    # ---- reliability -----------------------------------------------------
    @property
    def success_rate(self) -> float:
        return self.n_ok / self.n_cases if self.n_cases else 0.0

    # ---- speed and cost --------------------------------------------------
    @property
    def mean_latency(self) -> float:
        return statistics.mean(self.latencies) if self.latencies else 0.0

    @property
    def p95_latency(self) -> float:
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        return ordered[min(int(0.95 * len(ordered)), len(ordered) - 1)]

    @property
    def cost_per_1k_cases(self) -> Optional[float]:
        price = PRICING.get((self.provider, self.model))
        if not price or not self.n_cases:
            return None
        in_rate, out_rate = price
        cost = (self.input_tokens / 1e6) * in_rate + (self.output_tokens / 1e6) * out_rate
        return (cost / self.n_cases) * 1000

    # ---- quality ---------------------------------------------------------
    @property
    def agreement_rate(self) -> Optional[float]:
        return self.n_agreed / self.n_scored if self.n_scored else None

    # ---- impact ----------------------------------------------------------
    @property
    def seconds_saved_per_case(self) -> float:
        # An analyst still reads the summary and confirms, so the tool removes
        # most of the triage cost, not all of it. 70% is the assumption.
        return max(0.0, MANUAL_SECONDS_PER_CASE * 0.7 - self.mean_latency)

    @property
    def hours_saved_per_1k_cases(self) -> float:
        return self.seconds_saved_per_case * 1000 / 3600


def evaluate(results: list[TriagedCase]) -> BenchmarkReport:
    if not results:
        raise ValueError("no results to evaluate")

    rep = BenchmarkReport(
        n_cases=len(results),
        provider=results[0].provider,
        model=results[0].model,
    )

    for r in results:
        rep.latencies.append(r.latency_s)
        rep.input_tokens += r.input_tokens or 0
        rep.output_tokens += r.output_tokens or 0
        if r.attempts > 1:
            rep.repaired += 1

        if not r.ok:
            rep.failure_counts[r.failure_mode.value] += 1
            continue

        rep.n_ok += 1
        assert r.result is not None
        rep.category_dist[r.result.category.value] += 1
        if r.result.requires_human_review:
            rep.flagged_for_review += 1

        allowed = PRODUCT_TO_CATEGORIES.get(r.case.true_product.strip().lower())
        if allowed:
            rep.n_scored += 1
            if r.result.category.value in allowed:
                rep.n_agreed += 1

    if not rep.failure_counts:
        rep.failure_counts[FailureMode.NONE.value] = 0
    return rep


def format_report(rep: BenchmarkReport) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 62)
    add(f"  Dispute triage benchmark: {rep.provider} / {rep.model}")
    add("=" * 62)
    add("")
    add(f"  Cases                     {rep.n_cases}")
    add("")
    add("  RELIABILITY")
    add(f"    Valid structured output {rep.n_ok}/{rep.n_cases}  ({rep.success_rate:.1%})")
    add(f"    Needed a repair round   {rep.repaired}")
    if sum(rep.failure_counts.values()):
        add("    Failure modes:")
        for mode, count in rep.failure_counts.most_common():
            if count:
                add(f"      {mode:<22} {count}")
    add("")
    add("  SPEED AND COST")
    add(f"    Mean latency            {rep.mean_latency:0.2f}s per case")
    add(f"    p95 latency             {rep.p95_latency:0.2f}s")
    if rep.input_tokens or rep.output_tokens:
        add(f"    Tokens                  {rep.input_tokens} in / {rep.output_tokens} out")
    cost = rep.cost_per_1k_cases
    if cost is not None:
        add(f"    Cost per 1,000 cases    ${cost:0.2f}")
    add("")
    add("  QUALITY")
    ag = rep.agreement_rate
    if ag is not None:
        add(f"    Agreement with CFPB     {rep.n_agreed}/{rep.n_scored}  ({ag:.1%})")
        add("      (model category vs the regulator's own product label)")
    else:
        add("    Agreement with CFPB     not scored")
    add(f"    Flagged for human review {rep.flagged_for_review}/{rep.n_ok}")
    if rep.category_dist:
        add("    Category distribution:")
        for cat, count in rep.category_dist.most_common():
            add(f"      {cat:<26} {count}")
    add("")
    add("  IMPACT")
    add(f"    Manual baseline         {MANUAL_SECONDS_PER_CASE:0.0f}s per case (assumed)")
    add(f"    Saved per case          {rep.seconds_saved_per_case:0.0f}s")
    add(f"    Saved per 1,000 cases   {rep.hours_saved_per_1k_cases:0.1f} analyst hours")
    add("")
    add("=" * 62)
    return "\n".join(lines)
