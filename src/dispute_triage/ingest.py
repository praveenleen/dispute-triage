"""Load real consumer dispute cases.

Source is the CFPB Consumer Complaint Database, the US regulator's public record
of complaints against financial firms. Roughly 1.7m cases carry a free-text
consumer narrative, which is the messy input this pipeline exists to handle.

Cases are read through the Hugging Face datasets-server mirror because the
CFPB's own endpoint sits behind bot protection. Results are cached to disk so
repeat runs and the UI do not re-fetch.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import requests

DATASET = "BEE-spoke-data/consumer-finance-complaints"
CONFIG = "has-text"
SPLIT = "train"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
MAX_PAGE = 100  # datasets-server caps a single request at 100 rows

CACHE_DIR = Path(os.environ.get("DISPUTE_TRIAGE_CACHE", Path.home() / ".cache" / "dispute-triage"))


@dataclass
class Case:
    """One dispute, trimmed to the fields triage actually needs."""

    case_id: str
    date_received: str
    narrative: str
    company: str
    state: str
    submitted_via: str
    # Ground truth from the regulator, held back from the model and used only
    # to score its output.
    true_product: str
    true_issue: str
    true_company_response: str

    @property
    def narrative_words(self) -> int:
        return len(self.narrative.split())


def _cache_path(n: int, offset: int, seed: int) -> Path:
    return CACHE_DIR / f"cases_n{n}_o{offset}_s{seed}.json"


def fetch_cases(
    n: int = 50,
    offset: int = 0,
    seed: int = 7,
    min_words: int = 40,
    use_cache: bool = True,
) -> list[Case]:
    """Fetch `n` cases that have a substantial narrative.

    `min_words` filters out one-line complaints, which are trivial to summarise
    and would flatter the benchmark.
    """

    cache = _cache_path(n, offset, seed)
    if use_cache and cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return [Case(**r) for r in raw]

    collected: list[Case] = []
    cursor = offset
    # Over-fetch because the min_words filter discards a good share of rows.
    while len(collected) < n and cursor < offset + 40 * max(n, 1):
        page = _fetch_page(cursor, MAX_PAGE)
        if not page:
            break
        for row in page:
            case = _row_to_case(row)
            if case and case.narrative_words >= min_words:
                collected.append(case)
                if len(collected) >= n:
                    break
        cursor += MAX_PAGE

    random.Random(seed).shuffle(collected)
    collected = collected[:n]

    if use_cache and collected:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps([asdict(c) for c in collected], indent=2), encoding="utf-8"
        )
    return collected


def _fetch_page(offset: int, length: int) -> list[dict]:
    r = requests.get(
        ROWS_URL,
        params={
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "offset": offset,
            "length": min(length, MAX_PAGE),
        },
        headers={"User-Agent": "dispute-triage/1.0", "Accept": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    return [item["row"] for item in r.json().get("rows", [])]


def _row_to_case(row: dict) -> Optional[Case]:
    narrative = (row.get("Consumer complaint narrative") or "").strip()
    if not narrative:
        return None
    return Case(
        case_id=str(row.get("Complaint ID") or ""),
        date_received=str(row.get("Date received") or ""),
        narrative=narrative,
        company=str(row.get("Company") or ""),
        state=str(row.get("State") or ""),
        submitted_via=str(row.get("Submitted via") or ""),
        true_product=str(row.get("Product") or ""),
        true_issue=str(row.get("Issue") or ""),
        true_company_response=str(row.get("Company response to consumer") or ""),
    )


def iter_cases(**kwargs) -> Iterator[Case]:
    yield from fetch_cases(**kwargs)
