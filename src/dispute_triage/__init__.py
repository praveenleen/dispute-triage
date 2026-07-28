"""Dispute triage: LLM-assisted case triage for high-volume operations teams."""

from .ingest import Case, fetch_cases
from .llm import get_provider
from .metrics import BenchmarkReport, evaluate, format_report
from .schema import DisputeCategory, TriageResult, Urgency
from .triage import FailureMode, TriagedCase, triage_batch, triage_case

__version__ = "1.0.0"

__all__ = [
    "Case",
    "fetch_cases",
    "get_provider",
    "BenchmarkReport",
    "evaluate",
    "format_report",
    "DisputeCategory",
    "TriageResult",
    "Urgency",
    "FailureMode",
    "TriagedCase",
    "triage_batch",
    "triage_case",
]
