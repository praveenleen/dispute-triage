"""Tests for JSON extraction, failure classification and the repair loop.

These reproduce the specific ways real models break the contract: markdown
fences, chatty preambles, trailing commas, truncation, wrong types and invented
fields. Each has a named failure mode because each needs a different fix.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dispute_triage.ingest import Case  # noqa: E402
from dispute_triage.llm import LLMResponse, StubProvider  # noqa: E402
from dispute_triage.triage import (  # noqa: E402
    FailureMode,
    extract_json,
    triage_case,
)

VALID_JSON = """{
  "category": "billing_error",
  "urgency": "medium",
  "summary": "Consumer was billed twice for one order and wants the duplicate refunded.",
  "monetary_amount": 49.99,
  "alleged_issue": "duplicate charge",
  "consumer_requested_remedy": "refund",
  "requires_human_review": false,
  "confidence": 0.8
}"""


# --------------------------------------------------------------------------- #
# extract_json
# --------------------------------------------------------------------------- #
def test_extracts_bare_json():
    payload, mode, _ = extract_json(VALID_JSON)
    assert mode is FailureMode.NONE
    assert payload["category"] == "billing_error"


def test_extracts_from_markdown_fence():
    payload, mode, _ = extract_json(f"```json\n{VALID_JSON}\n```")
    assert mode is FailureMode.NONE
    assert payload["urgency"] == "medium"


def test_extracts_despite_chatty_preamble():
    text = f"Sure! Here is the triage record you asked for:\n\n{VALID_JSON}\n\nHope that helps."
    payload, mode, _ = extract_json(text)
    assert mode is FailureMode.NONE
    assert payload["confidence"] == 0.8


def test_repairs_trailing_comma():
    """Trailing commas are common and cheaper to fix locally than to retry."""
    payload, mode, _ = extract_json('{"category": "other", "confidence": 0.5,}')
    assert mode is FailureMode.NONE
    assert payload["confidence"] == 0.5


def test_empty_response_is_classified():
    payload, mode, detail = extract_json("   ")
    assert payload is None
    assert mode is FailureMode.EMPTY_RESPONSE
    assert detail


def test_refusal_prose_is_classified():
    payload, mode, _ = extract_json("I'm sorry, I can't help with that request.")
    assert payload is None
    assert mode is FailureMode.NO_JSON_FOUND


def test_truncated_json_is_classified():
    payload, mode, _ = extract_json('{"category": "billing_error", "summary": "the con')
    assert payload is None
    assert mode is FailureMode.MALFORMED_JSON


# --------------------------------------------------------------------------- #
# Failure classification through the full pipeline
# --------------------------------------------------------------------------- #
class ScriptedProvider:
    """Returns canned replies in order, so failure paths are deterministic."""

    name = "scripted"
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system, user, max_tokens=1024):
        self.calls += 1
        text = self.replies.pop(0) if self.replies else ""
        return LLMResponse(text=text, provider=self.name, model=self.model, latency_s=0.0)


@pytest.fixture
def case():
    return Case(
        case_id="1",
        date_received="2024-01-01",
        narrative="I was charged $49.99 twice for the same order and nobody will help me.",
        company="Test Bank",
        state="CA",
        submitted_via="Web",
        true_product="Credit card",
        true_issue="Billing disputes",
        true_company_response="Closed with explanation",
    )


def test_schema_violation_is_detected(case):
    """Right shape, wrong types. Must not reach the analyst."""
    bad = '{"category": "billing_error", "urgency": "critical", "summary": "x", ' \
          '"monetary_amount": "forty nine", "alleged_issue": "dup", ' \
          '"requires_human_review": "yes", "confidence": 2}'
    out = triage_case(case, ScriptedProvider([bad, bad]), max_repair_attempts=1)
    assert not out.ok
    assert out.failure_mode is FailureMode.SCHEMA_VIOLATION


def test_repair_loop_recovers_from_first_bad_reply(case):
    """The realistic case: one bad reply, then a good one once told the error."""
    provider = ScriptedProvider(["Sorry, I cannot do that.", VALID_JSON])
    out = triage_case(case, provider, max_repair_attempts=1)
    assert out.ok
    assert out.attempts == 2
    assert out.failure_mode is FailureMode.NONE
    assert provider.calls == 2


def test_no_repair_attempts_means_single_call(case):
    provider = ScriptedProvider(["not json", VALID_JSON])
    out = triage_case(case, provider, max_repair_attempts=0)
    assert not out.ok
    assert provider.calls == 1


def test_provider_error_is_captured_not_raised(case):
    class Exploding:
        name, model = "boom", "boom"

        def complete(self, *a, **k):
            raise ConnectionError("rate limited")

    out = triage_case(case, Exploding(), max_repair_attempts=1)
    assert not out.ok
    assert out.failure_mode is FailureMode.PROVIDER_ERROR
    assert "rate limited" in out.error_detail


def test_stub_provider_produces_valid_result(case):
    """The offline fixture must satisfy the same contract as a real model."""
    out = triage_case(case, StubProvider(), max_repair_attempts=1)
    assert out.ok
    assert out.result.monetary_amount == 49.99
