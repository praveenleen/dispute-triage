"""The validator is the safety barrier, so its rejections are worth testing."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dispute_triage.schema import DisputeCategory, TriageResult, Urgency  # noqa: E402


def _valid_payload(**overrides):
    payload = {
        "category": "billing_error",
        "urgency": "medium",
        "summary": "Consumer was charged twice for a single subscription renewal.",
        "monetary_amount": 49.99,
        "alleged_issue": "duplicate charge",
        "consumer_requested_remedy": "refund of the second charge",
        "requires_human_review": False,
        "confidence": 0.82,
    }
    payload.update(overrides)
    return payload


def test_accepts_well_formed_payload():
    r = TriageResult.model_validate(_valid_payload())
    assert r.category is DisputeCategory.BILLING_ERROR
    assert r.urgency is Urgency.MEDIUM
    assert r.monetary_amount == 49.99


def test_rejects_invented_category():
    """A model that invents a label must fail rather than create a new bucket."""
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(category="crypto_rug_pull"))


def test_rejects_extra_fields():
    """extra='forbid' catches hallucinated keys."""
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(analyst_note="looks fine to me"))


def test_rejects_missing_required_field():
    payload = _valid_payload()
    del payload["confidence"]
    with pytest.raises(ValidationError):
        TriageResult.model_validate(payload)


@pytest.mark.parametrize("bad", [-5.0, 99_000_000.0])
def test_rejects_implausible_amount(bad):
    """Models sometimes put a year or a ZIP code in the amount field."""
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(monetary_amount=bad))


def test_allows_null_amount():
    r = TriageResult.model_validate(_valid_payload(monetary_amount=None))
    assert r.monetary_amount is None


@pytest.mark.parametrize("bad", ["N/A", "unknown", "not specified"])
def test_rejects_placeholder_text(bad):
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(alleged_issue=bad))


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_rejects_out_of_range_confidence(bad):
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(confidence=bad))


def test_rejects_truncated_summary():
    with pytest.raises(ValidationError):
        TriageResult.model_validate(_valid_payload(summary="too short"))
