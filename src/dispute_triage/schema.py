"""Structured output contract for triaged disputes.

The whole point of this module is that an LLM's reply is untrusted text until it
survives validation here. Every field has an explicit type and a closed set of
allowed values where one exists, so a malformed or hallucinated response fails
loudly instead of quietly poisoning the queue.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DisputeCategory(str, Enum):
    """Closed set of triage buckets.

    Deliberately small. A model asked to pick from eight options is far more
    reliable than one asked to invent a label, and a closed set means an
    unexpected value is a detectable error rather than a silent new category.
    """

    UNAUTHORISED_TRANSACTION = "unauthorised_transaction"
    BILLING_ERROR = "billing_error"
    CREDIT_REPORTING = "credit_reporting"
    DEBT_COLLECTION = "debt_collection"
    ACCOUNT_ACCESS = "account_access"
    LOAN_SERVICING = "loan_servicing"
    FEES_AND_CHARGES = "fees_and_charges"
    OTHER = "other"


class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TriageResult(BaseModel):
    """What the model must return for a single case."""

    model_config = {"extra": "forbid"}  # reject hallucinated extra fields

    category: DisputeCategory
    urgency: Urgency
    summary: str = Field(
        ...,
        min_length=10,
        max_length=400,
        description="Two lines an analyst can scan before opening the case.",
    )
    monetary_amount: Optional[float] = Field(
        None, description="Disputed amount in USD if one is stated, else null."
    )
    alleged_issue: str = Field(..., min_length=3, max_length=200)
    consumer_requested_remedy: Optional[str] = Field(None, max_length=200)
    requires_human_review: bool = Field(
        ...,
        description="True when the case is ambiguous, high value, or alleges fraud.",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("monetary_amount")
    @classmethod
    def _sane_amount(cls, v: Optional[float]) -> Optional[float]:
        # Models occasionally return a year, a ZIP code, or a phone number here.
        if v is None:
            return v
        if v < 0 or v > 10_000_000:
            raise ValueError(f"implausible monetary_amount: {v}")
        return round(v, 2)

    @field_validator("summary", "alleged_issue")
    @classmethod
    def _no_placeholder_text(cls, v: str) -> str:
        # Guards against the model echoing the instructions back at us.
        lowered = v.strip().lower()
        for bad in ("n/a", "not specified", "unknown", "todo", "lorem ipsum"):
            if lowered == bad:
                raise ValueError(f"placeholder text in field: {v!r}")
        return v.strip()


# JSON Schema handed to the model. Generated from the model itself so the prompt
# and the validator can never drift apart.
TRIAGE_JSON_SCHEMA = TriageResult.model_json_schema()
