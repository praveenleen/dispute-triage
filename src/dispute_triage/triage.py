"""The triage pipeline.

A model's reply is a string. Turning that string into a record you are willing
to put in front of an analyst is the actual engineering problem, and it is where
most naive LLM integrations quietly fall over.

This module handles the six ways structured output fails in practice, records
which one occurred, and retries once with the validation error fed back to the
model. Failures are counted rather than swallowed, because the failure rate is
a number you need before you can trust the tool.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import ValidationError

from .ingest import Case
from .llm import LLMProvider, LLMResponse
from .schema import TRIAGE_JSON_SCHEMA, TriageResult


class FailureMode(str, Enum):
    """Observed failure taxonomy. Each one needs a different fix."""

    NONE = "none"
    EMPTY_RESPONSE = "empty_response"          # model returned nothing
    NO_JSON_FOUND = "no_json_found"            # prose, refusal, or an apology
    MALFORMED_JSON = "malformed_json"          # truncation, trailing commas, unescaped quotes
    SCHEMA_VIOLATION = "schema_violation"      # wrong types, missing or invented fields
    IMPLAUSIBLE_VALUE = "implausible_value"    # parsed and typed, but nonsense
    PROVIDER_ERROR = "provider_error"          # network, rate limit, auth


SYSTEM_PROMPT = """You are a dispute triage assistant for a payments operations team.

You read a consumer's complaint narrative and return a single JSON object that an \
analyst uses to decide what to pick up first.

Rules:
- Return ONLY the JSON object. No prose, no markdown fences, no explanation.
- Every field in the schema is required. Use null only where the schema allows it.
- Never invent a monetary amount. If no amount is stated, return null.
- `summary` is at most two sentences, written for a colleague who has not read the case.
- Set `requires_human_review` to true when the case alleges fraud, is ambiguous, \
or states an amount over 1000.
- `confidence` reflects how clearly the narrative supports your category choice.

JSON Schema you must satisfy:
{schema}"""

USER_TEMPLATE = """Complaint ID: {case_id}
Submitted via: {submitted_via}
Company: {company}

Consumer narrative:
\"\"\"
{narrative}
\"\"\""""

REPAIR_TEMPLATE = """Your previous reply could not be used.

Error: {error}

Your previous reply was:
{previous}

Return a corrected JSON object that satisfies the schema. Return ONLY the JSON."""


@dataclass
class TriagedCase:
    """A case plus the model's validated verdict and what it cost to get it."""

    case: Case
    result: Optional[TriageResult]
    failure_mode: FailureMode = FailureMode.NONE
    error_detail: str = ""
    attempts: int = 1
    latency_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    provider: str = ""
    model: str = ""
    raw_responses: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def extract_json(text: str) -> tuple[Optional[dict], FailureMode, str]:
    """Pull a JSON object out of a model reply.

    Models wrap JSON in markdown fences, prepend "Here is the JSON:", or emit a
    trailing comma. Handling that here is cheaper than a retry, so we try the
    forgiving parse first and only escalate to a repair round trip if it fails.
    """

    if not text or not text.strip():
        return None, FailureMode.EMPTY_RESPONSE, "model returned empty text"

    candidate = text.strip()

    fenced = _FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    # Take the outermost braced span, dropping any preamble or sign-off.
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1:
        return None, FailureMode.NO_JSON_FOUND, f"no JSON object in reply: {text[:120]!r}"
    if end <= start:
        # Opening brace but no closing one: the reply was cut off mid-object,
        # almost always because it hit the max_tokens ceiling. Distinct from
        # "the model replied with prose", and it needs a different fix.
        return (
            None,
            FailureMode.MALFORMED_JSON,
            f"truncated JSON: object never closed ({len(candidate)} chars)",
        )
    candidate = candidate[start : end + 1]

    try:
        return json.loads(candidate), FailureMode.NONE, ""
    except json.JSONDecodeError as e:
        repaired = re.sub(r",(\s*[}\]])", r"\1", candidate)  # trailing commas
        try:
            return json.loads(repaired), FailureMode.NONE, ""
        except json.JSONDecodeError:
            return None, FailureMode.MALFORMED_JSON, f"{e.msg} at pos {e.pos}"


def _classify_validation_error(e: ValidationError) -> tuple[FailureMode, str]:
    detail = "; ".join(
        f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:4]
    )
    if any("implausible" in err["msg"] or "placeholder" in err["msg"] for err in e.errors()):
        return FailureMode.IMPLAUSIBLE_VALUE, detail
    return FailureMode.SCHEMA_VIOLATION, detail


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def triage_case(
    case: Case,
    provider: LLMProvider,
    max_repair_attempts: int = 1,
) -> TriagedCase:
    """Triage one case, repairing once if the first reply does not validate."""

    system = SYSTEM_PROMPT.format(schema=json.dumps(TRIAGE_JSON_SCHEMA, indent=2))
    user = USER_TEMPLATE.format(
        case_id=case.case_id,
        submitted_via=case.submitted_via,
        company=case.company,
        narrative=case.narrative[:6000],  # guard against pathological lengths
    )

    out = TriagedCase(case=case, result=None, provider=provider.name, model=provider.model)
    total_latency = 0.0

    for attempt in range(max_repair_attempts + 1):
        out.attempts = attempt + 1
        try:
            resp: LLMResponse = provider.complete(system, user)
        except Exception as e:  # noqa: BLE001 - provider errors are data here
            out.failure_mode = FailureMode.PROVIDER_ERROR
            out.error_detail = f"{type(e).__name__}: {e}"
            out.latency_s = total_latency
            return out

        total_latency += resp.latency_s
        out.raw_responses.append(resp.text)
        out.input_tokens = (out.input_tokens or 0) + (resp.input_tokens or 0)
        out.output_tokens = (out.output_tokens or 0) + (resp.output_tokens or 0)

        payload, mode, detail = extract_json(resp.text)
        if payload is not None:
            try:
                out.result = TriageResult.model_validate(payload)
                out.failure_mode = FailureMode.NONE
                out.error_detail = ""
                out.latency_s = total_latency
                return out
            except ValidationError as e:
                mode, detail = _classify_validation_error(e)

        out.failure_mode = mode
        out.error_detail = detail

        if attempt < max_repair_attempts:
            # Feed the exact error back. Models correct reliably when told
            # precisely what was wrong, and vaguely when told "try again".
            user = REPAIR_TEMPLATE.format(error=detail, previous=resp.text[:1500])

    out.latency_s = total_latency
    return out


def triage_batch(
    cases: list[Case],
    provider: LLMProvider,
    max_repair_attempts: int = 1,
    progress: bool = True,
) -> list[TriagedCase]:
    results: list[TriagedCase] = []
    t0 = time.perf_counter()
    for i, case in enumerate(cases, 1):
        results.append(triage_case(case, provider, max_repair_attempts))
        if progress:
            ok = sum(1 for r in results if r.ok)
            print(
                f"  [{i}/{len(cases)}] ok={ok} "
                f"elapsed={time.perf_counter() - t0:0.1f}s",
                end="\r",
                flush=True,
            )
    if progress:
        print()
    return results
