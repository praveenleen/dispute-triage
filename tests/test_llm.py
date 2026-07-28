"""Tests for provider selection and rate-limit handling."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dispute_triage.llm import (  # noqa: E402
    LLMResponse,
    StubProvider,
    ThrottledProvider,
    get_provider,
    looks_like_rate_limit,
)


class FlakyProvider:
    """Fails with a rate-limit error `n_failures` times, then succeeds."""

    name = "flaky"
    model = "flaky"

    def __init__(self, n_failures: int, exc: Exception | None = None):
        self.n_failures = n_failures
        self.calls = 0
        self.exc = exc or RuntimeError(
            "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: requests"
        )

    def complete(self, system, user, max_tokens=1024):
        self.calls += 1
        if self.calls <= self.n_failures:
            raise self.exc
        return LLMResponse(text="{}", provider=self.name, model=self.model, latency_s=0.0)


# --------------------------------------------------------------------------- #
# Rate-limit detection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "message",
    [
        "429 RESOURCE_EXHAUSTED. Quota exceeded",
        "Rate limit reached for requests",
        "Too Many Requests",
        "quota exceeded for metric generate_content_free_tier_requests",
    ],
)
def test_detects_rate_limit_errors(message):
    assert looks_like_rate_limit(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    ["401 Unauthorized", "connection reset by peer", "model not found"],
)
def test_does_not_misclassify_other_errors(message):
    assert not looks_like_rate_limit(RuntimeError(message))


# --------------------------------------------------------------------------- #
# Backoff behaviour
# --------------------------------------------------------------------------- #
def test_retries_until_success():
    inner = FlakyProvider(n_failures=2)
    p = ThrottledProvider(inner, base_backoff_s=0)  # no real sleeping in tests
    resp = p.complete("sys", "user")
    assert resp.text == "{}"
    assert inner.calls == 3
    assert p.rate_limit_waits == 2


def test_gives_up_after_max_retries():
    inner = FlakyProvider(n_failures=99)
    p = ThrottledProvider(inner, max_retries=3, base_backoff_s=0)
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        p.complete("sys", "user")
    assert inner.calls == 4  # initial attempt plus 3 retries


def test_non_rate_limit_errors_are_not_retried():
    """An auth failure must surface immediately, not burn five backoffs."""
    inner = FlakyProvider(n_failures=99, exc=PermissionError("401 Unauthorized"))
    p = ThrottledProvider(inner, max_retries=5, base_backoff_s=0)
    with pytest.raises(PermissionError):
        p.complete("sys", "user")
    assert inner.calls == 1


def test_min_interval_spaces_requests():
    p = ThrottledProvider(StubProvider(), min_interval_s=0.15)
    t0 = time.monotonic()
    for _ in range(3):
        p.complete("sys", "user")
    # Two gaps between three calls.
    assert time.monotonic() - t0 >= 0.25


def test_throttle_is_transparent_about_identity():
    """Wrapping must not change how the run is labelled in the report."""
    p = ThrottledProvider(StubProvider())
    assert p.name == "stub"
    assert p.model == "rule-based-stub"


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def test_auto_falls_back_to_stub_without_credentials(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("dispute_triage.llm._ollama_alive", lambda *a, **k: False)
    assert get_provider("auto").name == "stub"


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider("no-such-backend")
