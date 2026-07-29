"""Pluggable LLM backends.

Five providers behind one interface: Anthropic, Google Gemini, OpenAI, a local
Ollama server, and a deterministic stub. The stub exists so the pipeline, the
validation logic, the UI and the test suite all run with zero credentials, which
keeps CI honest and lets someone clone the repo and see it work before deciding
to spend money.

`ThrottledProvider` wraps any of them with a request interval and 429 backoff,
because free tiers cap requests per minute and the resulting failure looks far
more alarming than it is.

The stub is not a model and is never presented as one. Every headline number in
the README comes from a real backend.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_s: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    raw: dict = field(default_factory=dict)


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        ...


# --------------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------------- #
class AnthropicProvider:
    """Claude. Not the backend behind the published numbers (see README) but
    the one to reach for when quality matters more than free-tier quota."""

    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-5", api_key: Optional[str] = None):
        import anthropic  # imported lazily so the package stays optional

        self.model = model
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ["ANTHROPIC_API_KEY"]
        )

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            temperature=0,  # deterministic extraction, not creative writing
            messages=[{"role": "user", "content": user}],
        )
        dt = time.perf_counter() - t0
        return LLMResponse(
            text="".join(b.text for b in msg.content if b.type == "text"),
            provider=self.name,
            model=self.model,
            latency_s=dt,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
        )


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        r = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        dt = time.perf_counter() - t0
        return LLMResponse(
            text=r.choices[0].message.content or "",
            provider=self.name,
            model=self.model,
            latency_s=dt,
            input_tokens=r.usage.prompt_tokens if r.usage else None,
            output_tokens=r.usage.completion_tokens if r.usage else None,
        )


# --------------------------------------------------------------------------- #
# Google Gemini
# --------------------------------------------------------------------------- #
class GeminiProvider:
    """Gemini via Google's SDK.

    Worth noting for the benchmark: Gemini exposes a native JSON mode
    (`response_mime_type`), which constrains decoding rather than merely asking
    the model nicely. That measurably shifts the failure distribution away from
    MALFORMED_JSON and towards SCHEMA_VIOLATION, because you stop getting prose
    and fenced replies and start getting well-formed JSON with the occasional
    wrong field. Set `json_mode=False` to compare against plain prompting.
    """

    name = "gemini"

    # Reasoning models spend output budget on private thinking tokens before
    # emitting a single visible character. A max_tokens that is comfortable for
    # a non-reasoning model silently yields an empty reply here, which surfaces
    # as EMPTY_RESPONSE and sends you hunting for a prompt bug that is not
    # there. Floor the budget so the visible answer always has room.
    MIN_OUTPUT_TOKENS = 2048

    def __init__(
        self,
        model: str = "gemini-flash-latest",
        api_key: Optional[str] = None,
        json_mode: bool = True,
    ):
        from google import genai  # imported lazily

        self.model = model
        self._json_mode = json_mode
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("set GEMINI_API_KEY (or GOOGLE_API_KEY)")
        self._client = genai.Client(api_key=key)

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        from google.genai import types

        cfg: dict = {
            "system_instruction": system,
            "temperature": 0,
            "max_output_tokens": max(max_tokens, self.MIN_OUTPUT_TOKENS),
        }
        if self._json_mode:
            cfg["response_mime_type"] = "application/json"

        t0 = time.perf_counter()
        resp = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(**cfg),
        )
        dt = time.perf_counter() - t0

        usage = getattr(resp, "usage_metadata", None)
        visible = getattr(usage, "candidates_token_count", None) if usage else None
        thoughts = getattr(usage, "thoughts_token_count", None) if usage else None
        # Thinking tokens are billed as output, so cost is understated if they
        # are ignored. Count them.
        output_total = (visible or 0) + (thoughts or 0) if usage else None

        return LLMResponse(
            text=resp.text or "",
            provider=self.name,
            model=self.model,
            latency_s=dt,
            input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
            output_tokens=output_total,
            raw={"visible_tokens": visible, "thinking_tokens": thoughts},
        )


# --------------------------------------------------------------------------- #
# Ollama (local, free, no key)
# --------------------------------------------------------------------------- #
class OllamaProvider:
    """Local models via an Ollama server on 127.0.0.1:11434."""

    name = "ollama"

    def __init__(self, model: str = "llama3.1:8b", host: str = "http://127.0.0.1:11434"):
        self.model = model
        self._host = host.rstrip("/")

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        import requests

        t0 = time.perf_counter()
        r = requests.post(
            f"{self._host}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",  # Ollama's native JSON mode
                "options": {"temperature": 0, "num_predict": max_tokens},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=180,
        )
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=data["message"]["content"],
            provider=self.name,
            model=self.model,
            latency_s=time.perf_counter() - t0,
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )


# --------------------------------------------------------------------------- #
# Deterministic stub
# --------------------------------------------------------------------------- #
_KEYWORDS: list[tuple[str, str]] = [
    (r"unauthori[sz]ed|fraudulent charge|didn'?t make this|stolen card", "unauthorised_transaction"),
    (r"credit report|experian|equifax|transunion|inaccurate information", "credit_reporting"),
    (r"debt collector|collection agency|harass", "debt_collection"),
    (r"locked out|can'?t access|log ?in|frozen account", "account_access"),
    (r"mortgage|loan servic|escrow|forbearance", "loan_servicing"),
    (r"overdraft|late fee|interest charge|fee", "fees_and_charges"),
    (r"double charged|billed twice|billing error|wrong amount", "billing_error"),
]


class StubProvider:
    """Rule-based stand-in so the repo runs with no credentials.

    It returns correctly shaped JSON via keyword matching. It is a fixture for
    tests and offline demos, not a model, and its accuracy is reported
    separately in the benchmark so it can never be mistaken for a real result.
    """

    name = "stub"
    model = "rule-based-stub"

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        text = user.lower()

        category = "other"
        for pattern, label in _KEYWORDS:
            if re.search(pattern, text):
                category = label
                break

        amount = None
        m = re.search(r"\$\s?([\d,]+(?:\.\d{2})?)", user)
        if m:
            try:
                amount = float(m.group(1).replace(",", ""))
            except ValueError:
                amount = None

        urgency = "high" if category == "unauthorised_transaction" else "medium"
        if amount and amount > 5000:
            urgency = "high"

        narrative = user.strip().replace("\n", " ")
        snippet = re.sub(r"\s+", " ", narrative)[-600:]
        summary = f"Consumer reports an issue categorised as {category.replace('_', ' ')}. {snippet[:200]}"

        payload = {
            "category": category,
            "urgency": urgency,
            "summary": summary[:400],
            "monetary_amount": amount,
            "alleged_issue": category.replace("_", " "),
            "consumer_requested_remedy": None,
            "requires_human_review": urgency == "high",
            "confidence": 0.35,  # deliberately low: this is not a model
        }
        return LLMResponse(
            text=json.dumps(payload),
            provider=self.name,
            model=self.model,
            latency_s=time.perf_counter() - t0,
        )


# --------------------------------------------------------------------------- #
# Rate limiting
# --------------------------------------------------------------------------- #
_RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "quota", "too many requests")


def looks_like_rate_limit(err: Exception) -> bool:
    s = str(err).lower()
    return any(m in s for m in _RATE_LIMIT_MARKERS)


class ThrottledProvider:
    """Wraps any provider with a minimum request interval and 429 backoff.

    Free tiers cap requests per minute, and the naive failure is ugly: the first
    dozen cases succeed, then every remaining one fails instantly and the run
    looks like a catastrophic model failure when it is really a quota ceiling.
    Anything processing a real queue needs this, so it lives in the library
    rather than in the benchmark script.
    """

    def __init__(
        self,
        inner: LLMProvider,
        min_interval_s: float = 0.0,
        max_retries: int = 5,
        base_backoff_s: float = 4.0,
    ):
        self._inner = inner
        self._min_interval = min_interval_s
        self._max_retries = max_retries
        self._base_backoff = base_backoff_s
        self._last_call = 0.0
        self.rate_limit_waits = 0

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def model(self) -> str:
        return self._inner.model

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> LLMResponse:
        last_err: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            gap = time.monotonic() - self._last_call
            if self._min_interval and gap < self._min_interval:
                time.sleep(self._min_interval - gap)

            try:
                self._last_call = time.monotonic()
                return self._inner.complete(system, user, max_tokens)
            except Exception as e:  # noqa: BLE001
                if not looks_like_rate_limit(e) or attempt == self._max_retries:
                    raise
                last_err = e
                self.rate_limit_waits += 1
                # Exponential backoff. Quota windows are per minute, so the
                # wait needs to be seconds, not milliseconds.
                time.sleep(self._base_backoff * (2**attempt))

        assert last_err is not None
        raise last_err


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def get_provider(name: str = "auto", model: Optional[str] = None) -> LLMProvider:
    """Return a provider. `auto` picks the best backend actually available."""

    if name == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            name = "anthropic"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            name = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            name = "openai"
        elif _ollama_alive():
            name = "ollama"
        else:
            name = "stub"

    if name == "anthropic":
        return AnthropicProvider(model=model or "claude-sonnet-4-5")
    if name == "gemini":
        return GeminiProvider(model=model or "gemini-flash-latest")
    if name == "openai":
        return OpenAIProvider(model=model or "gpt-4o-mini")
    if name == "ollama":
        return OllamaProvider(model=model or "llama3.1:8b")
    if name == "stub":
        return StubProvider()
    raise ValueError(f"unknown provider: {name}")


def _ollama_alive(host: str = "http://127.0.0.1:11434") -> bool:
    try:
        import requests

        return requests.get(f"{host}/api/tags", timeout=1.5).ok
    except Exception:
        return False
