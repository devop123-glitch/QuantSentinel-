"""LLM providers behind one interface (spec section 11).

    provider = get_provider()                      # chosen by LLM_PROVIDER in .env
    spec = provider.generate_structured(prompt, HypothesisSpec, node="formalize")
    text = provider.generate_text(prompt, node="explain")

The base class implements everything that is provider-independent:
- **Validation + repair loop**: structured output is parsed with Pydantic; on failure the
  validation error is appended to the prompt and the call is retried.
- **Caching** by hash of (model, prompt version, system, prompt, schema) — saves free-tier
  quota and makes re-runs reproducible.
- **Backoff with jitter** on transient errors (429/5xx/timeouts) and a minimum interval
  between calls (client-side rate limit).
- **Audit logging** of every call (run id, node, model, prompt version, input, output,
  latency) through a `CallLogger`.

Subclasses only implement `_chat`: one HTTP call returning the model's text. We call the
providers' REST APIs directly with httpx rather than through SDK wrappers: three tiny
adapters are easier to test and reason about than three SDK dependency trees.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from backend.core.config import Settings, get_settings
from backend.core.http import configure_tls

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

#: Set by the run manager in the worker thread so the audit log can attribute each call to a
#: run even though one provider instance is shared by concurrent runs.
current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_run_id", default=None
)


class LLMError(RuntimeError):
    """The provider could not produce a usable answer."""


class LLMTransientError(LLMError):
    """Rate limit, timeout or server error: worth retrying or falling back."""

    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s  # the server's own hint, when it sent one


class LLMQuotaError(LLMError):
    """A long-lived quota is used up (e.g. a free tier's requests per day).

    Deliberately NOT transient: the API will keep answering 429 for hours, so retrying with
    backoff only makes every run wait. The provider stops calling until ``retry_after_s``
    has passed and the caller falls back or shows the result without prose.
    """

    def __init__(self, message: str, retry_after_s: float):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class LLMValidationError(LLMError):
    """The model never produced output matching the schema."""


# ---------------------------------------------------------------- audit log + cache


@dataclass
class LLMCallRecord:
    run_id: str | None
    node: str
    provider: str
    model: str
    prompt_version: str
    input: dict[str, Any]
    output: str
    latency_ms: int
    cached: bool
    ok: bool


class CallLogger(Protocol):
    def log(self, record: LLMCallRecord) -> None: ...


@dataclass
class MemoryCallLogger:
    records: list[LLMCallRecord] = field(default_factory=list)

    def log(self, record: LLMCallRecord) -> None:
        self.records.append(record)


class LLMCache(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...


class DiskCache:
    """One small JSON file per response under data/cache/llm/."""

    def __init__(self, root: Path | None = None):
        self.root = root or get_settings().cache_dir / "llm"

    def get(self, key: str) -> str | None:
        p = self.root / f"{key}.json"
        if not p.exists():
            return None
        return str(json.loads(p.read_text(encoding="utf-8"))["output"])

    def set(self, key: str, value: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / f"{key}.json").write_text(json.dumps({"output": value}), encoding="utf-8")


class MemoryCache:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str) -> None:
        self.data[key] = value


# ---------------------------------------------------------------- base provider


class LLMProvider(ABC):
    name: str = "base"

    def __init__(
        self,
        model: str,
        *,
        cache: LLMCache | None = None,
        call_logger: CallLogger | None = None,
        max_transport_retries: int = 4,
        min_interval_s: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.cache = cache
        self.call_logger = call_logger
        self.max_transport_retries = max_transport_retries
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._last_call = 0.0
        self._lock = threading.Lock()
        # Circuit breaker for an exhausted quota: no network calls before this time.
        self._quota_until = 0.0
        self._quota_message = ""
        self.run_id: str | None = None  # set by the run manager for audit logging

    # ---- to implement
    @abstractmethod
    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        """One model call. Raise LLMTransientError for retryable failures."""

    # ---- public API
    def generate_text(
        self, prompt: str, *, system: str = "", node: str = "", prompt_version: str = ""
    ) -> str:
        return self._call(system, prompt, None, node, prompt_version)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str = "",
        node: str = "",
        prompt_version: str = "",
        max_repairs: int = 2,
    ) -> T:
        json_schema = schema.model_json_schema()
        current = prompt
        last_error = ""
        for attempt in range(max_repairs + 1):
            raw = self._call(system, current, json_schema, node, prompt_version)
            try:
                return schema.model_validate_json(_extract_json(raw))
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)
                log.warning(
                    "%s: invalid structured output (attempt %d): %s",
                    node or schema.__name__,
                    attempt + 1,
                    last_error[:300],
                )
                current = (
                    f"{prompt}\n\nYour previous answer was rejected:\n{raw[:2000]}\n\n"
                    f"Validation error:\n{last_error[:1500]}\n\n"
                    "Return ONLY a corrected JSON object that satisfies the schema."
                )
        raise LLMValidationError(
            f"{self.name}/{self.model}: no valid {schema.__name__} after "
            f"{max_repairs + 1} attempts: {last_error[:500]}"
        )

    # ---- internals
    def _cache_key(self, system: str, prompt: str, schema: dict[str, Any] | None, pv: str) -> str:
        blob = json.dumps([self.name, self.model, pv, system, prompt, schema], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _call(
        self, system: str, prompt: str, schema: dict[str, Any] | None, node: str, pv: str
    ) -> str:
        key = self._cache_key(system, prompt, schema, pv)
        started = time.perf_counter()
        cached = self.cache.get(key) if self.cache else None
        if cached is not None:
            self._log(node, pv, system, prompt, cached, started, cached=True, ok=True)
            return cached
        try:
            if time.monotonic() < self._quota_until:
                # Cached answers above are still served; only new calls are refused.
                raise LLMQuotaError(self._quota_message, self._quota_until - time.monotonic())
            out = self._chat_with_backoff(system, prompt, schema)
        except LLMError as exc:
            if isinstance(exc, LLMQuotaError) and time.monotonic() >= self._quota_until:
                self._quota_until = time.monotonic() + exc.retry_after_s
                self._quota_message = str(exc)
                log.error("%s/%s: %s", self.name, self.model, exc)
            self._log(node, pv, system, prompt, f"ERROR: {exc}", started, cached=False, ok=False)
            raise
        if self.cache:
            self.cache.set(key, out)
        self._log(node, pv, system, prompt, out, started, cached=False, ok=True)
        return out

    def _chat_with_backoff(self, system: str, prompt: str, schema: dict[str, Any] | None) -> str:
        delay = 1.0
        for attempt in range(self.max_transport_retries + 1):
            self._respect_min_interval()
            try:
                return self._chat(system, prompt, schema)
            except LLMTransientError as exc:
                if attempt == self.max_transport_retries:
                    raise
                # Full jitter: sleep U(0, delay) so concurrent runs do not retry in lockstep.
                # If the server said when to come back, wait at least that long.
                pause = max(random.uniform(0, delay), exc.retry_after_s or 0.0)
                log.warning("%s transient error (%s); retrying in %.1fs", self.name, exc, pause)
                self._sleep(pause)
                delay = min(delay * 2, 30.0)
        raise LLMError("unreachable")  # pragma: no cover

    def _respect_min_interval(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            wait = self._last_call + self.min_interval_s - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last_call = time.monotonic()

    def _log(
        self,
        node: str,
        pv: str,
        system: str,
        prompt: str,
        output: str,
        started: float,
        *,
        cached: bool,
        ok: bool,
    ) -> None:
        if self.call_logger is None:
            return
        try:
            self.call_logger.log(
                LLMCallRecord(
                    run_id=current_run_id.get() or self.run_id,
                    node=node,
                    provider=self.name,
                    model=self.model,
                    prompt_version=pv,
                    input={"system": system, "prompt": prompt},
                    output=output,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    cached=cached,
                    ok=ok,
                )
            )
        except Exception:  # audit logging must never break a run
            log.exception("failed to write LLM call log")


def _extract_json(raw: str) -> str:
    """Tolerate models that wrap JSON in prose or ``` fences: take the outermost object."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    return raw[start : end + 1]


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    # Cloud APIs are reached over HTTPS; trust the OS certificate store (see core/http.py).
    configure_tls()
    try:
        resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.ConnectError as exc:
        # Nothing is listening (e.g. Ollama is not running). Retrying with backoff would only
        # make every run wait; fail now so the caller can fall back or skip the prose.
        raise LLMError(f"cannot connect to {url}: {exc}") from exc
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise LLMTransientError(f"{type(exc).__name__}: {exc}") from exc
    if resp.status_code == 429:
        message, retry_after = _rate_limit_details(resp)
        if retry_after is not None and retry_after > MAX_RETRY_WAIT_S:
            raise LLMQuotaError(
                f"quota exhausted, retry in {retry_after / 3600:.1f} h: {message}", retry_after
            )
        raise LLMTransientError(f"HTTP 429: {message}", retry_after)
    if resp.status_code >= 500:
        raise LLMTransientError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    if resp.status_code >= 400:
        raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    data: dict[str, Any] = resp.json()
    return data


#: A 429 that asks us to wait longer than this is a used-up quota, not a rate limit.
MAX_RETRY_WAIT_S = 90.0


def _parse_seconds(value: object) -> float | None:
    """'37s', '37.5s', '37' or 37 -> seconds. Anything else -> None."""
    try:
        return float(str(value).strip().rstrip("s"))
    except ValueError:
        return None


def _rate_limit_details(resp: httpx.Response) -> tuple[str, float | None]:
    """Readable message and wait time from a 429.

    Two conventions are understood: the standard ``Retry-After`` header (Groq), and Google's
    error body, whose ``details`` list holds a ``RetryInfo`` (``retryDelay``) and a
    ``QuotaFailure`` naming the quota that was hit. The quota name is what tells a user
    "20 requests per day" apart from "slow down for a few seconds".
    """
    retry_after = _parse_seconds(resp.headers.get("retry-after", ""))
    message = resp.text[:300]
    try:
        body = resp.json()
    except ValueError:
        return message, retry_after
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return message, retry_after
    quotas: list[str] = []
    for detail in error.get("details") or []:
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type", ""))
        if kind.endswith("RetryInfo"):
            retry_after = _parse_seconds(detail.get("retryDelay")) or retry_after
        elif kind.endswith("QuotaFailure"):
            for v in detail.get("violations") or []:
                limit = f" (limit {v['quotaValue']})" if v.get("quotaValue") else ""
                quotas.append(f"{v.get('quotaId', 'quota')}{limit}")
    first_line = str(error.get("message", message)).strip().split("\n")[0][:200]
    return (f"{'; '.join(quotas)}: {first_line}" if quotas else first_line), retry_after


def _schema_instruction(schema: dict[str, Any]) -> str:
    return (
        "\n\nRespond with a single JSON object that validates against this JSON Schema. "
        "No prose, no markdown fences.\n" + json.dumps(schema)
    )


# ---------------------------------------------------------------- concrete providers


class OllamaProvider(LLMProvider):
    """Local models via Ollama's /api/chat. Fully free and offline; the default."""

    name = "ollama"

    def __init__(
        self, model: str, base_url: str, *, timeout: float = 300.0, seed: int = 0, **kw: Any
    ):
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.seed = seed

    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                *([{"role": "system", "content": system}] if system else []),
                {"role": "user", "content": prompt},
            ],
            # temperature 0 + fixed seed: as reproducible as a local model gets.
            "options": {"temperature": 0, "seed": self.seed},
        }
        if json_schema is not None:
            payload["format"] = json_schema  # Ollama constrains decoding to this schema
        data = _post_json(f"{self.base_url}/api/chat", payload, {}, self.timeout)
        try:
            return str(data["message"]["content"])
        except KeyError as exc:
            raise LLMError(f"unexpected Ollama response: {str(data)[:300]}") from exc


class GroqProvider(LLMProvider):
    """Groq's free tier (OpenAI-compatible chat completions, JSON mode)."""

    name = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str, api_key: str, *, timeout: float = 60.0, **kw: Any):
        kw.setdefault("min_interval_s", 2.5)  # stay under the free-tier requests/minute cap
        super().__init__(model, **kw)
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set")
        self.api_key = api_key
        self.timeout = timeout

    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        user = prompt + (_schema_instruction(json_schema) if json_schema else "")
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                *([{"role": "system", "content": system}] if system else []),
                {"role": "user", "content": user},
            ],
        }
        if json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        data = _post_json(
            self.URL, payload, {"Authorization": f"Bearer {self.api_key}"}, self.timeout
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected Groq response: {str(data)[:300]}") from exc


class GeminiProvider(LLMProvider):
    """Google Gemini free tier via the generateContent REST endpoint (JSON MIME type)."""

    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, api_key: str, *, timeout: float = 60.0, **kw: Any):
        kw.setdefault("min_interval_s", 4.5)
        super().__init__(model, **kw)
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.api_key = api_key
        self.timeout = timeout

    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        user = prompt + (_schema_instruction(json_schema) if json_schema else "")
        gen_config: dict[str, Any] = {"temperature": 0}
        if json_schema is not None:
            gen_config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_config,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        data = _post_json(
            self.URL.format(model=self.model),
            payload,
            {"x-goog-api-key": self.api_key},
            self.timeout,
        )
        try:
            return str(data["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected Gemini response: {str(data)[:300]}") from exc


class FallbackProvider(LLMProvider):
    """Try ``primary``; if it fails (rate limit exhausted, outage, bad key) use ``fallback``.

    This is the "automatic fallback to Ollama" of the spec: a free-tier API running out of
    quota degrades to the local model instead of failing the run.
    """

    name = "fallback"

    def __init__(self, primary: LLMProvider, fallback: LLMProvider):
        super().__init__(primary.model)
        self.primary, self.fallback = primary, fallback

    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        raise NotImplementedError  # never called: _call is delegated below

    def _call(
        self, system: str, prompt: str, schema: dict[str, Any] | None, node: str, pv: str
    ) -> str:
        for p in (self.primary, self.fallback):
            p.run_id = self.run_id
        try:
            out = self.primary._call(system, prompt, schema, node, pv)
            self.model = self.primary.model
            return out
        except LLMError as exc:
            # A used-up quota is logged once, as an error, when it is first seen; repeating
            # it for every later call would bury the log.
            log.log(
                logging.DEBUG if isinstance(exc, LLMQuotaError) else logging.WARNING,
                "primary LLM %s/%s failed (%s); falling back to %s",
                self.primary.name,
                self.primary.model,
                exc,
                self.fallback.name,
            )
            try:
                out = self.fallback._call(system, prompt, schema, node, pv)
            except LLMError as fallback_exc:
                # Report both failures: the first one is usually the real cause.
                raise LLMError(
                    f"{self.primary.name}: {exc} | {self.fallback.name}: {fallback_exc}"
                ) from fallback_exc
            self.model = self.fallback.model
            return out


class FakeProvider(LLMProvider):
    """Deterministic provider for tests and offline evaluation.

    ``responder(system, prompt, json_schema)`` returns the text the "model" would produce.
    """

    name = "fake"

    def __init__(
        self,
        responder: Callable[[str, str, dict[str, Any] | None], str],
        model: str = "fake-model",
        **kw: Any,
    ):
        kw.setdefault("sleep", lambda _s: None)
        super().__init__(model, **kw)
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def _chat(self, system: str, prompt: str, json_schema: dict[str, Any] | None) -> str:
        self.calls.append((system, prompt))
        return self.responder(system, prompt, json_schema)


def is_ollama_available(base_url: str, timeout: float = 2.0) -> bool:
    try:
        return httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def get_provider(
    settings: Settings | None = None,
    *,
    cache: LLMCache | None = None,
    call_logger: CallLogger | None = None,
) -> LLMProvider:
    """Build the provider selected by ``LLM_PROVIDER`` (one config change to swap)."""
    s = settings or get_settings()
    common: dict[str, Any] = {
        "cache": cache if cache is not None else (DiskCache() if s.llm_cache_enabled else None),
        "call_logger": call_logger,
    }
    ollama = OllamaProvider(s.ollama_model, s.ollama_base_url, seed=s.llm_seed, **common)
    if s.llm_provider == "ollama":
        return ollama
    if s.llm_provider == "groq":
        key = s.groq_api_key.get_secret_value()
        if not key:
            # A cloud provider selected without a key must not stop the API from starting.
            log.warning("LLM_PROVIDER=groq but GROQ_API_KEY is empty; using Ollama instead")
            return ollama
        return FallbackProvider(GroqProvider(s.groq_model, key, **common), ollama)
    if s.llm_provider == "gemini":
        key = s.gemini_api_key.get_secret_value()
        if not key:
            log.warning("LLM_PROVIDER=gemini but GEMINI_API_KEY is empty; using Ollama instead")
            return ollama
        # Each Gemini model has its own free-tier quota (requests per day), so when the first
        # is used up the next one still answers: model 1 -> model 2 -> ... -> local Ollama.
        chain: LLMProvider = ollama
        for model in reversed(list(dict.fromkeys([s.gemini_model, *s.gemini_fallback_models]))):
            chain = FallbackProvider(GeminiProvider(model, key, **common), chain)
        return chain
    raise LLMError(f"unknown LLM_PROVIDER '{s.llm_provider}' (use ollama, groq or gemini)")
