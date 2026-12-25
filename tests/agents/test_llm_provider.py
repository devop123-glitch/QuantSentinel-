from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from backend.agents.llm_provider import (
    FakeProvider,
    FallbackProvider,
    GeminiProvider,
    GroqProvider,
    LLMError,
    LLMQuotaError,
    LLMTransientError,
    LLMValidationError,
    MemoryCache,
    MemoryCallLogger,
    OllamaProvider,
)
from backend.agents.prompt_loader import load_prompt


class Toy(BaseModel):
    name: str
    count: int


def test_structured_output_is_validated() -> None:
    p = FakeProvider(lambda s, pr, sch: '{"name": "x", "count": 3}')
    assert p.generate_structured("q", Toy) == Toy(name="x", count=3)


def test_json_is_extracted_from_fenced_or_chatty_output() -> None:
    p = FakeProvider(lambda s, pr, sch: 'Sure!\n```json\n{"name": "x", "count": 1}\n```')
    assert p.generate_structured("q", Toy).count == 1


def test_validation_error_is_fed_back_and_repaired() -> None:
    answers = iter(['{"name": "x", "count": "many"}', '{"name": "x", "count": 2}'])
    p = FakeProvider(lambda s, pr, sch: next(answers))
    out = p.generate_structured("original question", Toy)
    assert out.count == 2
    second_prompt = p.calls[1][1]
    assert "original question" in second_prompt
    assert "Validation error" in second_prompt
    assert "count" in second_prompt


def test_gives_up_after_max_repairs() -> None:
    p = FakeProvider(lambda s, pr, sch: "not json at all")
    with pytest.raises(LLMValidationError):
        p.generate_structured("q", Toy, max_repairs=1)
    assert len(p.calls) == 2


def test_cache_avoids_second_call_and_keys_on_prompt_version() -> None:
    p = FakeProvider(lambda s, pr, sch: "hello", cache=MemoryCache())
    assert p.generate_text("q", prompt_version="v1") == "hello"
    assert p.generate_text("q", prompt_version="v1") == "hello"
    assert len(p.calls) == 1
    p.generate_text("q", prompt_version="v2")  # a new prompt version must not hit the cache
    assert len(p.calls) == 2


def test_every_call_is_logged_including_cache_hits_and_errors() -> None:
    logger = MemoryCallLogger()
    p = FakeProvider(lambda s, pr, sch: "hi", cache=MemoryCache(), call_logger=logger)
    p.run_id = "run-1"
    p.generate_text("q", node="explain", prompt_version="explain.v1")
    p.generate_text("q", node="explain", prompt_version="explain.v1")
    assert [(r.cached, r.ok, r.node, r.run_id) for r in logger.records] == [
        (False, True, "explain", "run-1"),
        (True, True, "explain", "run-1"),
    ]

    def boom(s: str, pr: str, sch: Any) -> str:
        raise LLMError("bad key")

    q = FakeProvider(boom, call_logger=logger)
    with pytest.raises(LLMError):
        q.generate_text("q")
    assert logger.records[-1].ok is False


def test_transient_errors_are_retried_with_backoff() -> None:
    sleeps: list[float] = []
    attempts = {"n": 0}

    def flaky(s: str, pr: str, sch: Any) -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise LLMTransientError("HTTP 429")
        return "ok"

    p = FakeProvider(flaky, sleep=sleeps.append)
    assert p.generate_text("q") == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert 0 <= sleeps[0] <= 1.0
    assert 0 <= sleeps[1] <= 2.0  # jittered exponential backoff


def test_gives_up_after_max_transport_retries() -> None:
    def always(s: str, pr: str, sch: Any) -> str:
        raise LLMTransientError("HTTP 503")

    p = FakeProvider(always, max_transport_retries=2)
    with pytest.raises(LLMTransientError):
        p.generate_text("q")
    assert len(p.calls) == 3


def test_fallback_provider_switches_on_failure() -> None:
    def dead(s: str, pr: str, sch: Any) -> str:
        raise LLMTransientError("quota exhausted")

    primary = FakeProvider(dead, model="cloud", max_transport_retries=0)
    local = FakeProvider(lambda s, pr, sch: "from local", model="local")
    fb = FallbackProvider(primary, local)
    assert fb.generate_text("q") == "from local"
    assert fb.model == "local"  # reports the model that actually answered


# ---- HTTP adapters: verify request shape and response parsing without a network


class _Resp:
    def __init__(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None):
        self.status_code, self._body, self.text = status, body, json.dumps(body)
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._body


def test_ollama_request_uses_schema_format_and_zero_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kw: Any) -> _Resp:
        seen.update(url=url, **kw)
        return _Resp(200, {"message": {"content": '{"name": "a", "count": 1}'}})

    monkeypatch.setattr(httpx, "post", fake_post)
    p = OllamaProvider("qwen2.5:7b-instruct", "http://localhost:11434/", seed=7)
    assert p.generate_structured("q", Toy, system="sys").name == "a"
    assert seen["url"] == "http://localhost:11434/api/chat"
    body = seen["json"]
    assert body["format"] == Toy.model_json_schema()
    assert body["options"] == {"temperature": 0, "seed": 7}
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["stream"] is False


def test_http_status_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    p = OllamaProvider("m", "http://x", max_transport_retries=0)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _Resp(429, {"error": "slow down"}))
    with pytest.raises(LLMTransientError):
        p.generate_text("q")
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _Resp(401, {"error": "bad key"}))
    with pytest.raises(LLMError) as exc:
        p.generate_text("q")
    assert not isinstance(exc.value, LLMTransientError)  # auth errors are not retried

    def timeout(url: str, **kw: Any) -> _Resp:
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "post", timeout)
    with pytest.raises(LLMTransientError):  # a slow answer is worth retrying
        p.generate_text("q")

    def refused(url: str, **kw: Any) -> _Resp:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", refused)
    with pytest.raises(LLMError) as exc:  # nothing is listening: fail fast, do not retry
        p.generate_text("q")
    assert not isinstance(exc.value, LLMTransientError)
    assert "cannot connect" in str(exc.value)


def _gemini_429(retry_delay: str, quota_id: str) -> _Resp:
    return _Resp(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.\nSee the docs.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id, "quotaValue": "20"}],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    },
                ],
            }
        },
    )


def test_exhausted_daily_quota_is_not_retried_and_opens_the_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posts: list[str] = []

    def post(url: str, **kw: Any) -> _Resp:
        posts.append(url)
        return _gemini_429("45083s", "GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    monkeypatch.setattr(httpx, "post", post)
    sleeps: list[float] = []
    cache = MemoryCache()
    p = GeminiProvider("gemini-x", "k", min_interval_s=0, sleep=sleeps.append, cache=cache)
    cache.set(p._cache_key("", "answered earlier", None, ""), "cached answer")

    with pytest.raises(LLMQuotaError) as exc:
        p.generate_text("q")
    assert not issubclass(LLMQuotaError, LLMTransientError)  # so it is never retried
    assert "PerDay" in str(exc.value) and "limit 20" in str(exc.value)  # the reason is kept
    assert exc.value.retry_after_s == 45083
    assert len(posts) == 1 and sleeps == []  # one request, no backoff

    with pytest.raises(LLMQuotaError):  # circuit open: no further network calls today
        p.generate_text("another question")
    assert len(posts) == 1
    assert p.generate_text("answered earlier") == "cached answer"  # the cache still works


def test_short_rate_limit_waits_as_long_as_the_server_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(
        [
            _gemini_429("7s", "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
            _Resp(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
        ]
    )
    monkeypatch.setattr(httpx, "post", lambda url, **kw: next(answers))
    sleeps: list[float] = []
    p = GeminiProvider("gemini-x", "k", min_interval_s=0, sleep=sleeps.append)
    assert p.generate_text("q") == "ok"
    assert sleeps == [7.0]

    # The standard header is understood too (Groq).
    answers = iter(
        [
            _Resp(429, {"error": {"message": "slow down"}}, {"retry-after": "3"}),
            _Resp(200, {"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    sleeps.clear()
    g = GroqProvider("llama", "k", min_interval_s=0, sleep=sleeps.append)
    assert g.generate_text("q") == "ok"
    assert sleeps == [3.0]


def test_fallback_chain_uses_the_next_model_when_the_first_is_out_of_quota() -> None:
    def quota(s: str, pr: str, sch: Any) -> str:
        raise LLMQuotaError("quota exhausted: 20 requests per day", 3600)

    def down(s: str, pr: str, sch: Any) -> str:
        raise LLMError("cannot connect")

    main = FakeProvider(quota, model="main")
    lite = FakeProvider(lambda s, pr, sch: "from lite", model="lite")
    chain = FallbackProvider(main, FallbackProvider(lite, FakeProvider(down, model="local")))
    assert chain.generate_text("q1") == "from lite"
    assert chain.generate_text("q2") == "from lite"
    assert chain.model == "lite"  # the model that answered is what gets recorded
    assert len(main.calls) == 1  # circuit open after the first quota error: no repeat calls
    assert len(lite.calls) == 2


def test_fallback_error_names_both_failures() -> None:
    def quota(s: str, pr: str, sch: Any) -> str:
        raise LLMQuotaError("quota exhausted: 20 requests per day", 3600)

    def down(s: str, pr: str, sch: Any) -> str:
        raise LLMError("cannot connect to http://localhost:11434")

    fb = FallbackProvider(FakeProvider(quota, model="cloud"), FakeProvider(down, model="local"))
    with pytest.raises(LLMError, match=r"20 requests per day.*cannot connect"):
        fb.generate_text("q")


def test_groq_and_gemini_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def groq_post(url: str, **kw: Any) -> _Resp:
        seen.update(url=url, **kw)
        return _Resp(200, {"choices": [{"message": {"content": '{"name": "g", "count": 2}'}}]})

    monkeypatch.setattr(httpx, "post", groq_post)
    g = GroqProvider("llama", "key-123", min_interval_s=0)
    assert g.generate_structured("q", Toy).name == "g"
    assert seen["headers"]["Authorization"] == "Bearer key-123"
    assert seen["json"]["response_format"] == {"type": "json_object"}

    def gem_post(url: str, **kw: Any) -> _Resp:
        seen.update(url=url, **kw)
        return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "plain text"}]}}]})

    monkeypatch.setattr(httpx, "post", gem_post)
    m = GeminiProvider("gemini-x", "key-456", min_interval_s=0)
    assert m.generate_text("q", system="be brief") == "plain text"
    assert "gemini-x:generateContent" in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "key-456"
    assert seen["json"]["systemInstruction"]["parts"][0]["text"] == "be brief"

    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqProvider("llama", "")


def test_prompts_are_versioned_files() -> None:
    p = load_prompt("formalize_hypothesis")
    assert p.version == "1"
    assert p.tag == "formalize_hypothesis.v1"
    rendered = p.render(
        universes="U", signals="S", claim="C", clarification_block="", error_block=""
    )
    assert "{claim}" not in rendered
    assert "{universes}" not in rendered


def test_provider_selection_and_missing_key_fallback() -> None:
    from pydantic import SecretStr

    from backend.agents.llm_provider import get_provider
    from backend.core.config import Settings

    def settings(**kw: Any) -> Settings:
        return Settings(llm_cache_enabled=False, **kw)

    assert isinstance(get_provider(settings(llm_provider="ollama")), OllamaProvider)

    with_key = get_provider(settings(llm_provider="gemini", gemini_api_key=SecretStr("k")))
    # Quotas are per model, so the chain is: main model -> lighter model(s) -> local Ollama.
    assert isinstance(with_key, FallbackProvider)
    assert isinstance(with_key.primary, GeminiProvider)
    assert with_key.primary.model == "gemini-3.5-flash"
    second = with_key.fallback
    assert isinstance(second, FallbackProvider)
    assert isinstance(second.primary, GeminiProvider)
    assert second.primary.model == "gemini-3.5-flash-lite"
    assert isinstance(second.fallback, OllamaProvider)  # cloud failure degrades to local

    single = get_provider(
        settings(llm_provider="gemini", gemini_api_key=SecretStr("k"), gemini_fallback_models=[])
    )
    assert isinstance(single, FallbackProvider)
    assert isinstance(single.fallback, OllamaProvider)

    # Selecting a cloud provider without a key must not crash start-up: use Ollama.
    for name in ("gemini", "groq"):
        no_key = get_provider(
            settings(llm_provider=name, gemini_api_key=SecretStr(""), groq_api_key=SecretStr(""))
        )
        assert isinstance(no_key, OllamaProvider)
