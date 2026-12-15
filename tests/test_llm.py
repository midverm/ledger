import httpx
import pytest

from app import llm


def test_request_completion_retries_on_429(monkeypatch):
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1"}, request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
            request=request,
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(llm.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))

    assert llm.request_completion([{"role": "user", "content": "hi"}]) == "ok"
    assert attempts == 2
    assert sleeps == [1.0]


def test_request_completion_does_not_retry_on_400(monkeypatch):
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(llm.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))

    with pytest.raises(RuntimeError, match="HTTP 400"):
        llm.request_completion([{"role": "user", "content": "hi"}])
    assert attempts == 1


def test_request_completion_raises_after_exhausting_429_retries(monkeypatch):
    monkeypatch.setattr(llm, "_clients", {})
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    sleeps = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(llm.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))

    with pytest.raises(RuntimeError, match="HTTP 429"):
        llm.request_completion([{"role": "user", "content": "hi"}])
    assert attempts == 3
    assert len(sleeps) == 2
