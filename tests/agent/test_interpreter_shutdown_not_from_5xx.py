"""A provider 5xx body that echoes the CPython shutdown phrase is not terminal.

``concurrent.futures`` refuses work with ``cannot schedule new futures after
shutdown``. A model provider (or a proxy in front of it) can echo that exact
sentence in the body of a 500. The turn-level shutdown check used to match on
text alone, so such a response made Hermes diagnose its own finalization and
abandon the turn with ``failure_reason=interpreter_shutdown`` on the first
attempt — even though ``sys.is_finalizing()`` was False.

The text match is only a shutdown signal for a locally raised exception; an
exception that carries a provider response (``status_code`` / ``response``)
goes to the classifier, where a 5xx is ``server_error`` and retryable (#164045).
"""

import httpx
import openai
from types import SimpleNamespace


def _text_response(text: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, reasoning=None, tool_calls=[]),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


def _make_agent(monkeypatch, completions):
    from run_agent import AIAgent

    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", lambda **kwargs: client)
    monkeypatch.setattr("model_tools.get_tool_definitions", lambda *a, **k: [])

    agent = AIAgent(
        model="test-model",
        api_key="test-key",
        base_url="http://localhost:8080/v1",
        platform="cli",
        max_iterations=4,
        quiet_mode=True,
        skip_memory=True,
    )
    agent._disable_streaming = True
    return agent


def _provider_5xx_echoing(message: str) -> openai.InternalServerError:
    """A real ``openai.InternalServerError`` with a 500 response attached."""
    request = httpx.Request("POST", "http://localhost:8080/v1/chat/completions")
    response = httpx.Response(
        500,
        request=request,
        json={"object": "error", "error": {"message": message, "type": "server_error"}},
    )
    return openai.InternalServerError(
        message, response=response, body={"error": {"message": message}}
    )


class _AlwaysProvider5xx:
    def __init__(self, error):
        self.calls = 0
        self.error = error

    def create(self, **kwargs):
        self.calls += 1
        raise self.error


def test_provider_5xx_echoing_shutdown_phrase_is_retried_as_server_error(monkeypatch):
    error = _provider_5xx_echoing("cannot schedule new futures after shutdown")
    completions = _AlwaysProvider5xx(error)
    agent = _make_agent(monkeypatch, completions)

    result = agent.run_conversation("hello")

    # Precondition: the provider 5xx actually fired, and nothing finalized us.
    assert completions.calls >= 1
    assert error.status_code == 500

    # The provider's wording must not abandon the turn on the first attempt:
    # the retry ladder runs and the terminal verdict is the classifier's 5xx one.
    assert completions.calls > 1, (
        "turn was abandoned after one attempt: a provider 5xx body echoing the "
        f"shutdown phrase was treated as local finalization ({result.get('failure_reason')})"
    )
    assert result["failure_reason"] == "server_error"
    assert result["failure_retryable"] is True
    assert result["failed"] is True
    assert "shutting down" not in result["final_response"].lower()


def test_local_shutdown_runtime_error_still_exits_without_retry(monkeypatch):
    """Non-regression: a locally raised shutdown RuntimeError has no provider
    response attached, so it still abandons the turn on the first attempt."""

    class _LocalShutdown:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("cannot schedule new futures after shutdown")
            return _text_response("should never be reached")

    completions = _LocalShutdown()
    agent = _make_agent(monkeypatch, completions)

    result = agent.run_conversation("hello")

    assert completions.calls == 1
    assert result["failed"] is True
    assert result["failure_reason"] == "interpreter_shutdown"
    assert result["failure_retryable"] is False
