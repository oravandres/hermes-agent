"""Wire-level regression and outcome-monitoring tests for #153136 (adapted from PR #153166).

Exercises the real AIAgent, OpenAI SDK streaming client, SSE stream collector, retry loops,
and actual outgoing JSON HTTP request bodies through an ``httpx.MockTransport`` (no sockets).
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Any, Callable
from unittest.mock import patch

import httpx

from run_agent import AIAgent

_DUMMY_TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "echo_note",
        "description": "Echo a note.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
}]


def _sse_chunks(
    *,
    delta: dict[str, Any],
    finish_reason: str,
    usage: dict[str, Any] | None = None,
    resp_id: str = "local-length",
) -> bytes:
    common = {"id": resp_id, "object": "chat.completion.chunk", "created": 1, "model": "fake-model"}
    chunks: list[dict[str, Any]] = [
        {**common, "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": finish_reason}]}
    ]
    if usage is not None:
        chunks.append({**common, "choices": [], "usage": usage})
    data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (data + "data: [DONE]\n\n").encode()


@contextmanager
def _mock_chat_transport(respond: Callable[[int, dict[str, Any]], bytes]):
    """Intercept OpenAI SDK HTTP requests via httpx.MockTransport and record outgoing JSON bodies."""
    requests: list[dict[str, Any]] = []
    clients: list[httpx.Client] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        body = json.loads(request.content.decode("utf-8"))
        idx = len(requests)
        requests.append(body)
        payload = respond(idx, body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=payload,
            request=request,
        )

    transport = httpx.MockTransport(handler)

    def make_client(*_args, **_kwargs):
        client = httpx.Client(transport=transport)
        clients.append(client)
        return client

    with patch("agent.process_bootstrap.build_keepalive_http_client", side_effect=make_client):
        try:
            yield "http://127.0.0.1:18921/v1", requests
        finally:
            for client in clients:
                if not client.is_closed:
                    client.close()


def _wire_agent(base_url: str, *, max_tokens: int | None = None, reasoning_config: dict | None = None) -> AIAgent:
    agent = AIAgent(
        model="fake-model",
        base_url=base_url,
        api_key="local-only",
        provider="custom",
        api_mode="chat_completions",
        platform="subagent",
        quiet_mode=True,
        enabled_toolsets=[],
        max_iterations=5,
        max_tokens=max_tokens,
        reasoning_config=reasoning_config,
        skip_memory=True,
        skip_context_files=True,
        skip_background_review=True,
        save_trajectories=False,
    )
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    return agent


def _monitor_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Truncation outcome:" in r.getMessage()]


def _truncated_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if " truncated: " in r.getMessage()]


def test_length_continuation_wire_cap_exceeds_server_default_usage(caplog):
    """#153136: uncapped partial-text length at 16384 retries at 32768 (never shrinking to 8192)
    and logs structured local retry + recovery evidence without leaking content."""
    secret_marker = "UNIQUE-PARTIAL-PROSE-DO-NOT-LOG"

    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(
                delta={"content": f"partial {secret_marker}"},
                finish_reason="length",
                usage={"prompt_tokens": 12, "completion_tokens": 16384, "total_tokens": 16396},
            )
        return _sse_chunks(
            delta={"content": " complete"},
            finish_reason="stop",
            usage={"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
        )

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"), _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url)
        try:
            assert agent.max_tokens is None
            result = agent.run_conversation("say hi")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert len(requests) == 2
    assert requests[0].get("stream") is True
    assert "max_tokens" not in requests[0]
    assert requests[1]["max_tokens"] == 32768

    trunc_lines = _truncated_lines(caplog)
    assert len(trunc_lines) == 1
    assert "finish_reason=length out=16384 cap=None model=fake-model" in trunc_lines[0]
    assert "kind=partial" in trunc_lines[0]
    assert "observed=16384" in trunc_lines[0]

    outcomes = _monitor_lines(caplog)
    assert any(
        "outcome=retry" in line and "kind=partial" in line and "cap=None" in line
        and "observed=16384" in line and "next_cap=32768" in line
        for line in outcomes
    ), outcomes
    assert any(
        "outcome=recovered" in line and "kind=partial" in line and "attempts=1" in line
        and "cap=32768" in line and "observed=5" in line and "reply_kind=text" in line
        for line in outcomes
    ), outcomes
    assert all(secret_marker not in line for line in trunc_lines + outcomes)


def test_truncated_tool_call_8192_recovers_at_16384_without_second_escalation_or_partial_exec(caplog):
    """Uncapped tool call hitting an 8192 server default retries once at 16384 (not repeating 8192),
    avoids needless second escalation to 32768, and never executes truncated tool arguments."""
    executed: list[tuple[str, dict[str, Any]]] = []
    partial_secret = "PARTIAL-ARG-SECRET-DO-NOT-EXEC"

    def respond(idx: int, req: dict[str, Any]) -> bytes:
        # Simulate a server whose omitted-cap default is 8192 and where this tool call needs 9500 tokens:
        # any attempt with effective cap < 9500 truncates; >= 9500 completes cleanly.
        if not executed:
            effective_cap = req.get("max_tokens") or 8192
            if effective_cap < 9500:
                return _sse_chunks(
                    delta={"tool_calls": [{
                        "index": 0, "id": f"call_{idx}", "type": "function",
                        "function": {"name": "echo_note", "arguments": f'{{"text": "{partial_secret}'},
                    }]},
                    finish_reason="length",
                    usage={"prompt_tokens": 30, "completion_tokens": effective_cap, "total_tokens": 30 + effective_cap},
                )
            return _sse_chunks(
                delta={"tool_calls": [{
                    "index": 0, "id": f"call_{idx}", "type": "function",
                    "function": {"name": "echo_note", "arguments": '{"text": "complete-arg"}'},
                }]},
                finish_reason="tool_calls",
                usage={"prompt_tokens": 30, "completion_tokens": 9500, "total_tokens": 9530},
            )
        return _sse_chunks(
            delta={"content": "Tool finished cleanly."},
            finish_reason="stop",
            usage={"prompt_tokens": 45, "completion_tokens": 10, "total_tokens": 55},
        )

    def fake_handle_function_call(name, args, *_a, **_k):
        executed.append((name, args))
        return json.dumps({"ok": True, "echo": args.get("text")})

    with (
        caplog.at_level(logging.INFO, logger="agent.conversation_loop"),
        _mock_chat_transport(respond) as (url, requests),
        patch("model_tools.handle_function_call", side_effect=fake_handle_function_call),
    ):
        agent = _wire_agent(url)
        agent.tools = list(_DUMMY_TOOL_SCHEMA)
        agent.valid_tool_names = {"echo_note"}
        try:
            result = agent.run_conversation("call the echo tool")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert len(requests) == 3
    assert "max_tokens" not in requests[0]
    assert requests[1]["max_tokens"] == 16384
    assert "max_tokens" not in requests[2]  # one-shot boost cleared for next tool round
    assert executed == [("echo_note", {"text": "complete-arg"})]

    outcomes = _monitor_lines(caplog)
    assert any(
        "outcome=retry" in line and "kind=tool" in line and "attempt=1/4" in line
        and "cap=None" in line and "observed=8192" in line and "next_cap=16384" in line
        for line in outcomes
    ), outcomes
    assert any(
        "outcome=recovered" in line and "kind=tool" in line and "attempts=1" in line
        and "cap=16384" in line and "observed=9500" in line and "reply_kind=tool" in line
        for line in outcomes
    ), outcomes
    assert all(partial_secret not in line for line in _truncated_lines(caplog) + outcomes)


def test_truncated_tool_call_escalates_16384_then_32768_and_exhausts_without_partial_exec(caplog):
    """Persistent tool truncation from an 8192 server default steps 16384 -> 32768 -> 65536 -> 131072,
    stays bounded at 4 retries, refuses to execute partial tools, and logs exhaustion at WARNING."""
    executed: list[tuple[str, Any]] = []

    def respond(idx: int, req: dict[str, Any]) -> bytes:
        observed = req.get("max_tokens") or 8192
        return _sse_chunks(
            delta={"tool_calls": [{
                "index": 0, "id": f"call_{idx}", "type": "function",
                "function": {"name": "echo_note", "arguments": '{"text": "unterminated'},
            }]},
            finish_reason="length",
            usage={"prompt_tokens": 30, "completion_tokens": observed, "total_tokens": 30 + observed},
        )

    with (
        caplog.at_level(logging.INFO, logger="agent.conversation_loop"),
        _mock_chat_transport(respond) as (url, requests),
        patch("model_tools.handle_function_call", side_effect=lambda *a, **k: executed.append((a[0], a[1]))),
    ):
        agent = _wire_agent(url)
        agent.tools = list(_DUMMY_TOOL_SCHEMA)
        agent.valid_tool_names = {"echo_note"}
        try:
            result = agent.run_conversation("call the echo tool")
        finally:
            agent.client.close()

    assert result["completed"] is False
    assert result["partial"] is True
    assert executed == []
    assert [req.get("max_tokens") for req in requests] == [None, 16384, 32768, 65536, 131072]

    exhausted = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "Truncation outcome:" in r.getMessage()
        and "outcome=exhausted" in r.getMessage()
    ]
    assert len(exhausted) == 1
    assert "kind=tool" in exhausted[0].getMessage()
    assert "attempts=4" in exhausted[0].getMessage()
    assert "cap=131072" in exhausted[0].getMessage()


def test_empty_thinking_length_sets_reasoning_off_and_boosts_from_8192(caplog):
    """Thinking-only empty length truncation at 8192 disables reasoning on the continuation,
    boosts wire max_tokens to 16384 (not 8192), and logs kind=empty + reasoning_off=true."""
    thinking_secret = "INTERNAL-THOUGHT-DO-NOT-LOG"

    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(
                delta={"content": "", "reasoning_content": thinking_secret},
                finish_reason="length",
                usage={
                    "prompt_tokens": 20,
                    "completion_tokens": 8192,
                    "total_tokens": 8212,
                    "completion_tokens_details": {"reasoning_tokens": 8192},
                },
            )
        return _sse_chunks(
            delta={"content": "Concise final answer."},
            finish_reason="stop",
            usage={"prompt_tokens": 35, "completion_tokens": 120, "total_tokens": 155},
        )

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"), _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url, reasoning_config={"enabled": True, "effort": "high"})
        try:
            result = agent.run_conversation("explain briefly")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert "Concise final answer." in result["final_response"]
    assert len(requests) == 2
    assert "max_tokens" not in requests[0]
    assert requests[0].get("reasoning_effort") == "high"
    assert requests[1]["max_tokens"] == 16384
    assert requests[1].get("reasoning_effort") == "none"

    trunc_lines = _truncated_lines(caplog)
    assert len(trunc_lines) == 1
    assert "kind=empty" in trunc_lines[0]
    assert "reasoning=8192" in trunc_lines[0]

    outcomes = _monitor_lines(caplog)
    assert any(
        "outcome=retry" in line and "kind=empty" in line and "next_cap=16384" in line
        and "reasoning_off=true" in line
        for line in outcomes
    ), outcomes
    assert any(
        "outcome=recovered" in line and "kind=empty" in line and "attempts=1" in line
        and "cap=16384" in line and "reply_kind=text" in line
        for line in outcomes
    ), outcomes
    assert all(thinking_secret not in line for line in trunc_lines + outcomes)


def test_explicit_cap_behavior_preserved_on_wire():
    """An explicit configured max_tokens=4096 is sent on call 0 and escalates to 8192 on retry 1,
    unaffected by a smaller observed usage count."""
    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(
                delta={"content": "part one"},
                finish_reason="length",
                usage={"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110},
            )
        return _sse_chunks(
            delta={"content": " part two"},
            finish_reason="stop",
            usage={"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
        )

    with _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url, max_tokens=4096)
        try:
            result = agent.run_conversation("write two parts")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert [req.get("max_tokens") for req in requests] == [4096, 8192]


def test_missing_usage_keeps_4096_fallback_and_smooth_second_step():
    """When usage is omitted on length truncation, retry 1 falls back to 8192 and retry 2 steps
    smoothly to 16384 instead of jumping straight to 32768."""
    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx < 2:
            return _sse_chunks(delta={"content": f"part {idx} "}, finish_reason="length", usage=None)
        return _sse_chunks(delta={"content": "done"}, finish_reason="stop", usage=None)

    with _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url)
        try:
            result = agent.run_conversation("continue twice")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert [req.get("max_tokens") for req in requests] == [None, 8192, 16384]


def test_text_continuation_escalates_16384_then_32768_and_exhausts_at_ceiling(caplog):
    """Persistent text truncation from an 8192 server default steps 16384 -> 32768 -> 65536,
    settles at the 4-attempt ceiling, and logs outcome=exhausted at WARNING."""
    def respond(idx: int, req: dict[str, Any]) -> bytes:
        observed = req.get("max_tokens") or 8192
        return _sse_chunks(
            delta={"content": f"fragment-{idx} "},
            finish_reason="length",
            usage={"prompt_tokens": 20, "completion_tokens": observed, "total_tokens": 20 + observed},
        )

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"), _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url)
        try:
            result = agent.run_conversation("write a very long essay")
        finally:
            agent.client.close()

    assert result["completed"] is False
    assert result["partial"] is True
    assert [req.get("max_tokens") for req in requests] == [None, 16384, 32768, 65536]
    exhausted = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "Truncation outcome:" in r.getMessage()
        and "outcome=exhausted" in r.getMessage()
    ]
    assert len(exhausted) == 1
    assert "kind=partial" in exhausted[0].getMessage()
    assert "attempts=4" in exhausted[0].getMessage()
    assert "has_partial=true" in exhausted[0].getMessage()


def test_ordinary_non_truncated_path_sends_no_cap_and_logs_no_truncation(caplog):
    """A normal finish_reason=stop response omits max_tokens when unset and emits no truncation logs."""
    def respond(_idx: int, _req: dict[str, Any]) -> bytes:
        return _sse_chunks(
            delta={"content": "All good."},
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        )

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"), _mock_chat_transport(respond) as (url, requests):
        agent = _wire_agent(url)
        try:
            result = agent.run_conversation("hello")
        finally:
            agent.client.close()

    assert result["completed"] is True
    assert result["final_response"] == "All good."
    assert len(requests) == 1
    assert "max_tokens" not in requests[0]
    assert _truncated_lines(caplog) == []
    assert _monitor_lines(caplog) == []
