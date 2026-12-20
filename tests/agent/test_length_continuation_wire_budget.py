"""Wire-level regression and outcome-monitoring tests for #153136 (adapted from PR #153166).

Exercises the real AIAgent, OpenAI SDK streaming client, SSE collector, retry loops, and
actual outgoing JSON HTTP request bodies through ``httpx.MockTransport`` (no sockets).
"""

from __future__ import annotations

import json
import logging
from contextlib import ExitStack, contextmanager
from typing import Any, Callable
from unittest.mock import patch

import httpx

from run_agent import AIAgent

_TEST_BASE_URL = "http://127.0.0.1:18921/v1"
_DUMMY_TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "echo_note",
        "description": "Echo a note.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
}]


def _sse_chunks(
    *, delta: dict[str, Any], finish_reason: str, usage: dict[str, Any] | None = None,
    resp_id: str = "local-length",
) -> bytes:
    common = {"id": resp_id, "object": "chat.completion.chunk", "created": 1, "model": "fake-model"}
    chunks: list[dict[str, Any]] = [
        {**common, "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": finish_reason}]}
    ]
    if usage is not None:
        chunks.append({**common, "choices": [], "usage": usage})
    return ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()


def _usage(completion: int, prompt: int = 20, *, reasoning: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    if reasoning:
        out["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return out


@contextmanager
def _mock_chat_transport(respond: Callable[[int, dict[str, Any]], bytes]):
    requests: list[dict[str, Any]] = []
    clients: list[httpx.Client] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        body = json.loads(request.content.decode("utf-8"))
        idx = len(requests)
        requests.append(body)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=respond(idx, body), request=request,
        )

    transport = httpx.MockTransport(handler)

    def make_client(*_args, **_kwargs):
        client = httpx.Client(transport=transport)
        clients.append(client)
        return client

    with patch("agent.process_bootstrap.build_keepalive_http_client", side_effect=make_client):
        try:
            yield _TEST_BASE_URL, requests
        finally:
            for client in clients:
                if not client.is_closed:
                    client.close()


def _run_wire_turn(
    caplog,
    respond: Callable[[int, dict[str, Any]], bytes],
    prompt: str = "say hi",
    *,
    max_tokens: int | None = None,
    reasoning_config: dict | None = None,
    with_tool: bool = False,
    tool_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with ExitStack() as stack:
        stack.enter_context(caplog.at_level(logging.INFO, logger="agent.conversation_loop"))
        url, requests = stack.enter_context(_mock_chat_transport(respond))
        if tool_fn is not None:
            stack.enter_context(patch("model_tools.handle_function_call", side_effect=tool_fn))
        agent = AIAgent(
            model="fake-model", base_url=url, api_key="local-only", provider="custom",
            api_mode="chat_completions", platform="subagent", quiet_mode=True,
            enabled_toolsets=[], max_iterations=5, max_tokens=max_tokens,
            reasoning_config=reasoning_config, skip_memory=True, skip_context_files=True,
            skip_background_review=True, save_trajectories=False,
        )
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        if with_tool:
            agent.tools = list(_DUMMY_TOOL_SCHEMA)
            agent.valid_tool_names = {"echo_note"}
        try:
            return agent.run_conversation(prompt), requests
        finally:
            agent.client.close()


def _outcome_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "Truncation outcome:" in r.getMessage()]


def _truncated_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if " truncated: " in r.getMessage()]


def test_length_continuation_wire_cap_exceeds_server_default_usage(caplog):
    """#153136: uncapped partial-text length at 16384 retries at 32768 (never shrinking to 8192)
    and logs content/URL/ID-free INFO retry + recovery evidence."""
    secret = "UNIQUE-PARTIAL-PROSE-DO-NOT-LOG"

    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(delta={"content": f"partial {secret}"}, finish_reason="length", usage=_usage(16384, 12))
        return _sse_chunks(delta={"content": " complete"}, finish_reason="stop", usage=_usage(5, 20))

    result, requests = _run_wire_turn(caplog, respond)
    assert result["completed"] is True
    assert len(requests) == 2 and requests[0].get("stream") is True
    assert "max_tokens" not in requests[0] and requests[1]["max_tokens"] == 32768

    trunc = _truncated_lines(caplog)
    assert len(trunc) == 1
    assert "finish_reason=length out=16384 cap=None model=fake-model" in trunc[0]
    assert "kind=partial" in trunc[0] and "observed=16384" in trunc[0]

    records = _outcome_records(caplog)
    assert [r.levelno for r in records] == [logging.INFO, logging.INFO]
    msgs = [r.getMessage() for r in records]
    assert any("outcome=retry" in m and "kind=partial" in m and "attempt=1/3" in m and "next_cap=32768" in m for m in msgs)
    assert any("outcome=recovered" in m and "kind=partial" in m and "cap=32768" in m and "reply_kind=text" in m for m in msgs)
    for forbidden in (secret, _TEST_BASE_URL, "local-length"):
        assert all(forbidden not in m for m in trunc + msgs)


def test_truncated_tool_call_8192_recovers_at_16384_without_second_escalation_or_partial_exec(caplog):
    """Uncapped tool call hitting an 8192 default retries once at 16384 (no repeat 8192, no
    needless escalation to 32768) and executes only the complete retry tool call."""
    executed: list[tuple[str, dict[str, Any]]] = []
    partial_secret = "PARTIAL-ARG-SECRET"

    def respond(idx: int, req: dict[str, Any]) -> bytes:
        if not executed:
            effective_cap = req.get("max_tokens") or 8192
            if effective_cap < 9500:
                return _sse_chunks(
                    delta={"tool_calls": [{"index": 0, "id": f"call_{idx}", "type": "function",
                                           "function": {"name": "echo_note", "arguments": f'{{"text": "{partial_secret}'}}]},
                    finish_reason="length", usage=_usage(effective_cap, 30),
                )
            return _sse_chunks(
                delta={"tool_calls": [{"index": 0, "id": f"call_{idx}", "type": "function",
                                       "function": {"name": "echo_note", "arguments": '{"text": "complete-arg"}'}}]},
                finish_reason="tool_calls", usage=_usage(9500, 30),
            )
        return _sse_chunks(delta={"content": "Tool finished cleanly."}, finish_reason="stop", usage=_usage(10, 45))

    def run_tool(name, args, *_a, **_k):
        executed.append((name, args))
        return json.dumps({"ok": True})

    result, requests = _run_wire_turn(caplog, respond, "call echo", with_tool=True, tool_fn=run_tool)
    assert result["completed"] is True
    assert [req.get("max_tokens") for req in requests] == [None, 16384, None]
    assert executed == [("echo_note", {"text": "complete-arg"})]

    records = _outcome_records(caplog)
    assert [r.levelno for r in records] == [logging.INFO, logging.INFO]
    msgs = [r.getMessage() for r in records]
    assert any("outcome=retry" in m and "kind=tool" in m and "attempt=1/4" in m and "observed=8192" in m and "next_cap=16384" in m for m in msgs)
    assert any("outcome=recovered" in m and "kind=tool" in m and "cap=16384" in m and "reply_kind=tool" in m for m in msgs)
    for forbidden in (partial_secret, "complete-arg", "call_0", "call_1", _TEST_BASE_URL):
        assert all(forbidden not in m for m in _truncated_lines(caplog) + msgs)


def test_truncated_tool_call_escalates_16384_then_32768_and_exhausts_without_partial_exec(caplog):
    """Persistent tool truncation steps 16384 -> 32768 -> 65536 -> 131072, stays bounded at
    4 retries, refuses partial tool execution, and logs terminal exhaustion at WARNING."""
    executed: list[Any] = []

    def respond(idx: int, req: dict[str, Any]) -> bytes:
        observed = req.get("max_tokens") or 8192
        return _sse_chunks(
            delta={"tool_calls": [{"index": 0, "id": f"call_{idx}", "type": "function",
                                   "function": {"name": "echo_note", "arguments": '{"text": "unterminated'}}]},
            finish_reason="length", usage=_usage(observed, 30),
        )

    result, requests = _run_wire_turn(
        caplog, respond, "call echo", with_tool=True, tool_fn=lambda *a, **k: executed.append(a),
    )
    assert result["completed"] is False and result["partial"] is True
    assert executed == []
    assert [req.get("max_tokens") for req in requests] == [None, 16384, 32768, 65536, 131072]

    records = _outcome_records(caplog)
    assert [r.levelno for r in records[:-1]] == [logging.INFO] * 4
    assert all(f"attempt={i}/4" in records[i - 1].getMessage() for i in range(1, 5))
    assert records[-1].levelno == logging.WARNING
    assert "outcome=exhausted" in records[-1].getMessage() and "kind=tool" in records[-1].getMessage()
    assert "attempts=4" in records[-1].getMessage() and "cap=131072" in records[-1].getMessage()


def test_empty_thinking_length_sets_reasoning_off_and_boosts_from_8192(caplog):
    """Thinking-only empty length truncation at 8192 disables reasoning on retry 1, boosts
    max_tokens to 16384, and logs kind=empty + reasoning_off=true without leaking thought text."""
    thought = "INTERNAL-THOUGHT-DO-NOT-LOG"

    def respond(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(
                delta={"content": "", "reasoning_content": thought},
                finish_reason="length", usage=_usage(8192, 20, reasoning=8192),
            )
        return _sse_chunks(delta={"content": "Concise final answer."}, finish_reason="stop", usage=_usage(120, 35))

    result, requests = _run_wire_turn(
        caplog, respond, "explain briefly", reasoning_config={"enabled": True, "effort": "high"},
    )
    assert result["completed"] is True and "Concise final answer." in result["final_response"]
    assert [req.get("max_tokens") for req in requests] == [None, 16384]
    assert [req.get("reasoning_effort") for req in requests] == ["high", "none"]

    trunc = _truncated_lines(caplog)
    assert len(trunc) == 1 and "kind=empty" in trunc[0] and "reasoning=8192" in trunc[0]
    msgs = [r.getMessage() for r in _outcome_records(caplog)]
    assert any("outcome=retry" in m and "kind=empty" in m and "next_cap=16384" in m and "reasoning_off=true" in m for m in msgs)
    assert any("outcome=recovered" in m and "kind=empty" in m and "cap=16384" in m and "reply_kind=text" in m for m in msgs)
    assert all(thought not in m for m in trunc + msgs)


def test_retry_empty_or_error_stop_never_logs_false_recovered(caplog):
    """A truncation retry that ends with empty content logs outcome=empty (not recovered);
    a non-clean finish_reason logs outcome=unresolved (not recovered)."""
    def respond_empty_then_answer(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(delta={"content": "part"}, finish_reason="length", usage=_usage(8192))
        if idx == 1:
            return _sse_chunks(delta={"content": ""}, finish_reason="stop", usage=_usage(10))
        return _sse_chunks(delta={"content": "final text"}, finish_reason="stop", usage=_usage(12))

    _run_wire_turn(caplog, respond_empty_then_answer, "retry empty")
    empty_records = _outcome_records(caplog)
    assert [r.levelno for r in empty_records] == [logging.INFO, logging.INFO]
    assert "outcome=empty" in empty_records[1].getMessage()
    assert "reply_kind=empty" in empty_records[1].getMessage()
    assert not any("outcome=recovered" in r.getMessage() for r in empty_records)

    caplog.clear()

    def respond_nonclean_stop(idx: int, _req: dict[str, Any]) -> bytes:
        if idx == 0:
            return _sse_chunks(delta={"content": "part"}, finish_reason="length", usage=_usage(8192))
        return _sse_chunks(delta={"content": "partial err"}, finish_reason="malformed_function_call", usage=_usage(25))

    _run_wire_turn(caplog, respond_nonclean_stop, "retry nonclean stop")
    err_records = _outcome_records(caplog)
    assert [r.levelno for r in err_records] == [logging.INFO, logging.INFO]
    assert "outcome=unresolved" in err_records[1].getMessage()
    assert "finish_reason=malformed_function_call" in err_records[1].getMessage()
    assert not any("outcome=recovered" in r.getMessage() for r in err_records)


def test_explicit_cap_missing_usage_text_exhaustion_and_ordinary_path(caplog):
    """Cover explicit configured max_tokens, missing usage fallback + smooth 2x step,
    persistent text exhaustion at WARNING, and silent ordinary finish_reason=stop."""
    # 1. Explicit configured max_tokens=4096 escalates to 8192 regardless of smaller usage.
    res1, req1 = _run_wire_turn(
        caplog,
        lambda i, _r: _sse_chunks(
            delta={"content": "one" if i == 0 else " two"},
            finish_reason="length" if i == 0 else "stop",
            usage=_usage(100 if i == 0 else 20, 10),
        ),
        max_tokens=4096,
    )
    assert res1["completed"] is True and [r.get("max_tokens") for r in req1] == [4096, 8192]

    # 2. Missing usage falls back to 8192 on retry 1 and steps smoothly to 16384 on retry 2.
    res2, req2 = _run_wire_turn(
        caplog,
        lambda i, _r: _sse_chunks(
            delta={"content": f"p{i} " if i < 2 else "done"},
            finish_reason="length" if i < 2 else "stop",
            usage=None,
        ),
    )
    assert res2["completed"] is True and [r.get("max_tokens") for r in req2] == [None, 8192, 16384]

    # 3. Persistent text truncation from 8192 steps 16384 -> 32768 -> 65536 and logs WARNING exhaustion.
    caplog.clear()
    res3, req3 = _run_wire_turn(
        caplog,
        lambda i, r: _sse_chunks(
            delta={"content": f"frag-{i} "}, finish_reason="length", usage=_usage(r.get("max_tokens") or 8192),
        ),
    )
    assert res3["completed"] is False and res3["partial"] is True
    assert [r.get("max_tokens") for r in req3] == [None, 16384, 32768, 65536]
    recs3 = _outcome_records(caplog)
    assert [r.levelno for r in recs3[:-1]] == [logging.INFO] * 3
    assert all(f"attempt={i}/3" in recs3[i - 1].getMessage() for i in range(1, 4))
    assert recs3[-1].levelno == logging.WARNING
    assert "outcome=exhausted" in recs3[-1].getMessage() and "kind=partial" in recs3[-1].getMessage()
    assert "attempts=3" in recs3[-1].getMessage() and "has_partial=true" in recs3[-1].getMessage()

    # 4. Ordinary finish_reason=stop omits max_tokens and emits no truncation logs.
    caplog.clear()
    res4, req4 = _run_wire_turn(
        caplog, lambda _i, _r: _sse_chunks(delta={"content": "All good."}, finish_reason="stop", usage=_usage(4, 10)),
    )
    assert res4["completed"] is True and res4["final_response"] == "All good."
    assert len(req4) == 1 and "max_tokens" not in req4[0]
    assert _truncated_lines(caplog) == [] and _outcome_records(caplog) == []
