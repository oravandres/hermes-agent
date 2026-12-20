"""Truncation retries must send a larger output budget than the failed request (#72770),
without exceeding the model's known output limit (#79715), and must seed from observed
output tokens when no cap was configured or sent (#153136, adapted from PR #153166)."""
from types import SimpleNamespace

import pytest

from agent.turn_iteration_prep import apply_retry_restarts
from agent.turn_retry_state import TurnRetryState
from agent.turn_truncation import _retry_truncated_tool_call


def _agent(max_tokens, requested_cap, **extra):
    return SimpleNamespace(
        max_tokens=max_tokens,
        _ephemeral_max_output_tokens=None,
        _buffer_vprint=lambda *a, **k: None,
        _requested_output_cap_from_api_kwargs=lambda kw: kw.get("max_tokens", requested_cap),
        **extra,
    )


def _tool_call_budgets(agent, attempts=4, response=None, carry_cap=False):
    st = SimpleNamespace(agent=agent, truncated_tool_call_retries=0, is_stub=False, response=response)
    st.done = lambda action, result=None: action
    budgets = []
    api_kwargs = {}
    for _ in range(attempts):
        assert _retry_truncated_tool_call(st, api_kwargs) == "continue"
        budgets.append(agent._ephemeral_max_output_tokens)
        if carry_cap:
            api_kwargs = {"max_tokens": agent._ephemeral_max_output_tokens}
    return budgets


def _length_continuation_budgets(agent, attempts=4, response=None, carry_cap=False):
    budgets = []
    api_kwargs = {}
    for n in range(1, attempts + 1):
        _retry = TurnRetryState()
        _retry.restart_with_length_continuation = True
        verdict = apply_retry_restarts(
            agent, _retry=_retry, response=response, interrupted=False, messages=[],
            conversation_history=[], user_message="hi", api_kwargs=api_kwargs, current_turn_user_idx=0,
            final_response=None, retry_count=0, max_retries=3, api_call_count=1,
            restart_count=0, length_continue_retries=n,
            _preflight_compression_blocked=False, _turn_exit_reason="unknown",
        )
        assert verdict.action == "continue"
        budgets.append(agent._ephemeral_max_output_tokens)
        if carry_cap:
            api_kwargs = {"max_tokens": agent._ephemeral_max_output_tokens}
    return budgets


SITES = [_tool_call_budgets, _length_continuation_budgets]


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("requested_cap", [32768, 65536])
def test_retry_raises_budget_above_large_requested_cap(site, requested_cap):
    budgets = site(_agent(None, requested_cap))
    assert budgets[0] > requested_cap
    assert max(budgets) <= requested_cap * 2


@pytest.mark.parametrize("site", SITES)
def test_boost_clamped_to_known_model_output_limit(site):
    # claude-sonnet-4-5 outputs at most 64000: never ask for more, and don't double a
    # request that already sits at the ceiling (the provider would 400).
    below = site(_agent(None, 40000, api_mode="anthropic_messages", model="claude-sonnet-4-5"))
    at_limit = site(_agent(None, 64000, api_mode="anthropic_messages", model="claude-sonnet-4-5"))
    assert below == [64000] * 4
    assert at_limit == [64000] * 4


def test_small_explicit_max_tokens_ladder_still_capped_at_floor():
    assert _tool_call_budgets(_agent(4096, None)) == [8192, 16384, 32768, 32768]


def _truncated_response(**usage_fields):
    return SimpleNamespace(usage=SimpleNamespace(**usage_fields))


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("api_mode,usage_fields", [
    ("chat_completions", {"completion_tokens": 16384}),
    ("chat_completions", {"output_tokens": 16384}),
    ("codex_responses", {"output_tokens": 16384}),
])
def test_first_retry_outspends_a_response_that_already_hit_the_server_default(site, api_mode, usage_fields):
    """No configured cap and none sent (#153136): the server applied its own default, so the output
    the truncated response already produced IS that ceiling. The first rung must beat it, not reset
    to 8192."""
    budgets = site(_agent(None, None, api_mode=api_mode), response=_truncated_response(**usage_fields))
    assert budgets[0] > 16384
    assert budgets[0] == 32768


@pytest.mark.parametrize("site", SITES)
def test_initial_8192_escalates_16384_then_32768_without_repeat(site):
    """When an uncapped attempt truncates at 8192 observed tokens, retry 1 must send 16384
    (never repeating 8192) and retry 2 must step to 32768."""
    budgets = site(
        _agent(None, None, api_mode="chat_completions"),
        response=_truncated_response(completion_tokens=8192),
        carry_cap=True,
    )
    assert budgets == [16384, 32768, 65536, 131072]


@pytest.mark.parametrize("site", SITES)
def test_observed_output_never_lowers_a_configured_or_sent_cap(site):
    """The observed term only fills an empty base: a configured max_tokens (or the cap the failed
    request carried) still sets the ladder, and its first rung stays 2x that cap."""
    response = _truncated_response(completion_tokens=100)
    assert site(_agent(4096, None), response=response)[0] == 8192
    assert site(_agent(None, 8192), response=response)[0] == 16384


@pytest.mark.parametrize("site", SITES)
def test_observed_usage_absent_or_small_keeps_legacy_floor_and_steps_smoothly(site):
    """Missing, zero, or small observed output keeps the 4096 baseline on retry 1 (8192), and
    carrying the sent cap forward steps smoothly through 16384 before 32768."""
    legacy = [8192, 16384, 32768, 32768]
    assert site(_agent(None, None), response=SimpleNamespace(usage=None)) == legacy
    zero = _truncated_response(completion_tokens=0, output_tokens=None)
    assert site(_agent(None, None), response=zero) == legacy
    small = _truncated_response(completion_tokens=500)
    assert site(_agent(None, None), response=small) == legacy
    assert site(_agent(None, None), response=SimpleNamespace(usage=None), carry_cap=True) == [
        8192, 16384, 32768, 65536,
    ]


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("api_mode,model", [
    ("anthropic_messages", "claude-sonnet-4-5"),
    ("bedrock_converse", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
])
def test_observed_output_respects_known_model_output_ceiling(site, api_mode, model):
    """Seeding from observed usage respects known model output ceilings (#79715),
    including stale/inconsistent usage above the model limit."""
    below = site(
        _agent(None, None, api_mode=api_mode, model=model),
        response=_truncated_response(output_tokens=40000),
    )
    at_limit = site(
        _agent(None, None, api_mode=api_mode, model=model),
        response=_truncated_response(output_tokens=64000),
    )
    above_limit = site(
        _agent(None, None, api_mode=api_mode, model=model),
        response=_truncated_response(output_tokens=90000),
    )
    assert below == [64000] * 4
    assert at_limit == [64000] * 4
    assert above_limit == [64000] * 4


def test_record_truncation_recovery_avoids_false_success_and_fails_open(caplog):
    """Monitoring never logs recovered for unknown/empty/error stops, sanitizes URLs,
    clears pending state, and never raises into serving on broken/absent fields."""
    import logging
    from agent.turn_truncation import record_truncation_recovery, record_truncation_retry

    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        # Unknown classification (assistant_message=None) -> unresolved, not recovered; URL stripped.
        a = _agent(None, None, model="https://example.invalid/v1/model", provider="custom")
        record_truncation_retry(a, kind="tool", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
        record_truncation_recovery(a, assistant_message=None, response=None, api_kwargs={}, finish_reason="stop")
        assert a._pending_truncation_retry is None

        # Non-clean finish_reason ("error") even with text -> unresolved, not recovered.
        b = _agent(None, None, model="fake-model", provider="custom")
        record_truncation_retry(b, kind="partial", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
        record_truncation_recovery(
            b, assistant_message=SimpleNamespace(content="partial", tool_calls=None),
            response=None, api_kwargs={}, finish_reason="error",
        )
        assert b._pending_truncation_retry is None

        # Fail-open when a helper/attribute raises: serving is unaffected.
        c = _agent(
            None, None, model="fake-model", provider="custom",
            _has_content_after_think_block=lambda _s: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        record_truncation_retry(c, kind="partial", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
        record_truncation_recovery(
            c, assistant_message=SimpleNamespace(content="ok", tool_calls=None),
            response=None, api_kwargs={}, finish_reason="stop",
        )
        assert c._pending_truncation_retry is None

    lines = [r.getMessage() for r in caplog.records if "Truncation outcome:" in r.getMessage()]
    assert not any("outcome=recovered" in line for line in lines), lines
    assert sum("outcome=unresolved" in line for line in lines) == 2, lines
    assert all("https://" not in line for line in lines), lines
    assert all(r.levelno == logging.INFO for r in caplog.records if "Truncation outcome:" in r.getMessage())


def test_terminal_abort_and_window_filled_report_scheduled_retries_and_prior_kind(caplog):
    """Terminal aborts report scheduled retries (not total calls) and preserve prior retry kind:
    first-call window_filled logs attempts=0; runaway/overflow/thinking aborts after a tool retry
    log kind=tool and the prior scheduled retry count at WARNING."""
    import logging
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import record_truncation_retry, recover_from_truncation

    def _abort_agent(**extra):
        defaults = dict(
            provider="custom", api_mode="chat_completions", model="fake-model",
            log_prefix="", context_compressor=SimpleNamespace(context_length=4096),
            _get_transport=lambda: SimpleNamespace(normalize_response=lambda r: r.choices[0].message),
            _vprint=lambda *a, **k: None, _flush_status_buffer=lambda: None,
            _cleanup_task_resources=lambda *a, **k: None,
            _persist_session=lambda *a, **k: None,
            _has_content_after_think_block=lambda s: bool(s and s.strip()),
            _strip_think_blocks=lambda s: s,
            _build_assistant_message=lambda msg, fr: {"role": "assistant", "content": msg.content},
        )
        defaults.update(extra)
        return _agent(None, None, **defaults)

    def _run_abort(agent, response, *, length_retries=0, tool_retries=0):
        recover_from_truncation(
            agent, response, "length", TurnRetryState(),
            messages=[{"role": "user", "content": "hi"}], conversation_history=[],
            api_kwargs={"max_tokens": 16384} if tool_retries else {}, api_call_count=1 + length_retries + tool_retries,
            effective_task_id="t", current_turn_user_idx=0, length_continue_retries=length_retries,
            truncated_response_parts=[], truncated_tool_call_retries=tool_retries,
            retry_count=0, compression_attempts=0,
        )

    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        # 1. First-call window_filled: 0 scheduled retries ran.
        a = _abort_agent()
        win_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="partial", tool_calls=None), finish_reason="length")],
            usage=SimpleNamespace(prompt_tokens=4000, completion_tokens=96),
        )
        _run_abort(a, win_resp)

        # 2. Runaway repetition during a truncated tool-call retry -> kind=tool attempts=1.
        b = _abort_agent()
        record_truncation_retry(b, kind="tool", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
        _run_abort(b, SimpleNamespace(_runaway_repetition=True, usage=SimpleNamespace(completion_tokens=400)), tool_retries=1)

        # 3. Context-overflow terminal stub during a truncated tool-call retry -> kind=tool attempts=1.
        c = _abort_agent()
        record_truncation_retry(c, kind="tool", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
        _run_abort(c, SimpleNamespace(_overflow_terminal=True, _partial_stream=True, usage=SimpleNamespace(completion_tokens=200)), tool_retries=1)

        # 4. Thinking-exhausted abort after 2 tool retries -> kind=tool attempts=2.
        d = _abort_agent(_has_content_after_think_block=lambda _s: False, _ephemeral_reasoning_off=True)
        record_truncation_retry(d, kind="tool", attempt=2, max_attempts=4, cap=16384, observed=16384, base=16384, next_cap=32768)
        think_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="<think>only</think>", tool_calls=None), finish_reason="length")],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=32768),
        )
        _run_abort(d, think_resp, tool_retries=2)

    warn = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "Truncation outcome:" in r.getMessage()]
    assert len(warn) == 4, warn
    assert "outcome=aborted" in warn[0] and "reason=window_filled" in warn[0] and "attempts=0" in warn[0]
    assert "outcome=aborted" in warn[1] and "kind=tool" in warn[1] and "attempts=1" in warn[1] and "reason=repetition" in warn[1]
    assert "outcome=aborted" in warn[2] and "kind=tool" in warn[2] and "attempts=1" in warn[2] and "reason=context_overflow" in warn[2]
    assert "outcome=aborted" in warn[3] and "kind=tool" in warn[3] and "attempts=2" in warn[3] and "reason=thinking_exhausted" in warn[3]


@pytest.mark.parametrize("flag", [
    "restart_with_rebuilt_messages",
    "restart_with_compressed_messages",
    "restart_with_redirected_messages",
])
def test_apply_retry_restarts_clears_pending_truncation_retry(flag, caplog):
    """Fallback, compression, and redirect restarts clear pending truncation state so a later
    unrelated response never emits a false outcome=recovered."""
    import logging
    from agent.turn_iteration_prep import apply_retry_restarts
    from agent.turn_retry_state import TurnRetryState
    from agent.turn_truncation import record_truncation_recovery, record_truncation_retry

    agent = _agent(
        None, None, provider="custom", _current_turn_message_uid=None,
        iteration_budget=SimpleNamespace(refund=lambda: None),
    )
    record_truncation_retry(agent, kind="tool", attempt=1, max_attempts=4, cap=None, observed=8192, base=8192, next_cap=16384)
    retry = TurnRetryState(**{flag: True})
    with caplog.at_level(logging.INFO, logger="agent.conversation_loop"):
        caplog.clear()
        apply_retry_restarts(
            agent, _retry=retry, response=None, interrupted=False,
            messages=[{"role": "user", "content": "hi"}], conversation_history=[], user_message="hi",
            api_kwargs={}, current_turn_user_idx=0, final_response=None, retry_count=0, max_retries=3,
            api_call_count=1, restart_count=0, length_continue_retries=0,
            _preflight_compression_blocked=False, _turn_exit_reason=None,
        )
        assert agent._pending_truncation_retry is None
        record_truncation_recovery(
            agent, assistant_message=SimpleNamespace(content="ok", tool_calls=None),
            response=None, api_kwargs={}, finish_reason="stop",
        )
    assert not any("outcome=recovered" in r.getMessage() for r in caplog.records)
