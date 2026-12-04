"""``apply_retry_restarts`` bounds the refunding restarts (#106108).

The redirect and rebuilt-for-fallback paths refund the iteration budget and re-issue the
iteration; nothing else in the turn loop counts them, so a flag that keeps re-arming
(a request cancelled on every attempt) refunded forever and held the turn lease.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.turn_iteration_prep import apply_retry_restarts, begin_iteration
from agent.turn_retry_state import TurnRetryState

RESTART_FLAGS = ["restart_with_redirected_messages", "restart_with_rebuilt_messages"]
MAX_RETRIES = 3


def _apply(agent, flag: str | None, restart_count: int, response=None, fallback_hop_count=0):
    """Run one iteration's restart handling; ``flag=None`` with a response means the model answered."""
    _retry = TurnRetryState()
    if flag:
        setattr(_retry, flag, True)
    return apply_retry_restarts(
        agent, _retry=_retry, response=response, interrupted=False, messages=[],
        conversation_history=[], user_message="hi", api_kwargs={}, current_turn_user_idx=0,
        final_response=None, retry_count=0, max_retries=MAX_RETRIES, api_call_count=1,
        restart_count=restart_count, fallback_hop_count=fallback_hop_count,
        max_fallback_restarts=MAX_RETRIES, length_continue_retries=0,
        _preflight_compression_blocked=True, _turn_exit_reason="unknown",
    )


def _agent():
    budget = SimpleNamespace(refunds=0)
    budget.refund = lambda: setattr(budget, "refunds", budget.refunds + 1)
    agent = SimpleNamespace(iteration_budget=budget, steered=[])
    agent._drain_pending_redirect = lambda: "last correction"
    agent.steer = agent.steered.append
    return agent


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_single_restart_still_reissues_the_iteration(flag):
    """A lone correction / fallback activation keeps its refund-and-continue contract."""
    agent = _agent()
    verdict = _apply(agent, flag, restart_count=0)
    assert verdict.action == "continue"
    assert (agent.iteration_budget.refunds, verdict.api_call_count) == (1, 0)
    if flag == "restart_with_rebuilt_messages":
        assert verdict._preflight_compression_blocked is False  # still the single consumer


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_back_to_back_restart_refunds_are_bounded(flag):
    """Re-arming the flag every iteration breaks after ``max_retries`` refunds instead of
    refunding forever (the turn ends, so the session turn lease is released)."""
    agent = _agent()
    restart_count, fallback_hop_count, verdicts = 0, 0, []
    while len(verdicts) < MAX_RETRIES + 5 and (not verdicts or verdicts[-1].action != "break"):
        verdicts.append(_apply(agent, flag, restart_count, fallback_hop_count=fallback_hop_count))
        restart_count = verdicts[-1].restart_count
        fallback_hop_count = verdicts[-1].fallback_hop_count
    assert [v.action for v in verdicts] == ["continue"] * MAX_RETRIES + ["break"]
    assert agent.iteration_budget.refunds == MAX_RETRIES
    # The rebuilt path now has its own hop budget; it still stops after max_retries rebuilds
    # rather than the redirect counter, but names the new reason.
    expected_reason = (
        "fallback_chain_exhausted"
        if flag == "restart_with_rebuilt_messages"
        else "redirect_restart_limit_exceeded"
    )
    assert verdicts[-1]._turn_exit_reason == expected_reason
    # The correction that tripped the redirect cap is handed back as the next user turn.
    assert agent.steered == (["last correction"] if flag == "restart_with_redirected_messages" else [])


def _interrupted_agent(tool_interrupt_reason):
    agent = SimpleNamespace(
        _interrupt_requested=True, _tool_interrupt_reason=tool_interrupt_reason, quiet_mode=True,
        _drain_pending_redirect=lambda: None, _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
    )
    return begin_iteration(
        agent, messages=[], conversation_history=[], original_user_message="hi",
        api_call_count=0, interrupted=False, _turn_exit_reason="unknown",
    )


@pytest.mark.parametrize("tool_interrupt_reason, expected", [
    # Human stops keep the historical reason (every ``interrupt()`` category, and a bare flag write).
    ("explicit stop requested", "interrupted_by_user"),
    ("user sent a new message", "interrupted_by_user"),
    (None, "interrupted_by_user"),
    # A producer that named itself via ``tool_reason`` is booked as the issuer (#112647).
    ("cron inactivity watchdog", "interrupted_by_system(cron_inactivity_watchdog)"),
    ("turn liveness watchdog", "interrupted_by_system(turn_liveness_watchdog)"),
])
def test_interrupt_exit_reason_names_the_system_issuer(tool_interrupt_reason, expected):
    """A watchdog abort must not be recorded as a user stop: the exit reason carries the issuer."""
    verdict = _interrupted_agent(tool_interrupt_reason)
    assert (verdict.action, verdict.interrupted, verdict._turn_exit_reason) == ("break", True, expected)


@pytest.mark.parametrize("flag", RESTART_FLAGS)
def test_response_between_restarts_resets_the_bound(flag):
    """#128000: the user answering clarify cards / sending follow-ups while the model works
    redirects once per request, with a response in between. The bound is for requests that
    are cancelled over and over, so a response starts it over instead of the whole turn
    sharing ``max_retries`` restarts."""
    agent = _agent()
    restart_count, actions = 0, []
    for _ in range(3):  # three rounds of max_retries restarts, each followed by a response
        for _ in range(MAX_RETRIES):
            verdict = _apply(agent, flag, restart_count)
            actions.append(verdict.action)
            restart_count = verdict.restart_count
        verdict = _apply(agent, None, restart_count, response=SimpleNamespace())
        assert (verdict.action, verdict.restart_count) == ("fallthrough", 0)
        restart_count = verdict.restart_count
    assert actions == ["continue"] * (3 * MAX_RETRIES)
    assert agent.steered == []


def _apply_fallback(
    agent, *, restart_count: int = 0, fallback_hop_count: int = 0,
    max_fallback_restarts: int = 4, index: int = 0, response=None, rebuild: bool = True,
):
    _retry = TurnRetryState()
    if rebuild:
        _retry.restart_with_rebuilt_messages = True
    return apply_retry_restarts(
        agent, _retry=_retry, response=response, interrupted=False, messages=[],
        conversation_history=[], user_message="hi", api_kwargs={}, current_turn_user_idx=0,
        final_response=None, retry_count=0, max_retries=MAX_RETRIES, api_call_count=1,
        restart_count=restart_count, fallback_hop_count=fallback_hop_count,
        max_fallback_restarts=max_fallback_restarts,
        length_continue_retries=0,
        _preflight_compression_blocked=True, _turn_exit_reason="unknown",
    )


def _fallback_agent(chain_len: int, index: int = 0):
    agent = _agent()
    agent._fallback_chain = [f"route-{i}" for i in range(chain_len)]
    agent._fallback_index = index
    return agent


@pytest.mark.parametrize("trigger,prior_hops", [
    ("invalid_response", 2),
    ("stream_abort", 1),
])
@pytest.mark.parametrize("chain_len", [4, 5, 6])
def test_fallback_cascade_reaches_healthy_next_route(trigger, prior_hops, chain_len):
    """A cascade across the whole chain is not truncated by the redirect budget.

    #26: the reproduced run had already rebuilt 3 times (redirect counter at the cap of
    3) and needed a 4th to reach Beam. Fallback rebuilds are route hops with their own
    budget (the chain length), so the redirect counter staying at 3 must not cut the
    cascade; the healthy next route is reached and the iteration budget is refunded.
    """
    agent = _fallback_agent(chain_len)
    restart_count, hop, verdicts = 3, prior_hops, []
    for _ in range(chain_len - prior_hops):
        verdict = _apply_fallback(
            agent, restart_count=restart_count, fallback_hop_count=hop,
            max_fallback_restarts=chain_len, index=0,
        )
        verdicts.append(verdict)
        restart_count = verdict.restart_count
        hop = verdict.fallback_hop_count
    assert [v.action for v in verdicts] == ["continue"] * (chain_len - prior_hops)
    assert verdicts[-1].fallback_hop_count == chain_len
    assert all(v._preflight_compression_blocked is False for v in verdicts)
    assert agent.iteration_budget.refunds == chain_len - prior_hops
    # The rebuild did not consume a redirect restart or the shared redirect budget.
    assert all(v.restart_count == 3 for v in verdicts)


def test_fallback_rebuild_budget_stops_repeated_same_route():
    """A rebuild armed without advancing the route is a non-progress cycle, not a new hop."""
    agent = _fallback_agent(2)
    verdicts = [
        _apply_fallback(agent, fallback_hop_count=i, max_fallback_restarts=2, index=0)
        for i in range(3)
    ]
    assert [v.action for v in verdicts] == ["continue", "continue", "break"]
    assert verdicts[2]._turn_exit_reason == "fallback_rebuild_limit_exceeded"
    assert verdicts[2].fallback_hop_count == 3
    assert agent.iteration_budget.refunds == 2


def test_fallback_chain_exhausted_is_distinguished_from_repeated_cycle():
    """No eligible route remains → genuine chain exhaustion, reported separately."""
    agent = _fallback_agent(1, index=1)
    verdict = _apply_fallback(agent, fallback_hop_count=1, max_fallback_restarts=1, index=1)
    assert verdict.action == "break"
    assert verdict._turn_exit_reason == "fallback_chain_exhausted"


def test_fallback_rebuild_does_not_consume_redirect_budget():
    """At the redirect cap, a fallback rebuild is still a new route hop and proceeds."""
    agent = _fallback_agent(5)
    verdict = _apply_fallback(
        agent, restart_count=MAX_RETRIES, fallback_hop_count=0,
        max_fallback_restarts=5, index=0,
    )
    assert verdict.action == "continue"
    assert verdict.restart_count == MAX_RETRIES
    assert verdict.fallback_hop_count == 1


def test_response_between_fallback_rebuilds_resets_budget():
    """A response starts the fallback rebuild budget over, as the redirect bound does."""
    agent = _fallback_agent(2)
    first = _apply_fallback(agent, fallback_hop_count=0, max_fallback_restarts=2, index=0)
    second = _apply_fallback(agent, fallback_hop_count=1, max_fallback_restarts=2, index=0)
    assert (first.action, second.action) == ("continue", "continue")
    done = _apply_fallback(
        agent, fallback_hop_count=2, max_fallback_restarts=2, index=0,
        response=SimpleNamespace(), rebuild=False,
    )
    assert (done.action, done.fallback_hop_count) == ("fallthrough", 0)
    third = _apply_fallback(agent, fallback_hop_count=0, max_fallback_restarts=2, index=0)
    assert third.action == "continue"


@pytest.mark.parametrize("cooled_before", [0, 1, 3])
def test_cooling_routes_do_not_shrink_the_fallback_budget(cooled_before):
    """Skipped/cooling routes are not rebuild hops: the budget is the full chain length, so
    reaching a later route after several skips still has hops to spare (#26)."""
    chain_len = 5
    agent = _fallback_agent(chain_len, index=cooled_before)
    verdicts = [
        _apply_fallback(
            agent, fallback_hop_count=i, max_fallback_restarts=chain_len,
            index=cooled_before,
        )
        for i in range(chain_len - cooled_before)
    ]
    assert [v.action for v in verdicts] == ["continue"] * (chain_len - cooled_before)
    assert verdicts[-1].fallback_hop_count == chain_len - cooled_before


def test_loop_wiring_carries_fallback_hop_count_and_pending_tool_result():
    """The loop keeps the hop count across iterations and never drops the pending tool result."""
    from agent.conversation_loop import _LoopState, _run_phase

    agent = _fallback_agent(4)
    pending = {"role": "tool", "tool_call_id": "call-1", "content": "result"}
    state = _LoopState(
        user_message="hi", system_message="sys", moa_config=None, original_user_message="hi",
        conversation_history=[], effective_task_id="t", turn_id="1",
        _should_review_memory=False, _plugin_user_context=None, _ext_prefetch_cache=None,
        messages=[{"role": "user", "content": "hi"}, pending],
        active_system_prompt="sys", current_turn_user_idx=0,
        _preflight_compression_blocked=True, max_compression_attempts=3,
        max_fallback_restarts=4, fallback_hop_count=0, restart_count=MAX_RETRIES,
        api_call_count=1,
    )
    state._retry = TurnRetryState()
    state._retry.restart_with_rebuilt_messages = True
    verdict = _run_phase(apply_retry_restarts, agent, state)
    assert verdict.action == "continue"
    assert (state.fallback_hop_count, state.restart_count) == (1, MAX_RETRIES)
    assert state.messages[1] is pending  # pending tool result preserved, not replayed/duplicated
    assert state._preflight_compression_blocked is False
