"""OpenCode Go 429s: a plan-window wall benches the key, a per-model upstream throttle does not."""

from __future__ import annotations

import httpx
import openai
import pytest

import tools.schemas  # registers the bundled provider profiles
from agent import auxiliary_client as ac
from agent.error_classifier import FailoverReason, classify_api_error

_UPSTREAM = {"error": {"type": "server_error",
                       "message": "Upstream request failed: Rate limit exceeded. Please try again later."}}
_PLAN_WALL = {"type": "error", "error": {"type": "GoUsageLimitError", "message": "Go usage limit exceeded"},
              "metadata": {"workspace": "wrk_mock", "limitName": "weekly"}}


def _go_429(body: dict) -> openai.RateLimitError:
    resp = httpx.Response(429, json=body, request=httpx.Request("POST", "https://opencode.ai/zen/go/v1/chat/completions"))
    return openai.RateLimitError(f"Error code: 429 - {body}", response=resp, body=body)


@pytest.mark.parametrize("body, reason", [
    (_UPSTREAM, FailoverReason.upstream_rate_limit),
    (_PLAN_WALL, FailoverReason.billing),  # quota wall: benches the key and rotates
])
def test_go_429_classification_separates_model_throttle_from_plan_wall(body, reason):
    verdict = classify_api_error(_go_429(body), provider="opencode-go", model="mock-model")
    assert verdict.reason == reason
    assert verdict.should_fallback is True


@pytest.mark.parametrize("body, benches", [(_UPSTREAM, False), (_PLAN_WALL, True)])
def test_auxiliary_pool_recovery_keeps_key_on_model_throttle(monkeypatch, body, benches):
    class _StubPool:
        def __init__(self):
            self.rotate_calls = []

        def has_credentials(self):
            return True

        def mark_exhausted_and_rotate(self, **kwargs):
            self.rotate_calls.append(kwargs)
            return object()

    pool = _StubPool()
    monkeypatch.setattr(ac, "load_pool", lambda provider: pool)
    monkeypatch.setattr(ac, "_evict_cached_clients", lambda provider: None)
    assert ac._recover_provider_pool("opencode-go", _go_429(body), failed_api_key="sk-mock") is benches
    assert len(pool.rotate_calls) == (1 if benches else 0)


_GENERIC_429 = {"error": {"type": "server_error", "message": "Rate limit exceeded. Please try again later."}}


@pytest.mark.parametrize("model", ["beam-contributor", "muse-spark-1.x-contributor"])
def test_go_generic_429_on_contributor_lane_scopes_to_free_lane(model):
    verdict = classify_api_error(_go_429(_GENERIC_429), provider="opencode-go", model=model)
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_fallback is True
    assert (verdict.error_context or {}).get("allowance_scope") == "go_free_lane"
    # Must NOT be the paid-subscription wall scope.
    assert (verdict.error_context or {}).get("allowance_free_exempt") is not True


def test_go_generic_429_on_paid_model_falls_through():
    """Generic 429 on a paid/non-free model has no known scope - fail closed to generic classifier."""
    verdict = classify_api_error(_go_429(_GENERIC_429), provider="opencode-go", model="glm-5")
    # Without a known scope, classifier returns generic rate_limit (fail-closed at pool level),
    # not the free-lane billing scope.
    assert (verdict.error_context or {}).get("allowance_scope") != "go_free_lane"


def test_go_usage_limit_still_scopes_paid_subscription_not_free_lane():
    verdict = classify_api_error(_go_429(_PLAN_WALL), provider="opencode-go", model="glm-5")
    assert verdict.reason == FailoverReason.billing
    assert (verdict.error_context or {}).get("allowance_scope") == "go_subscription_paid"
    assert (verdict.error_context or {}).get("allowance_free_exempt") is True


# --- Task 3: focused semantics tests (peak-hermes #5) ---

import time as _time

from agent.credential_pool import PooledCredential, STATUS_EXHAUSTED
from agent.credential_pool_model_cooldowns import (
    cooldown_blocks_model,
    _is_structurally_free_model,
)


def _entry_with_cooldown(scope_key, until, *, status=None, last_error_code=None, free_exempt=False):
    cooldowns = {scope_key: until}
    if free_exempt:
        cooldowns[f"{scope_key}:free_exempt"] = until
    return PooledCredential(
        provider="opencode-go",
        id="test",
        label="test",
        auth_type="api_key",
        priority=0,
        source="manual",
        access_token="sk-test",
        last_status=status,
        last_error_code=last_error_code,
        model_cooldowns=cooldowns,
    )


def test_generic_429_contributor_lane_does_not_block_paid_go_or_zen_payg():
    """(a) generic 429 on contributor lane -> go_free_lane blocks only structurally free models."""
    now = _time.time()
    until = now + 3600
    entry = _entry_with_cooldown("allowance:go_free_lane", until)

    # Free/contributor lanes blocked
    assert cooldown_blocks_model(entry, "beam-contributor", now=now) is True
    assert cooldown_blocks_model(entry, "muse-spark-1.x-contributor", now=now) is True
    assert cooldown_blocks_model(entry, "some-model:free", now=now) is True

    # Paid Go models NOT blocked
    for paid in ("glm-5.3-flash", "step-5", "kimi-k3", "grok-4.7", "muse-spark"):
        assert cooldown_blocks_model(entry, paid, now=now) is False, paid

    # Zen PAYG (non-free, non-contributor) NOT blocked
    assert cooldown_blocks_model(entry, "gemini-3-flash", now=now) is False
    assert cooldown_blocks_model(entry, "claude-sonnet-4", now=now) is False


def test_go_usage_limit_blocks_paid_go_not_free():
    """(b) GoUsageLimitError (go_subscription_paid, free_exempt) blocks paid Go, not free routes."""
    now = _time.time()
    until = now + 3600
    entry = _entry_with_cooldown("allowance:go_subscription_paid", until, free_exempt=True)

    # Paid Go/subscription models blocked
    for paid in ("glm-5.3-flash", "step-5", "kimi-k3", "grok-4.7", "muse-spark"):
        assert cooldown_blocks_model(entry, paid, now=now) is True, paid

    # Structurally free routes remain selectable
    assert cooldown_blocks_model(entry, "beam-contributor", now=now) is False
    assert cooldown_blocks_model(entry, "mimo-v2.5-free", now=now) is False
    assert cooldown_blocks_model(entry, "stealth/some-model", now=now) is False


def test_is_structurally_free_model_recognises_contributor():
    """(c) _is_structurally_free_model recognises -contributor suffix."""
    assert _is_structurally_free_model("beam-contributor") is True
    assert _is_structurally_free_model("muse-spark-1.x-contributor") is True
    assert _is_structurally_free_model("opencode-go/beam-contributor") is True
    # existing structural free patterns still recognized
    assert _is_structurally_free_model("foo:free") is True
    assert _is_structurally_free_model("stealth/bar") is True
    assert _is_structurally_free_model("x-free") is True
    # paid models are not structurally free
    assert _is_structurally_free_model("glm-5.3-flash") is False
    assert _is_structurally_free_model("muse-spark") is False
    assert _is_structurally_free_model(None) is False
    assert _is_structurally_free_model("") is False


def test_unknown_scope_still_fails_closed():
    """(d) Unknown allowance scope fails closed (blocks non-free; blocks all without free_exempt)."""
    now = _time.time()
    until = now + 3600

    # Unknown scope, no free_exempt: blocks everything (fail closed)
    entry = _entry_with_cooldown("allowance:mystery_scope", until, free_exempt=False)
    assert cooldown_blocks_model(entry, "glm-5.3-flash", now=now) is True
    assert cooldown_blocks_model(entry, "beam-contributor", now=now) is True

    # Unknown scope with free_exempt: blocks non-free, allows structural free
    entry_exempt = _entry_with_cooldown("allowance:mystery_scope", until, free_exempt=True)
    assert cooldown_blocks_model(entry_exempt, "glm-5.3-flash", now=now) is True
    assert cooldown_blocks_model(entry_exempt, "beam-contributor", now=now) is False
