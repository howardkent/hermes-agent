"""ACP free-limit arming: misspelled/variant spellings must arm the shared reset."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from agent.error_classifier import ClassifiedError, FailoverReason
from agent.turn_api_error import handle_api_error


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "opencode-go"
    model = "glm-5"
    base_url = "https://opencode.ai/zen/go/v1"
    api_key = "sk-test"
    _fallback_chain = []
    _fallback_index = 0
    _credential_pool = None
    _openrouter_free_limit_reset_at = None
    _acp_free_limit_reset_at = None

    def _recover_with_credential_pool(self, **kwargs):
        return False, kwargs.get("has_retried_429", False)

    def __getattr__(self, name):
        return lambda *a, **k: None


def _run(api_error_msg, *, ec=None):
    agent = _Agent()
    err = Exception(api_error_msg)
    classified = ClassifiedError(
        reason=FailoverReason.rate_limit, status_code=429,
        provider=agent.provider, model=agent.model, message=api_error_msg,
        retryable=True, should_fallback=True,
        error_context=ec or {},
    )
    retry = SimpleNamespace(
        image_shrink_retry_attempted=True,
        reasoning_mandatory_retry_visit=None,
        provider_stale_refresh_attempted=True,
        primary_recovery_attempted=False,
        restart_with_redirected_messages=False,
        has_retried_429=False,
    )
    with patch("agent.turn_api_error.classify_api_error", return_value=classified), \
         patch("agent.turn_api_error.recover_before_classification", return_value=(False, "")), \
         patch("agent.interpreter_shutdown.interpreter_shutting_down", return_value=False):
        verdict = handle_api_error(
            agent, api_error=err, _retry=retry, thinking_spinner=None,
            messages=[], api_messages=[], api_kwargs={}, system_message="",
            active_system_prompt="", conversation_history=[], approx_tokens=0,
            retry_count=0, max_retries=1, compression_attempts=0,
            max_compression_attempts=1, api_call_count=1, api_request_id="r",
            api_start_time=0.0, effective_task_id="t", turn_id="u",
        )
    return agent, verdict


def test_acp_failure_misspelled_free_limit_arms_reset():
    """_is_acp_failure True but message spelling differs -> else arm fires."""
    agent, _ = _run(
        "OpenCode ACP: FreeUsageLimitError",
        ec={"allowance_scope": "acp_free_usage"},
    )
    assert isinstance(agent._acp_free_limit_reset_at, float)
    assert agent._acp_free_limit_reset_at > 0
