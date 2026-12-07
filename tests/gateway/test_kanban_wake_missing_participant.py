"""Wake-time fail-closed for participant-less group subscriptions (issue #13 / #147522).

The notifier must refuse to wake when a non-DM, non-shared-session row has no
participant identity, to prevent forking a participant-less session.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

from gateway.config import Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.wake import WakeNotAccepted
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


GROUP = "-1003333333333"
USER = "111"


class UnscopedAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


def _runner(adapter, platform=Platform.TELEGRAM):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {platform: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.multiplex_profiles = False
    return runner


async def _one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _completed_subscription(**sub_kwargs):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="wake missing participant", assignee="worker",
                             session_id="origin-session")
        sub_kwargs.setdefault("delivery_mode", "notify+wake")
        kbn.add_notify_sub(conn, task_id=tid, **sub_kwargs)
        kb.complete_task(conn, tid, summary="done")
        return tid
    finally:
        conn.close()


def test_group_wake_missing_participant_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-missing.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id=GROUP, chat_type="group",
                            user_id=None, user_id_alt=None)

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    # No wake injection should have happened.
    assert adapter.handled == []


def test_group_wake_with_participant_delivers(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-ok.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id=GROUP, chat_type="group",
                            user_id=USER)

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.handled) == 1
    source = adapter.handled[0].source
    assert source.user_id == USER
    assert source.chat_id == GROUP


def test_dm_wake_without_participant_is_allowed(tmp_path, monkeypatch):
    """DMs don't need a participant to route correctly."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-dm.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id="12345", chat_type="dm",
                            user_id=None)

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.handled) == 1
    assert adapter.handled[0].source.chat_type == "dm"


def test_shared_session_without_participant_is_allowed(tmp_path, monkeypatch):
    """Shared-session group chats intentionally have no per-user key."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-shared.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id=GROUP, chat_type="group",
                            user_id=None,
                            delivery_metadata={"shared_session": True})

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.handled) == 1

def test_home_channel_without_participant_is_delivered(tmp_path, monkeypatch):
    """Dashboard home-channel rows are shared broadcasts (no participant)."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-home.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id=GROUP, chat_type="group",
                            user_id=None,
                            delivery_metadata={"home_channel": True,
                                               "identity_validation": "home_channel_no_participant"})

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.handled) == 1
    assert adapter.handled[0].source.chat_id == GROUP


def test_detached_route_without_participant_is_delivered(tmp_path, monkeypatch):
    """Detached routes short-circuit build_session_key; they need no participant."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "wake-detached.db"))
    kb.init_db()
    _completed_subscription(platform="telegram", chat_id=GROUP, chat_type="group",
                            user_id=None,
                            delivery_metadata={"detached_route": "agent:main:detached:deadbeef",
                                               "route_kind": "detached"})

    adapter = UnscopedAdapter()
    asyncio.run(_one_notifier_tick(monkeypatch, _runner(adapter)))

    assert len(adapter.handled) == 1

