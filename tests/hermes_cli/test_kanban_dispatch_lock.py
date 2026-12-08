"""Tests for the kanban dispatcher single-writer lock (issue #35240).

A ``hermes gateway run --replace`` / ``gateway restart`` from a shell on a
systemd/launchd host can leave an orphan dispatcher that escapes the
service cgroup, survives ``systemctl restart``, and becomes a second
long-lived writer on the same ``kanban.db`` — the documented root cause of
multi-writer SQLite WAL corruption. ``dispatch_once`` now wraps each tick in
a non-blocking, board-scoped dispatch lock so two dispatchers can never run
a reclaim/spawn/write tick concurrently. The losing dispatcher returns an
empty ``DispatchResult`` with ``skipped_locked=True`` and does no DB writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def test_estop_blocks_cli_dispatch_and_daemon(conn, monkeypatch, capsys):
    from threading import Event

    from agent import estop
    from hermes_cli import kanban_ops

    task_id = kb.create_task(conn, title="queued work", assignee="default")
    spawns = []
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, *args, **kwargs: spawns.append(task.id))
    estop.engage()
    args = SimpleNamespace(dry_run=False, max=None, json=True)
    assert kanban_ops._cmd_dispatch(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["spawned"] == [] and output["paused"] is True
    stop = Event()
    kbd.run_daemon(interval=0, stop_event=stop, on_tick=lambda result: stop.set())
    assert spawns == []
    assert kb.get_task(conn, task_id).status == "ready"
    estop.disengage()
    assert [row[0] for row in kbd.dispatch_once(conn).spawned] == [task_id]


def test_estop_between_claim_and_spawn_keeps_original_lane(conn, monkeypatch):
    from agent import estop
    from hermes_cli import kanban_db_workspace as kbw

    task_id = kb.create_task(conn, title="work staged for dispatch", assignee="default")
    real_resolve = kbw.resolve_workspace

    def pause_after_claim(task, **kwargs):
        assert task.current_run_id is not None
        estop.engage()
        return real_resolve(task, **kwargs)

    spawns = []
    monkeypatch.setattr(kbw, "resolve_workspace", pause_after_claim)
    result = kbd.dispatch_once(conn, spawn_fn=lambda task, *args, **kwargs: spawns.append(task.id))
    assert spawns == []
    assert result.spawned == []
    task = kb.get_task(conn, task_id)
    assert task.status == "ready"
    assert task.current_run_id is None
    assert task.consecutive_failures == 0
    estop.disengage()
    monkeypatch.setattr(kbw, "resolve_workspace", real_resolve)
    assert [row[0] for row in kbd.dispatch_once(conn, spawn_fn=lambda *args: None).spawned] == [task_id]


def test_admin_can_recover_interrupted_review_while_estop_holds_dispatch(conn, monkeypatch):
    from agent import estop

    task_id = kb.create_task(conn, title="implemented work", assignee="writer")
    assert kb.request_review(conn, task_id, reviewer="default")
    run = kb.claim_review_task(conn, task_id)
    estop.engage()
    assert kb.reclaim_task(conn, task_id, reason="worker exited")
    result = kbd.dispatch_once(conn, spawn_fn=lambda *args: pytest.fail("launched during ESTOP"))
    assert result.paused
    assert kb.get_task(conn, task_id).status == "review"
    assert kb.get_task(conn, task_id).assignee == run.assignee
    estop.disengage()
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    assert [row[0] for row in kbd.dispatch_once(conn, spawn_fn=lambda *args: None).spawned] == [task_id]


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c




def test_held_lock_skips_the_tick_without_writes(conn):
    """While another holder owns the board lock, dispatch_once must skip and
    must NOT invoke spawn_fn (no DB writes happen on a skipped tick)."""
    kb.create_task(conn, title="t", assignee="w")
    db_path = kb.kanban_db_path(board="default")

    spawn_calls: list = []

    def spy_spawn(task, workspace_path, board=None):
        spawn_calls.append(getattr(task, "id", task))
        return 999999

    # Hold the lock, then attempt a contended tick.
    with kbc._dispatch_tick_lock(db_path) as held:
        assert held is True  # we genuinely acquired it
        result = kbd.dispatch_once(conn, spawn_fn=spy_spawn)

    assert result.skipped_locked is True
    assert result.spawned == []
    assert spawn_calls == [], "spawn_fn must not run while the tick is locked out"




def test_lock_is_board_scoped(conn):
    """Holding board A's dispatch lock must not block a tick on board B —
    distinct boards have distinct DB files and tick independently."""
    db_default = kb.kanban_db_path(board="default")
    db_other = db_default.with_name("other-board-kanban.db")

    # Two different lock files → both acquirable simultaneously.
    with kbc._dispatch_tick_lock(db_default) as held_a:
        assert held_a is True
        with kbc._dispatch_tick_lock(db_other) as held_b:
            assert held_b is True, "a lock on a different board must be independent"


