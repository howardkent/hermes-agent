"""Identity validation for kanban notify subscriptions (issue #13 / #147522 class B).

Covers write-time validation flagging, hard rejection of impossible slot
combinations, and inheritance self-heal for participant-less rows.
"""
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


GROUP = "-1003333333333"
USER = "111"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task(kanban_home, title="t"):
    with kbc.connect() as conn:
        return kb.create_task(conn, title=title, assignee="worker")


def _subs(task_id):
    with kbc.connect() as conn:
        return kbn.list_notify_subs(conn, task_id)


def test_validate_rejects_thread_id_equal_chat_id():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="discord", chat_id="123", thread_id="123",
        chat_type="group", user_id="u1",
    )
    assert (ok, reason) == (False, "thread_id_equals_chat_id")


def test_validate_rejects_missing_chat_id():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="discord", chat_id="", thread_id=None,
        chat_type="group", user_id="u1",
    )
    assert (ok, reason) == (False, "missing_chat_id")


def test_validate_group_missing_participant_is_flagged():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="telegram", chat_id=GROUP, thread_id=None,
        chat_type="group", user_id=None, user_id_alt=None,
    )
    assert (ok, reason) == (False, "missing_participant")


def test_validate_dm_without_participant_is_ok():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="telegram", chat_id="123", thread_id=None,
        chat_type="dm", user_id=None, user_id_alt=None,
    )
    assert (ok, reason) == (True, "ok")


def test_validate_shared_session_without_participant_is_ok():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="discord", chat_id="chan", thread_id="thr",
        chat_type="group", user_id=None,
        delivery_metadata={"shared_session": True},
    )
    assert (ok, reason) == (True, "ok")


def test_validate_detached_route_without_participant_is_ok():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="discord", chat_id="chan", thread_id=None,
        chat_type="group", user_id=None,
        delivery_metadata={"detached_route": True},
    )
    assert (ok, reason) == (True, "ok")


def test_validate_home_channel_without_participant_is_ok():
    ok, reason = kbn.validate_notify_sub_identity(
        platform="telegram", chat_id="chan", thread_id=None,
        chat_type="group", user_id=None,
        delivery_metadata={"home_channel": True},
    )
    assert (ok, reason) == (True, "home_channel_no_participant")


def test_add_notify_sub_flags_thread_id_equal_chat_id(kanban_home):
    """thread_id == chat_id is flagged for audit (AC-I1); wake normalises delivery."""
    tid = _task(kanban_home)
    with kbc.connect() as conn:
        kbn.add_notify_sub(conn, task_id=tid, platform="discord", chat_id="123",
                           thread_id="123", chat_type="group", user_id="u1")
        subs = kbn.list_notify_subs(conn, tid)
    assert len(subs) == 1
    # Row is preserved (route-gate/legacy compat) but flagged.
    assert subs[0]["thread_id"] == "123"
    assert subs[0]["delivery_metadata"]["identity_validation"] == "thread_id_equals_chat_id"


def test_add_notify_sub_flags_missing_participant_on_group(kanban_home):
    tid = _task(kanban_home)
    with kbc.connect() as conn:
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=None, user_id_alt=None)
        subs = kbn.list_notify_subs(conn, tid)
    assert len(subs) == 1
    assert subs[0]["delivery_metadata"]["identity_validation"] == "missing_participant"


def test_add_notify_sub_accepts_group_with_participant(kanban_home):
    tid = _task(kanban_home)
    with kbc.connect() as conn:
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=USER)
        subs = kbn.list_notify_subs(conn, tid)
    assert len(subs) == 1
    assert subs[0]["delivery_metadata"].get("identity_validation") == "ok"


def test_add_notify_sub_backfill_preserves_existing_user(kanban_home):
    tid = _task(kanban_home)
    with kbc.connect() as conn:
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=USER)
        # Re-subscribe without user_id should not clear it.
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=None)
        subs = kbn.list_notify_subs(conn, tid)
    assert subs[0]["user_id"] == USER
    assert subs[0]["delivery_metadata"].get("identity_validation") == "ok"


def test_inherit_notify_subs_self_heals_missing_participant(kanban_home):
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = kb.create_task(conn, title="child", assignee="worker")
        # Legacy parent row missing participant.
        kbn.add_notify_sub(conn, task_id=parent, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=None, user_id_alt=None)
        # Fix parent identity (simulates later re-subscribe).
        conn.execute("UPDATE kanban_notify_subs SET user_id=? WHERE task_id=?", (USER, parent))
        kb._inherit_notify_subs(conn, child, [parent])
        subs = kbn.list_notify_subs(conn, child)
    assert len(subs) == 1
    # inherited row got the participant copied over by self-heal
    assert subs[0]["user_id"] == USER


def test_inherit_notify_subs_flags_still_missing_participant(kanban_home):
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = kb.create_task(conn, title="child", assignee="worker")
        kbn.add_notify_sub(conn, task_id=parent, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=None, user_id_alt=None)
        kb._inherit_notify_subs(conn, child, [parent])
        subs = kbn.list_notify_subs(conn, child)
    assert len(subs) == 1
    assert subs[0]["user_id"] is None
    assert subs[0]["delivery_metadata"]["identity_validation"] == "inherited_missing_participant"

def test_inherit_notify_subs_self_heal_clears_stale_missing_flag(kanban_home):
    """Self-heal fills participant and must also clear stale missing_participant flag."""
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = kb.create_task(conn, title="child", assignee="worker")
        # Child already has a flagged row (missing participant) from a prior inheritance.
        kbn.add_notify_sub(conn, task_id=child, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=None, user_id_alt=None)
        subs = kbn.list_notify_subs(conn, child)
        assert subs[0]["delivery_metadata"]["identity_validation"] == "missing_participant"
        # Parent later gains a valid participant.
        kbn.add_notify_sub(conn, task_id=parent, platform="telegram", chat_id=GROUP,
                           chat_type="group", user_id=USER)
        kb._inherit_notify_subs(conn, child, [parent])
        subs = kbn.list_notify_subs(conn, child)
    assert len(subs) == 1
    assert subs[0]["user_id"] == USER
    assert subs[0]["delivery_metadata"]["identity_validation"] == "ok"



def test_resolve_participant_for_target_dm_returns_noop():
    uid, alt, reason = kc.resolve_participant_for_target("telegram", "123", chat_type="dm")
    assert (uid, alt, reason) == (None, None, "dm")


def test_resolve_participant_for_target_shared_session():
    uid, alt, reason = kc.resolve_participant_for_target(
        "discord", "chan", chat_type="group", delivery_metadata={"shared_session": True})
    assert (uid, alt, reason) == (None, None, "shared_session")
