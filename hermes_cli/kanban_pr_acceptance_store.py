"""Persist acceptance with the same ownership snapshot as the terminal write."""
from __future__ import annotations

import sqlite3

from hermes_cli.kanban_db_connect import write_txn
from hermes_cli.kanban_pr_acceptance import (
    _PR, _SHA, _collect_acceptance, _external_context_current, _kanban_review_acceptance_basis, _native_review_present,
)


def _snapshot(conn, task_id):
    row = conn.execute("SELECT current_run_id, status, completion_contract FROM tasks WHERE id=?", (task_id,)).fetchone()
    return tuple(row) if row else None


def prepare_acceptance(conn, task_id, expected_run_id, metadata, *, native_review=None):
    snapshot = _snapshot(conn, task_id)
    if snapshot is None:
        return False
    run_id, status, contract = snapshot
    if not contract or contract == "local-only":
        return None
    if status not in {"running", "ready", "blocked", "review"} or (expected_run_id is not None and run_id != expected_run_id):
        return False
    published_pr = metadata.get("published_pr") if isinstance(metadata, dict) else None
    match = _PR.fullmatch(published_pr) if isinstance(published_pr, str) else None
    # Publication binds once. Retrying cannot replace the task's PR with a green sibling.
    if match and contract == match[1]:
        with write_txn(conn):
            if _snapshot(conn, task_id) != snapshot:
                return False
            conn.execute("UPDATE tasks SET completion_contract=? WHERE id=?", (published_pr, task_id))
        snapshot = (run_id, status, published_pr)
        contract = published_pr
    # The assignee profile's gh login owns the repo: acceptance must not run as
    # the ambient login of whichever process completes the card (#122689).
    assignee = conn.execute("SELECT assignee FROM tasks WHERE id=?", (task_id,)).fetchone()["assignee"]
    evidence = metadata.get("local_ci_evidence") if isinstance(metadata, dict) else None
    local_acceptance_task_id = None
    if isinstance(metadata, dict):
        local_acceptance_task_id = (metadata.get("local_acceptance_task_id")
                                    or metadata.get("local_acceptance_card")
                                    or metadata.get("evidence_task_id"))
    return snapshot, _collect_acceptance(
        contract, published_pr, assignee, local_ci_evidence=evidence,
        conn=conn, local_acceptance_task_id=local_acceptance_task_id, native_review=native_review, review_subject=task_id,
    ), native_review


def record_acceptance(conn, task_id, acceptance):
    """Called under complete_task's write_txn, before its terminal UPDATE."""
    from hermes_cli.kanban_db import _append_event
    snapshot, receipt, native_review = acceptance
    if _snapshot(conn, task_id) != snapshot:
        return False
    if not _review_still_current(conn, receipt, native_review=native_review):
        _mark_superseded(receipt)
    _append_event(conn, task_id, "pr_acceptance", receipt, run_id=snapshot[0])
    if not receipt["ok"]:
        detail = f"PR acceptance {receipt['classification']}: {receipt.get('detail', '')} {receipt['recovery']}"
        conn.execute("UPDATE tasks SET last_failure_error=? WHERE id=?", (detail, task_id))
    return receipt["ok"]


def _review_still_current(conn, receipt, *, native_review=None):
    basis = receipt.get("acceptance_basis")
    if not receipt.get("ok") or not basis:
        return True
    if basis["kind"] == "independent_accept":
        # The GitHub verdict is remote; a linked local evidence card can still
        # have changed while reading it, so check the local state under CAS.
        return not _native_review_present(conn, basis.get("github_evidence_task_id"), linked=True)
    if basis["kind"] == "operator_authorised_review":
        return _external_context_current(conn, basis["review_task_id"], basis)
    return basis == _kanban_review_acceptance_basis(
        conn, basis["review_task_id"], basis["pr_url"], basis["head_sha"],
        basis["policy_base_sha"], native_review=native_review,
        eligible_profiles=tuple(basis["eligible_reviewer_profiles"]),
    )


def _mark_superseded(receipt):
    receipt.update(ok=False, classification="stale", detail="Independent review was superseded before recording.")


def record_local_acceptance(conn, task_id, *, pr_url, head_sha, local_ci_evidence,
                           assignee=None, profile_home=None):
    """Record local checks against the latest independently reviewed artifact.

    Optional profile_home is kept for compatibility with the CLI and test
    callers; the normal collector resolves the assignee's credential scope.
    """
    from hermes_cli.kanban_db import _append_event

    receipt = {"ok": False, "classification": "missing", "head_sha": head_sha,
               "pr_url": pr_url, "checks": []}
    snapshot = _snapshot(conn, task_id)
    row = conn.execute("SELECT completion_contract, assignee FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None:
        receipt["detail"] = "Evidence task not found."
        return receipt
    if row["completion_contract"] and row["completion_contract"] != "local-only":
        receipt["detail"] = "Record local evidence on the governed review card before PR completion."
        return receipt
    match = _PR.fullmatch(pr_url or "")
    if not match or not isinstance(head_sha, str) or not _SHA.fullmatch(head_sha):
        receipt["detail"] = "Invalid pr_url or head_sha."
        return receipt
    receipt = _collect_acceptance(
        pr_url, pr_url, assignee or row["assignee"], local_ci_evidence=local_ci_evidence,
        conn=conn, local_acceptance_task_id=task_id, profile_home=profile_home,
    )
    if (not receipt["ok"] or receipt["head_sha"] != head_sha
            or receipt["classification"] not in {"no_required_checks", "ci_unavailable"}):
        if receipt["ok"]:
            receipt.update(ok=False, classification="stale", detail="Local evidence does not match current acceptance.")
        return receipt
    try:
        with write_txn(conn):
            if _snapshot(conn, task_id) != snapshot or not _review_still_current(conn, receipt):
                _mark_superseded(receipt)
            else:
                _append_event(conn, task_id, "pr_acceptance", receipt)
    except sqlite3.Error:
        receipt.update(ok=False, classification="infra", detail="Could not persist local acceptance.")
    return receipt
