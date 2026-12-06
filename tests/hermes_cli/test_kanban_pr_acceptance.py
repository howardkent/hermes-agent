"""PR acceptance lifecycle invariants with real SQLite and a local GitHub HTTP contract."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect

PR = "https://github.com/acme/repo/pull/7"
BILLING = ("The job was not started because recent account payments have failed or your spending "
           "limit needs to be increased. Please check the 'Billing & plans' section in your settings")
NO_HOSTED_RUNNER = "The job was not acquired by Runner of type hosted even after multiple attempts"


@pytest.fixture
def github(tmp_path, monkeypatch):
    state = {"conclusion": "success", "head": "a" * 40, "reads": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"].append(self.path)
            sha = state["head"]
            for segment, error in state.get("read_errors", {}).items():
                if segment in self.path:
                    self.send_error(*error)
                    return
            if self.path.startswith("/repos/acme/repo/contents/.github/peak-ci-review-families.json"):
                # Trusted base policy read; fail-closed in production when absent.
                value = state.get("family_policy", {
                    "families": {
                        "10": "implementer-family",
                        "20": "reviewer-family",
                    }
                })
            elif self.path == "/graphql":
                contexts = [("required", 15368)] if not state.get("no_required") else []
                if state.get("second_required"):
                    contexts.append(("second", 15368))
                value = {"data": {"repository": {"pullRequest": {
                    "headRefOid": sha, "baseRefName": "main", "state": "MERGED" if state.get("merged") else "OPEN",
                    "baseRef": {"branchProtectionRule": {"requiredStatusChecks": [
                        {"context": name, "app": {"databaseId": app_id}} for name, app_id in contexts]}}}}}}
            elif self.path == "/repos/acme/repo/commits/" + "e" * 40:
                value = {"sha": "e" * 40, "parents": [{"sha": state.get("merged_base", "c" * 40)}]}
            elif "/contents/.github/peak-review-allowed-signers" in self.path:
                import base64
                signers = state.get("review_signers")
                if not signers:
                    self.send_error(404)
                    return
                value = {"encoding": "base64", "content": base64.b64encode(signers.encode()).decode()}
            elif self.path == "/repos/acme/repo/git/ref/heads/main":
                bases = state.get("base_ref_sequence")
                value = state.get("branch_ref_response", {"ref": "refs/heads/main", "object": {
                    "sha": bases.pop(0) if bases else state.get("base_ref", "c" * 40)}})
            elif "/rules/branches/" in self.path:
                value = [[]]
            elif self.path.endswith(("/check-runs/42/annotations?per_page=100",
                                     "/check-runs/43/annotations?per_page=100")):
                value = [state.get("annotations", [{"path": ".github", "annotation_level": "failure",
                                                    "message": BILLING}])]
            elif self.path in {"/repos/acme/repo/actions/jobs/42", "/repos/acme/repo/actions/jobs/43"}:
                job_id = int(self.path.rsplit("/", 1)[1])
                value = {"id": job_id, "run_id": 23, "head_sha": state.get("job_sha", sha),
                         "name": "required" if job_id == 42 else "second",
                         "status": "completed", "conclusion": state["conclusion"],
                         "runner_id": state.get("runner_id", 0),
                         "runner_name": "", "steps": state.get("steps", []),
                         "check_run_url": f"https://api.github.com/repos/acme/repo/check-runs/{job_id}"}
            elif self.path == "/repos/acme/repo/actions/jobs/41":
                value = {"id": 41, "run_id": 23, "head_sha": sha, "name": "required", "status": "completed",
                         "conclusion": "failure", "runner_id": 99, "runner_name": "runner",
                         "steps": [{"name": "Tests", "conclusion": "failure"}],
                         "check_run_url": "https://api.github.com/repos/acme/repo/check-runs/41"}
            elif "/check-runs" in self.path:
                run = {"id": 42, "name": "required", "head_sha": sha,
                       "app": {"id": 15368}, "status": "in_progress" if state["conclusion"] == "pending" else "completed", "conclusion": state["conclusion"],
                       "html_url": "https://github.com/acme/repo/actions/runs/42"}
                if state.get("stale"):
                    run["head_sha"] = "b" * 40
                if state.get("actions"):
                    run["app"]["slug"] = "github-actions"
                    run["details_url"] = "https://github.com/acme/repo/actions/runs/23/job/42"
                    run["output"] = {"annotations_count": 1}
                runs = [] if state.get("missing") else [run]
                if state.get("second_required"):
                    runs.append({**run, "id": 43, "name": "second",
                                 "conclusion": state.get("second_conclusion", "pending"),
                                 "details_url": "https://github.com/acme/repo/actions/runs/23/job/43"})
                if "filter=all" in self.path:
                    runs += state.get("history", [])
                value = [{"total_count": 100 + len(runs), "check_runs": [
                    {**run, "id": 1000 + i, "name": "optional", "conclusion": "skipped"}
                    for i in range(100)]}, {"total_count": 100 + len(runs), "check_runs": runs}]
                if state.get("race"):
                    state["race"]()
                if state.get("head_change"):
                    state["head"] = "b" * 40
            elif "/statuses" in self.path:
                value = [[]]
            elif self.path == "/repos/acme/repo/pulls/7/reviews?per_page=100":
                value = [state.get("reviews", [])]
            elif "/pulls/" in self.path:
                value = {"head": {"sha": sha}, "base": {"ref": "main", "sha": "c" * 40,
                         "repo": {"default_branch": state.get("default_branch", "main")}},
                         "user": {"id": 10},
                         "state": "closed" if state.get("merged") else "open",
                         "merged": bool(state.get("merged"))}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            if isinstance(value, dict) and value.get("merged"):
                value["merge_commit_sha"] = "e" * 40
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport sys,urllib.request\n"
                  f"u='http://127.0.0.1:{server.server_port}/'+sys.argv[2]\n"
                  "try:\n    print(urllib.request.urlopen(u).read().decode())\n"
                  "except urllib.error.HTTPError as exc:\n"
                  "    sys.exit(f'HTTP {exc.code} {exc.reason}')\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    from pathlib import Path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    # Fixture credentials are served only by the loopback test transport.
    from hermes_cli import kanban_pr_acceptance
    monkeypatch.setattr(kanban_pr_acceptance, "_assignee_profile_home", lambda _profile: None)
    for profile in ("implementer", "reviewer"):
        directory = tmp_path / ".hermes" / "profiles" / profile
        directory.mkdir(parents=True)
        (directory / "config.yaml").write_text("{}\n", encoding="utf-8")
    kb.init_db()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.platforms("linux")
def test_pr_completion_requires_current_required_evidence(github):
    with connect() as conn:
        for conclusion in ("failure", "pending", "cancelled", "timed_out", "action_required", "neutral", "skipped", None, "success"):
            github.update(conclusion=conclusion, head="a" * 40)
            tid = kb.create_task(conn, title="Publish", completion_contract="acme/repo")
            ok = kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert ok is (conclusion == "success")
            task = kb.get_task(conn, tid)
            assert (task.status == "done") is ok
            receipts = [json.loads(r[0]) for r in conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
            assert receipts and receipts[-1]["head_sha"] == "a" * 40
            if not ok:
                assert task.status in {"running", "ready", "blocked", "review"}
                assert "retry" in receipts[-1]["recovery"]
                assert receipts[-1]["checks"][0]["id"] == 42
        for fault in ("missing", "stale", "head_change"):
            github.update(conclusion="success", head="a" * 40)
            github[fault] = True
            tid = kb.create_task(conn, title=fault, completion_contract="acme/repo")
            assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).status != "done"
            github.pop(fault)
        # Omission and a sibling repository cannot downgrade the stored declaration.
        tid = kb.create_task(conn, title="publish", completion_contract="acme/repo")
        assert not kb.complete_task(conn, tid, summary="local green")
        assert not kb.complete_task(conn, tid, result="done", metadata={"published_pr": "https://github.com/other/repo/pull/7"})
        before = len(github["requests"])
        local = kb.create_task(conn, title="local", completion_contract="local-only")
        assert kb.complete_task(conn, local, summary="https://github.com/acme/repo/pull/7 is background context")
        assert len(github["requests"]) == before


@pytest.mark.platforms("linux")
def test_acceptance_receipts_and_terminal_write_share_run_ownership(github):
    with connect() as conn:
        for conclusion in ("success", "failure"):
            tid = kb.create_task(conn, title="race", completion_contract="acme/repo")
            owner = kb.claim_task(conn, tid)
            run_id = owner.current_run_id
            def reclaim():
                with connect() as rival:
                    assert kb.block_task(rival, tid, reason="Reassigned during acceptance")
                    assert kb.unblock_task(rival, tid)
                    github["replacement"] = kb.claim_task(rival, tid).current_run_id
            github.update(conclusion=conclusion, race=reclaim)
            assert not kb.complete_task(conn, tid, result="done", expected_run_id=run_id,
                metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
            assert kb.get_task(conn, tid).current_run_id == github["replacement"]
            assert github["replacement"] != run_id
            assert kb.get_task(conn, tid).status != "done"
            assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0] == 0
            github.pop("race")




def _review_setup(conn, tid, head):
    artifact = {"pr_url": PR, "head_sha": head, "base_sha": "c" * 40}
    source = kb.claim_task(conn, tid).current_run_id
    assert kb.request_review(
        conn, tid, reviewer="reviewer", summary="Exact artifact ready",
        metadata={"review_artifact": artifact}, expected_run_id=source, worker_session_id="producer-session",
    )
    reviewing = kb.claim_review_task(conn, tid).current_run_id
    return reviewing, artifact


def _complete_as_reviewer(conn, tid, github, metadata, fault=None):
    if fault == "no_run":
        return kb.complete_task(conn, tid, result="done", metadata=metadata)
    run_id, artifact = _review_setup(conn, tid, github["head"])
    verdict = "PASS" if fault == "pass" else "ACCEPT"
    if fault == "wrong_pr":
        artifact["pr_url"] = "https://github.com/acme/repo/pull/8"
    if fault == "wrong_head":
        artifact["head_sha"] = "b" * 40
    if fault == "stale_base":
        artifact["base_sha"] = "f" * 40
    if fault in {"missing_pr", "missing_head", "missing_base"}:
        artifact.pop({"missing_pr": "pr_url", "missing_head": "head_sha", "missing_base": "base_sha"}[fault])
    session = {"same_session": "producer-session", "no_session": None}.get(fault, "reviewer-session")
    return kb.complete_task(
        conn, tid, result="done", expected_run_id=run_id, worker_session_id=session,
        metadata={**metadata, "review_artifact": artifact, "review_verdict": verdict},
    )


def _complete_with_local_evidence(github, evidence=None, fault=None):
    github.update(conclusion=github.get("actions_conclusion", "failure"), actions=True)
    if evidence is None:
        evidence = {"head_sha": github["head"], "checks": {"required": {
            "command": "python -m pytest -q", "passed": 133, "output_sha256": "1" * 64}}}
    with connect() as conn:
        tid = kb.create_task(conn, title="Offline verification", completion_contract=PR, assignee="implementer")
        ok = _complete_as_reviewer(
            conn, tid, github, {"published_pr": PR, "local_ci_evidence": evidence}, fault,
        )
        assert (kb.get_task(conn, tid).status == "done") is ok
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    return ok, receipt, evidence


@pytest.mark.platforms("linux")
def test_merged_infra_dead_completes_with_exact_local_evidence(github):
    github["merged"] = True
    ok, receipt, evidence = _complete_with_local_evidence(github)
    assert ok
    assert receipt["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["conclusion"] == "failure"
    assert receipt["checks"][0]["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["actions_job"] == {
        "run_id": 23, "job_id": 42, "runner_id": 0, "executed_steps": 0,
    }
    assert receipt["local_ci_evidence"] == evidence


@pytest.mark.platforms("linux")
def test_hosted_runner_capacity_cancellation_is_distinct_from_a_verdict(github):
    github.update(merged=True, actions_conclusion="cancelled", annotations=[
        {"path": ".github", "annotation_level": "failure", "message": NO_HOSTED_RUNNER}])
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert ok and receipt["classification"] == "ci_unavailable"
    assert receipt["checks"][0]["reason"] == "no_hosted_runner"
    assert receipt["checks"][0]["conclusion"] == "cancelled"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", [
    {"steps": [{"name": "Tests", "status": "completed", "conclusion": "failure"}]},
    {"runner_id": 99},
    {"annotations": [{"path": ".github", "annotation_level": "failure", "message": "Invalid workflow"}]},
    {"job_sha": "b" * 40},
    {"history": [{"id": 41, "name": "required", "head_sha": "a" * 40,
                  "app": {"id": 15368, "slug": "github-actions"}, "status": "completed", "conclusion": "failure",
                  "details_url": "https://github.com/acme/repo/actions/runs/23/job/41"}]},
])
def test_code_failure_or_unverifiable_outage_never_completes(github, fault):
    github.update(merged=True, **fault)
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok
    assert receipt["classification"] == "failure"


@pytest.mark.platforms("linux")
def test_unavailable_does_not_waive_another_required_context(github):
    github.update(merged=True, second_required=True)
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok
    assert [c["classification"] for c in receipt["checks"]] == ["failure", "pending"]


@pytest.mark.platforms("linux")
def test_all_unavailable_required_contexts_need_separate_local_evidence(github):
    github.update(merged=True, second_required=True, second_conclusion="failure")
    ok, receipt, evidence = _complete_with_local_evidence(github)
    assert not ok and receipt["classification"] == "ci_unavailable"
    evidence["checks"]["second"] = {"command": "python scripts/check", "passed": 4, "output_sha256": "2" * 64}
    ok, receipt, _ = _complete_with_local_evidence(github, evidence)
    assert ok and receipt["classification"] == "ci_unavailable"
    assert [c["name"] for c in receipt["checks"]] == ["required", "second"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("segment,error", [
    ("/rules/branches/", (401, "Bad credentials")),
    ("/rules/branches/", (403, "Resource not accessible by integration")),
    ("/rules/branches/", (404, "Not Found")),
    ("/actions/jobs/", (403, "Resource not accessible by integration")),
])
def test_local_evidence_cannot_waive_a_denied_github_read(github, segment, error):
    github.update(merged=True, read_errors={segment: error})
    ok, receipt, _ = _complete_with_local_evidence(github)
    assert not ok and receipt["classification"] == "auth"
    assert "local_ci_evidence" not in receipt
    if segment == "/rules/branches/":
        assert not any("/check-runs" in req for req in github["requests"])


PLAN_GATE = "Upgrade to GitHub Pro or make this repository public to enable this feature."


@pytest.mark.platforms("linux")
def test_rules_plan_gate_is_forgiven_and_graphql_required_set_applies(github):
    """A 403 carrying GitHub's plan-gate body on the rules endpoint is not a
    login failure: the GraphQL-derived required set still gates completion."""
    github.update(conclusion="success", head="a" * 40,
                  read_errors={"/rules/branches/": (403, PLAN_GATE)})
    with connect() as conn:
        tid = kb.create_task(conn, title="Plan gate", completion_contract="acme/repo")
        assert kb.complete_task(conn, tid, result="done",
                                metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["ok"] and receipt["classification"] == "success"
    assert receipt["required"] == [{"context": "required", "app_id": 15368}]


@pytest.mark.platforms("linux")
def test_rules_plan_gate_does_not_mask_a_code_failure(github):
    github.update(conclusion="failure", head="a" * 40,
                  read_errors={"/rules/branches/": (403, PLAN_GATE)})
    with connect() as conn:
        tid = kb.create_task(conn, title="Plan gate failure", completion_contract="acme/repo")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "failure"


_USE_DEFAULT_EVIDENCE = object()


def _complete_with_no_required(github, evidence=_USE_DEFAULT_EVIDENCE, fault=None):
    github.update(no_required=True)
    if evidence is _USE_DEFAULT_EVIDENCE:
        evidence = {"head_sha": github["head"], "checks": {"local-verification": {
            "command": "python -m pytest -q", "passed": 133, "output_sha256": "4" * 64}}}
    with connect() as conn:
        tid = kb.create_task(conn, title="No required checks", completion_contract=PR, assignee="implementer")
        metadata: dict = {"published_pr": PR}
        if evidence is not None:
            metadata["local_ci_evidence"] = evidence
        ok = _complete_as_reviewer(conn, tid, github, metadata, fault)
        assert (kb.get_task(conn, tid).status == "done") is ok
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    return ok, receipt


@pytest.mark.platforms("linux")
def test_empty_required_with_accept_and_evidence_completes_distinct(github):
    ok, receipt = _complete_with_no_required(github)
    assert ok
    assert receipt["classification"] == "no_required_checks"
    assert receipt["classification"] not in {"success", "ci_unavailable"}
    assert receipt["required"] == []
    assert receipt["acceptance_basis"]["kind"] == "kanban_independent_review"
    assert receipt["local_ci_evidence"] == {"head_sha": "a" * 40, "checks": {"local-verification": {
        "command": "python -m pytest -q", "passed": 133, "output_sha256": "4" * 64}}}


@pytest.mark.platforms("linux")
def test_empty_required_merged_with_independent_review_completes(github):
    github["merged"] = True
    ok, receipt = _complete_with_no_required(github)
    assert ok and receipt["classification"] == "no_required_checks"
    assert receipt["acceptance_basis"]["policy_base_sha"] == "c" * 40


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", [
    "same_session", "no_session", "no_run", "pass", "wrong_pr", "wrong_head",
    "stale_base", "missing_pr", "missing_head", "missing_base",
])
def test_empty_required_rejects_ineligible_review(github, fault):
    ok, receipt = _complete_with_no_required(github, fault=fault)
    assert not ok and receipt["classification"] == "no_required_checks"
    assert "acceptance_basis" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("evidence", [None, {}, {"head_sha": "a" * 40, "checks": {}}])
def test_empty_required_without_substantive_evidence_refuses(github, evidence):
    ok, receipt = _complete_with_no_required(github, evidence=evidence)
    assert not ok and receipt["classification"] == "no_required_checks"
    assert "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("evidence", [
    {}, {"head_sha": "b" * 40}, {"head_sha": "a" * 40, "checks": {}},
    {"head_sha": "a" * 40, "checks": {"required": {"command": "pytest", "passed": True, "output_sha256": "1" * 64}}},
    {"head_sha": "a" * 40, "checks": {"required": {"command": "pytest", "passed": 12, "output_sha256": "missing"}}},
])
def test_infra_dead_requires_complete_local_evidence(github, evidence):
    github["merged"] = True
    ok, receipt, _ = _complete_with_local_evidence(github, evidence)
    assert not ok
    assert receipt["classification"] == "ci_unavailable"
    assert "local_ci_evidence" not in receipt


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fault", [
    None, "same_session", "no_session", "no_run", "pass", "wrong_pr", "wrong_head",
    "stale_base", "missing_pr", "missing_head", "missing_base",
])
def test_outage_requires_the_same_independent_review(github, fault):
    ok, receipt, _ = _complete_with_local_evidence(github, fault=fault)
    assert ok is (fault is None)
    assert receipt["classification"] == "ci_unavailable"


# --- #122689: acceptance must read the repo as the ASSIGNEE profile's gh login ---

@pytest.mark.platforms("posix")
def test_acceptance_runs_gh_as_the_assignee_profile(tmp_path, monkeypatch):
    """The gh child env carries the assignee's own GH credentials (its .env),
    never the ambient/launch residue, and an invisible repo is classified
    `auth` naming the repository — not a retryable `infra` failure."""
    from pathlib import Path

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=b-token\nBWS_ACCESS_TOKEN=b-vault\n"
                                        "OP_SERVICE_ACCOUNT_TOKEN=b-op\n", encoding="utf-8")
    # Ambient residue that must NOT decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    gh.write_text(f"#!{sys.executable}\nimport json, os\n"
                  f"json.dump(dict(os.environ), open({str(env_dump)!r}, 'w'))\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        assert kb.get_task(conn, tid).status != "done"
        receipts = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,))]
        assert receipts[-1]["classification"] == "auth"
        assert "acme/repo" in receipts[-1]["detail"]
    captured = json.loads(env_dump.read_text())
    assert captured["GH_TOKEN"] == "b-token"
    # gh never needs the profile's vault bootstrap token, even though its .env holds one.
    assert "BWS_ACCESS_TOKEN" not in captured and "OP_SERVICE_ACCOUNT_TOKEN" not in captured
    assert captured.get("GH_CONFIG_DIR") != "/nonexistent/launch/gh"
    assert "credentials" in (kb.get_task(conn, tid).last_failure_error or "")


@pytest.mark.platforms("posix")
def test_assignee_without_own_gh_login_never_falls_through_to_ambient_login(tmp_path, monkeypatch):
    """An assignee profile with no GH_TOKEN/GH_CONFIG_DIR of its own must not inherit the
    launch user's ~/.config/gh (HOME/XDG_CONFIG_HOME stay the launch process's): gh is pinned
    to a profile-owned config dir, its 'not logged in' exit is classified `auth` naming the profile."""
    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")
    monkeypatch.setenv("GH_CONFIG_DIR", "/nonexistent/launch/gh")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "launch-xdg"))

    env_dump = tmp_path / "gh_env.json"
    shim = tmp_path / "bin"
    shim.mkdir()
    gh = shim / "gh"
    # Real gh: GH_CONFIG_DIR wins; a config dir without hosts.yml means "not logged in" (exit 4).
    gh.write_text(f"#!{sys.executable}\nimport json, os, pathlib, sys\n"
                  f"pathlib.Path({str(env_dump)!r}).write_text(json.dumps(dict(os.environ)), encoding='utf-8')\n"
                  "if 'GH_CONFIG_DIR' in os.environ and not os.path.exists(os.environ['GH_CONFIG_DIR']):\n"
                  "    sys.exit(4)\n"
                  "print(json.dumps({'data': {'repository': None}}))\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(shim) + os.pathsep + os.environ["PATH"])
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-b", completion_contract="acme/repo", assignee="b")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'b'" in receipt["detail"] and "no login" in receipt["detail"]
    captured = json.loads(env_dump.read_text(encoding="utf-8-sig"))
    assert captured["GH_CONFIG_DIR"] == str(assignee_home / "gh")
    assert "GH_TOKEN" not in captured and "GITHUB_TOKEN" not in captured


@pytest.mark.platforms("posix")
def test_gh_env_carries_only_gh_credentials_not_the_whole_profile_scope(tmp_path, monkeypatch):
    """#134669: gh needs only its own login, so the child env must not overlay the assignee
    profile's entire secret scope — provider keys and adapter secrets stay out — while the
    #122689 identity guarantees still hold (the assignee's own GH_TOKEN wins over ambient)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(
        "GH_TOKEN=b-token\nWEIXIN_ADAPTER_SECRET=wx-secret-xyz\nPROVIDER_API_KEY=sk-zzz-999\n",
        encoding="utf-8")
    # Ambient residue that must not decide the login.
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env["GH_TOKEN"] == "b-token"  # assignee identity preserved over ambient
    assert "WEIXIN_ADAPTER_SECRET" not in env  # non-gh profile secret stays out
    assert "PROVIDER_API_KEY" not in env  # the assignee's provider key stays out too
    # Ambient GH_CONFIG_DIR is dropped and no fail-closed pin fires (a GH_TOKEN exists),
    # so gh's config dir is simply absent from the child env.
    assert "GH_CONFIG_DIR" not in env


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("token_key", ["GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"])
def test_enterprise_only_profile_still_gets_the_fail_closed_pin(tmp_path, monkeypatch, token_key):
    """Every acceptance call targets github.com, where gh ignores the enterprise token vars and
    GH_HOST. A profile holding only an enterprise login therefore has no github.com login: it
    must get the pin, not fall through to the launcher's ~/.config/gh/hosts.yml (#134669)."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text(f"GH_HOST=ghe.corp\n{token_key}=ghe-token\n", encoding="utf-8")
    monkeypatch.setenv("GH_TOKEN", "launch-token")

    env = _gh_env(str(assignee_home)) or {}
    assert env.get("GH_TOKEN") != "launch-token"
    assert token_key not in env and "GH_HOST" not in env
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_drops_ambient_enterprise_login_on_loginless_profile(tmp_path, monkeypatch):
    """#134669 follow-up: the enterprise login keys are on no strip list, so an ambient
    GHE token (the launcher's) surviving into a routed profile with no gh login of its
    own would satisfy the fail-closed check and run gh as the launcher — the #122689
    identity leak for GitHub Enterprise. The trio must be dropped, and the pin must fire."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("OPENAI_API_KEY=sk-aaa\n", encoding="utf-8")
    # Ambient enterprise login the launcher happens to carry.
    monkeypatch.setenv("GH_HOST", "ghe.corp")
    monkeypatch.setenv("GH_ENTERPRISE_TOKEN", "launch-ghe")
    monkeypatch.setenv("GITHUB_ENTERPRISE_TOKEN", "launch-ghe-2")

    env = _gh_env(str(assignee_home)) or {}
    assert "GH_HOST" not in env and "GH_ENTERPRISE_TOKEN" not in env
    assert "GITHUB_ENTERPRISE_TOKEN" not in env
    # No login of its own survived, so the fail-closed pin fires instead of a fall-through.
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_keeps_the_assignee_profiles_own_proxy(tmp_path, monkeypatch):
    """A routed child loses the launcher's .env, so a proxy in the assignee's own .env must still
    reach gh or it cannot reach github.com; a proxy is not a login, so the pin still fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("HTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=localhost\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == "localhost"
    assert env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


@pytest.mark.platforms("posix")
def test_gh_env_empty_transport_var_in_assignee_env_clears_the_inherited_one(tmp_path, monkeypatch):
    """``NO_PROXY=`` in the assignee's .env clears a shell-wide ``NO_PROXY=*`` (else gh would bypass
    the assignee's proxy); an empty login key still is no login, so the pin fires."""
    from hermes_cli.kanban_pr_acceptance import _gh_env

    launch_home = tmp_path / "home"
    launch_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    monkeypatch.setenv("NO_PROXY", "*")
    assignee_home = launch_home / "profiles" / "b"
    assignee_home.mkdir(parents=True)
    (assignee_home / ".env").write_text("GH_TOKEN=\nHTTPS_PROXY=http://corp-proxy:3128\nNO_PROXY=\n",
                                        encoding="utf-8")

    env = _gh_env(str(assignee_home)) or {}
    assert env["HTTPS_PROXY"] == "http://corp-proxy:3128" and env["NO_PROXY"] == ""
    assert "GH_TOKEN" not in env and env["GH_CONFIG_DIR"] == str(assignee_home / "gh")


def test_assigned_card_with_unresolvable_profile_is_auth_not_ambient(tmp_path, monkeypatch):
    """A card assigned to a profile that no longer exists must not run gh as the completing
    process's ambient login: classification `auth` naming the profile, gh never invoked."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))  # any gh spawn would fail as infra
    kb.init_db()
    with connect() as conn:
        tid = kb.create_task(conn, title="as-ghost", completion_contract="acme/repo", assignee="ghost")
        assert not kb.complete_task(conn, tid, result="done",
                                    metadata={"published_pr": "https://github.com/acme/repo/pull/7"})
        receipt = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance'", (tid,)).fetchone()[0])
    assert receipt["classification"] == "auth"
    assert "'ghost'" in receipt["detail"] and "cannot be resolved" in receipt["detail"]

@pytest.mark.platforms("linux")
@pytest.mark.parametrize("outage", [False, True])
def test_merged_without_review_cannot_waive_required_acceptance(github, outage):
    github["merged"] = True
    method = _complete_with_local_evidence if outage else _complete_with_no_required
    assert method(github, fault="no_run")[0] is False


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("new_event", ["changes_requested", "review_requested", "review_reopened"])
def test_superseded_review_and_receipt_are_rejected(github, new_event):
    github["no_required"] = True
    from hermes_cli.kanban_pr_acceptance_store import record_local_acceptance
    evidence = {"head_sha": github["head"], "checks": {"local": {
        "command": "pytest", "passed": 1, "output_sha256": "d" * 64}}}
    with connect() as conn:
        review = kb.create_task(conn, title="Independent review", completion_contract="local-only",
                                assignee="implementer")
        run, artifact = _review_setup(conn, review, github["head"])
        assert kb.complete_task(
            conn, review, result="done", expected_run_id=run, worker_session_id="reviewer-session",
            metadata={"review_artifact": artifact, "review_verdict": "ACCEPT"},
        )
        assert record_local_acceptance(conn, review, pr_url=PR, head_sha=github["head"],
                                       local_ci_evidence=evidence)["ok"]
        delivery = kb.create_task(conn, title="Delivery", completion_contract=PR)
        metadata = {"published_pr": PR, "local_acceptance_task_id": review}
        from hermes_cli.kanban_pr_acceptance_store import prepare_acceptance, record_acceptance
        prepared = prepare_acceptance(conn, delivery, None, metadata)
        assert prepared[1]["ok"]
        kb._append_event(conn, review, new_event, {"head_sha": "b" * 40})
        assert not record_acceptance(conn, delivery, prepared)
        assert prepared[1]["classification"] == "stale"
        assert not kb.complete_task(conn, delivery, result="done", metadata=metadata)


@pytest.mark.platforms("linux")
def test_merged_base_must_match_historical_review(github):
    github.update(merged=True, merged_base="b" * 40)
    ok, receipt = _complete_with_no_required(github)
    assert not ok
    assert "acceptance_basis" not in receipt


def _kanban_tool(monkeypatch, handler, task_id, run_id, session_id, args):
    with monkeypatch.context() as env:
        env.setenv("HERMES_KANBAN_TASK", task_id)
        env.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
        env.setenv("HERMES_SESSION_ID", session_id)
        result = json.loads(handler({"task_id": task_id, **args}))
        if handler.__name__ == "_handle_request_review":
            assert result.get("ok"), result
        return result


@pytest.mark.platforms("linux")
def test_native_review_tools_reclaim_retry_and_owner_admission(github, monkeypatch):
    from tools import kanban_tools as kt
    github["no_required"] = True
    artifact = {"pr_url": PR, "head_sha": github["head"], "base_sha": "c" * 40}
    evidence = {"head_sha": github["head"], "checks": {"local": {
        "command": "pytest", "passed": 1, "output_sha256": "d" * 64}}}
    with connect() as conn:
        task = kb.create_task(conn, title="Governed delivery", completion_contract=PR, assignee="implementer")
        producing = kb.claim_task(conn, task).current_run_id
        assert _kanban_tool(monkeypatch, kt._handle_request_review, task, producing, "producer", {
            "summary": "Exact PR ready", "reviewer": "reviewer", "metadata": {"review_artifact": artifact},
        })["ok"]
        abandoned = kb.claim_review_task(conn, task).current_run_id
        assert kb.reclaim_task(conn, task)
        reviewing = kb.claim_review_task(conn, task).current_run_id
        assert abandoned != reviewing
        with kb.write_txn(conn):
            kb._append_event(conn, task, "owner_admitted", {"session_id": "admitted-session"}, run_id=reviewing)
        metadata = {"review_artifact": artifact, "review_verdict": "ACCEPT", "local_ci_evidence": evidence}
        assert not _kanban_tool(monkeypatch, kt._handle_complete, task, reviewing, "unrelated", {
            "summary": "Review", "metadata": metadata,
        }).get("ok", False)
        verdict = kb.get_task(conn, task).last_failure_error
        assert verdict and "no_required_checks" in verdict
        assert _kanban_tool(monkeypatch, kt._handle_complete, task, reviewing, "admitted-session", {
            "summary": "Review accepted", "metadata": metadata,
        })["ok"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("invalidator", [None, "archived", "review_reopened", "descendant_invalidated"])
def test_standalone_review_card_through_tools_and_archival(github, monkeypatch, invalidator):
    from tools import kanban_tools as kt
    from hermes_cli.kanban_pr_acceptance_store import record_local_acceptance
    github["no_required"] = True
    artifact = {"pr_url": PR, "head_sha": github["head"], "base_sha": "c" * 40}
    evidence = {"head_sha": github["head"], "checks": {"local": {
        "command": "pytest", "passed": 2, "output_sha256": "d" * 64}}}
    with connect() as conn:
        source = kb.create_task(conn, title="Producer artifact", completion_contract=PR, assignee="implementer")
        producing = kb.claim_task(conn, source).current_run_id
        assert _kanban_tool(monkeypatch, kt._handle_request_review, source, producing, "producer", {
            "summary": "Exact PR available", "reviewer": "reviewer", "metadata": {"review_artifact": artifact},
        })["ok"]
        review = kb.create_task(conn, title="Standalone independent review", completion_contract="local-only", assignee="reviewer")
        reviewing = kb.claim_task(conn, review).current_run_id
        assert _kanban_tool(monkeypatch, kt._handle_complete, review, reviewing, "reviewer", {
            "summary": "Independent ACCEPT", "metadata": {
                "review_artifact": artifact, "review_verdict": "ACCEPT", "review_producer_task_id": source,
            },
        })["ok"]
        assert record_local_acceptance(conn, review, pr_url=PR, head_sha=github["head"], local_ci_evidence=evidence)["ok"]
        if invalidator == "archived":
            assert kb.archive_task(conn, review)
        elif invalidator:
            with kb.write_txn(conn):
                kb._append_event(conn, review, invalidator)
        metadata = {"published_pr": PR, "local_acceptance_task_id": review}
        assert kb.complete_task(conn, source, result="done", metadata=metadata) is (invalidator is None)


@pytest.mark.platforms("linux")
def test_default_target_and_formal_github_acceptance(github):
    github["reviews"] = [{"id": 5, "user": {"id": 20}, "state": "APPROVED",
                          "commit_id": github["head"], "author_association": "COLLABORATOR"}]
    ok, receipt = _complete_with_no_required(github, fault="no_run")
    assert ok and receipt["acceptance_basis"]["kind"] == "independent_accept"
    github["default_branch"] = "another-branch"
    ok, receipt = _complete_with_no_required(github)
    assert not ok and receipt["classification"] == "stale"


@pytest.mark.platforms("linux")
def test_signed_external_packet_verifies_and_is_bound_to_evidence_card(github, tmp_path, monkeypatch):
    import subprocess
    from hermes_cli.kanban_pr_acceptance_store import record_local_acceptance
    from tools import kanban_tools as kt

    github["no_required"] = True
    artifact = {"pr_url": PR, "head_sha": github["head"], "base_sha": "c" * 40}
    evidence = {"head_sha": github["head"], "checks": {"local": {
        "command": "pytest", "passed": 3, "output_sha256": "d" * 64}}}
    with connect() as conn:
        source = kb.create_task(conn, title="Producer", completion_contract=PR, assignee="implementer")
        producing = kb.claim_task(conn, source).current_run_id
        assert _kanban_tool(monkeypatch, kt._handle_request_review, source, producing, "producer", {
            "summary": "Exact PR available", "reviewer": "reviewer", "metadata": {"review_artifact": artifact},
        })["ok"]
        review = kb.create_task(conn, title="Operator-attested review", completion_contract="local-only")
        assert kb.complete_task(conn, review, result="Existing operator evidence")
        event_id = lambda card, kind: conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id=? AND kind=?", (card, kind),
        ).fetchone()[0]
        packet = {"review_task_id": review, "review_card_event_id": event_id(review, "completed"),
                  "producer_task_id": source, "request_event_id": event_id(source, "review_requested"),
                  "implementer_session_id": "producer", "reviewer_session_id": "external-session",
                  "reviewer_client": "Antigravity – révision", "review_artifact": artifact, "review_verdict": "ACCEPT"}
        key = tmp_path / "operator"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
        data = tmp_path / "packet.json"
        data.write_text(json.dumps(packet, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "peak-independent-review", str(data)],
                       check=True, capture_output=True)
        evidence["external_review"] = {"packet": packet, "signature": data.with_suffix(".json.sig").read_text()}
        def record():
            return record_local_acceptance(conn, review, pr_url=PR, head_sha=github["head"], local_ci_evidence=evidence)
        assert not record()["ok"]
        github["review_signers"] = "peak-operator " + key.with_suffix(".pub").read_text()
        import argparse
        from hermes_cli import kanban, kanban_parser
        parser = argparse.ArgumentParser()
        kanban_parser.build_parser(parser.add_subparsers(dest="command"))
        evidence_path = tmp_path / "signed-evidence.json"
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        args = parser.parse_args([
            "kanban", "record-acceptance", review, "--pr-url", PR,
            "--head-sha", github["head"], "--local-ci-evidence-file", str(evidence_path),
        ])
        assert kanban.kanban_command(args) == 0
        import sqlite3
        def failed_write(*args, **kwargs):
            raise sqlite3.OperationalError("fixture write failure")
        with monkeypatch.context() as context:
            context.setattr(kb, "_append_event", failed_write)
            assert record()["classification"] == "infra"
        packet["reviewer_session_id"] = "forged"
        assert not record()["ok"]
        assert kb.complete_task(conn, source, result="done", metadata={"local_acceptance_task_id": review})


@pytest.mark.platforms("linux")
def test_owner_admission_accepts_verified_compression_continuation(github, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from hermes_cli.kanban_pr_acceptance import _session_provenance

    lineage = SimpleNamespace(chain=lambda root: (root, "continuation"))
    monkeypatch.setattr("persistence_assembly.open_persistence_reader",
                        lambda *a, **kw: nullcontext(SimpleNamespace(lineage=lineage)))
    with connect() as conn:
        task = kb.create_task(conn, title="Managed review", assignee="reviewer")
        run = kb.claim_task(conn, task).current_run_id
        with kb.write_txn(conn):
            kb._append_event(conn, task, "owner_admitted", {"session_id": "original"}, run_id=run)
        assert _session_provenance(conn, task, run, "reviewer", "continuation") == "original"
        assert _session_provenance(conn, task, run, "reviewer", "another-session") is None


@pytest.mark.platforms("linux")
def test_target_branch_movement_rejects_unchanged_pr_cached_base(github):
    github["base_ref_sequence"] = ["c" * 40, "e" * 40]
    ok, receipt = _complete_with_no_required(github)
    assert not ok
    assert receipt["classification"] == "stale"


@pytest.mark.platforms("linux")
def test_prefix_match_deleted_ref_fails_closed(github):
    github["branch_ref_response"] = [{"ref": "refs/heads/main-longer", "object": {"sha": "c" * 40}}]
    ok, receipt = _complete_with_no_required(github)
    assert not ok and "acceptance_basis" not in receipt


@pytest.mark.platforms("linux")
def test_independent_changes_requested_vetoes_other_reviewer(github):
    approval = {"id": 5, "user": {"id": 20}, "state": "APPROVED", "commit_id": github["head"],
                "author_association": "COLLABORATOR"}
    request = dict(approval, id=6, user={"id": 21}, state="CHANGES_REQUESTED")
    github["reviews"] = [approval, request]
    assert not _complete_with_no_required(github, fault="no_run")[0]
    github["reviews"].append(dict(request, id=7, state="DISMISSED"))
    assert _complete_with_no_required(github, fault="no_run")[0]


def test_external_packet_bytes_and_coordinator_identity():
    from hermes_cli.kanban_pr_acceptance import _external_review_packet_bytes, _review_profile_identity
    assert _external_review_packet_bytes({"z": "é", "a": 1}) == b'{"a":1,"z":"\\u00e9"}'
    assert _review_profile_identity("coordinator") == _review_profile_identity("default") == "default"


@pytest.mark.parametrize("profile", [None, "", " \t", 0])
def test_missing_review_profile_cannot_supply_session_provenance(profile):
    from hermes_cli.kanban_pr_acceptance import _review_profile_identity, _session_provenance

    assert _review_profile_identity(profile) is None
    assert _session_provenance(None, "unused", 1, profile, "session-id") is None


@pytest.mark.parametrize("extra_byte", [0, 1])
def test_reviewer_profile_policy_size_limit(monkeypatch, extra_byte):
    import base64
    from hermes_cli import kanban_pr_acceptance as gate

    base = "b" * 40
    payload = b'{"reviewer_profiles":["reviewer"]}'
    payload = payload.ljust(65_536 + extra_byte, b" ")

    def github(endpoint, *, profile_home):
        assert endpoint == f"repos/example/repo/contents/.github/peak-kanban-reviewer-profiles.json?ref={base}"
        return {"encoding": "base64", "content": base64.encodebytes(payload).decode("ascii")}

    monkeypatch.setattr(gate, "_api", github)
    assert gate._eligible_reviewer_profiles("example/repo", base, None) == (() if extra_byte else ("reviewer",))
