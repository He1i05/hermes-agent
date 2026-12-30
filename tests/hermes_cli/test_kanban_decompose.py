"""Tests for the decomposer module + `hermes kanban decompose` CLI surface.

The auxiliary LLM client is mocked — no network calls. Tests exercise the
prompt plumbing, response parsing, DB writes (via the real DB helper),
and the assignee-fallback logic.
"""

from __future__ import annotations

import json as jsonlib
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from hermes_cli import kanban_decompose as decomp


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _mock_client_returning(content: str):
    client = MagicMock()
    client.chat.completions.create = MagicMock(return_value=_fake_aux_response(content))
    return client


def _patch_aux_client(content: str, *, model: str = "test-model"):
    # decompose_task now routes through call_llm (see #35566) — mock it at
    # the source module so task config, extra_body, and retries stay out of
    # unit-test scope.
    return patch(
        "agent.auxiliary_client.call_llm",
        return_value=_fake_aux_response(content),
    )


def _patch_list_profiles(names: list[str]):
    """Pretend the named profiles exist. The decomposer uses
    profiles_mod.list_profiles() to build the roster + valid-set, and
    profiles_mod.profile_exists() to resolve orchestrator/default."""
    from types import SimpleNamespace
    fake_profiles = [
        SimpleNamespace(
            name=n, is_default=(i == 0), description=f"desc for {n}",
            description_auto=False, model="m", provider="p", skill_count=1,
        )
        for i, n in enumerate(names)
    ]
    return [
        patch("hermes_cli.profiles.list_profiles", return_value=fake_profiles),
        patch("hermes_cli.profiles.profile_exists", side_effect=lambda x: x in names),
        patch("hermes_cli.profiles.get_active_profile_name", return_value=names[0] if names else "default"),
    ]


def test_decompose_with_fanout_creates_children(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship a feature", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "researcher", "parents": []},
            {"title": "build", "body": "code it", "assignee": "engineer", "parents": [0]},
        ],
    })

    patches = _patch_list_profiles(["orchestrator", "researcher", "engineer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    assert outcome.fanout is True
    assert outcome.child_ids and len(outcome.child_ids) == 2

    with kbc.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert root.status == "todo"
    assert c0.status == "ready"
    assert c1.status == "todo"
    assert c0.assignee == "researcher"
    assert c1.assignee == "engineer"


def test_decompose_fanout_children_inherit_root_assignee_when_unrouted(kanban_home):
    """Unrouted children fall back to the ROOT task's assignee, not
    the decomposer's active profile (#114294). The active profile here is ``private``
    (an incognito profile with no credentials), so the old fallback spawned
    workers that deadlocked on capability blockers."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", assignee="zdr", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "made_up", "parents": []},
            {"title": "build", "body": "code it", "assignee": None, "parents": [0]},
        ],
    })

    # get_active_profile_name() is mocked to names[0] = "private" — the
    # global default chain would resolve there without kanban.default_assignee.
    patches = _patch_list_profiles(["private", "zdr"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        root = kb.get_task(conn, tid)
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert c0.assignee == "zdr"
    assert c1.assignee == "zdr"
    # Same class for the root: no ``orchestrator_profile`` must not hand the
    # orchestration card to the dispatcher's own (here: incognito) profile.
    assert root.assignee == "zdr"


def test_decompose_explicit_default_assignee_wins_over_root_assignee(kanban_home):
    """An explicitly configured ``kanban.default_assignee`` stays
    authoritative for unroutable children; the root task's assignee only
    fills in when no explicit default is set (explicit config → card
    assignee → active profile)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", assignee="engineer", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "test split",
        "tasks": [
            {"title": "research", "body": "look it up", "assignee": "made_up", "parents": []},
            {"title": "build", "body": "code it", "assignee": None, "parents": [0]},
        ],
    })

    patches = _patch_list_profiles(["engineer", "docs", "private"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"kanban": {"default_assignee": "docs"}},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        c0 = kb.get_task(conn, outcome.child_ids[0])
        c1 = kb.get_task(conn, outcome.child_ids[1])
    assert c0.assignee == "docs"
    assert c1.assignee == "docs"


def test_decompose_fanout_false_invalid_llm_assignee_uses_default(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="route me safely", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": False,
        "rationale": "single unit",
        "title": "Tightened title",
        "body": "Route to fallback.",
        "assignee": "made_up",
    })

    patches = _patch_list_profiles(["orchestrator", "fallback"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload), patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"kanban": {"default_assignee": "fallback"}},
        ):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
    assert task is not None
    assert task.assignee == "fallback"


def test_load_routing_falls_back_to_defaults_when_config_unreadable(kanban_home, monkeypatch):
    """decompose_task promises ok=False on expected failures; a config read that raises (missing
    profile home, HomeInitializationError) must not escape _load_routing as an exception."""
    from hermes_cli import config as config_mod

    def _boom():
        raise FileNotFoundError("profile home is gone")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    routing = decomp._load_routing()
    assert routing.default_assignee == "default" and routing.auto_promote is True


def test_decompose_returns_false_when_task_not_triage(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="x")  # ready, not triage

    patches = _patch_list_profiles(["orchestrator"])
    for p in patches:
        p.start()
    try:
        outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()
    assert outcome.ok is False


def _make_repo(path: Path) -> Path:
    """A throwaway git repo with one commit (no global git config needed)."""
    path.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(path), "-c", "user.name=Test User",
           "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([*git, *args], check=True, capture_output=True, text=True)

    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True, text=True)
    (path / "README.md").write_text("base\n", encoding="utf-8")
    run("add", "README.md")
    run("commit", "-m", "init")
    return path


def test_decompose_worktree_child_resolves_to_its_own_tree(kanban_home):
    """A repo-touching child must be created DISPATCHABLE: kind=worktree plus a
    repo-root ``workspace_path``. With a bare kind and no path, dispatch asked
    the board for a ``default_workdir`` that is unset here, failed the spawn,
    and the child burned its retry budget without ever starting.

    Proven with the dispatcher's own resolver, on the row the decomposer wrote —
    not by asserting the column."""
    repo = _make_repo(kanban_home / "hermes-agent")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="patch the repo", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "implement then verify",
        "tasks": [
            {
                "title": "implement", "body": "do it", "assignee": "engineer", "parents": [],
                "workspace_kind": "worktree",
            },
            {
                "title": "verify", "body": "check it", "assignee": "scout", "parents": [0],
                "workspace_kind": "not-a-kind",
            },
        ],
    })

    patches = _patch_list_profiles(["orchestrator", "engineer", "scout"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        impl = kb.get_task(conn, outcome.child_ids[0])
        verify = kb.get_task(conn, outcome.child_ids[1])
    assert impl.workspace_kind == "worktree"
    # The anchor (not the deploy checkout itself) — dispatch turns this into
    # <repo>/.worktrees/<child-id>, one tree per child.
    assert Path(impl.workspace_path).resolve() == repo.resolve()
    workspace, branch = kbw._resolve_worktree_workspace(impl, board="default")
    assert workspace == (repo / ".worktrees" / impl.id).resolve()
    assert workspace.is_dir()
    assert (workspace / ".git").is_file()  # a LINKED worktree, not the main checkout
    assert branch == f"wt/{impl.id}"
    # The bogus kind is dropped and the child inherits the root's kind.
    assert verify.workspace_kind == "scratch"
    # ...and the verify child still waits for the implement child.
    assert verify.status == "todo"


def test_worktree_anchor_ignores_the_state_repo_and_uses_the_code_checkout(kanban_home):
    """A dispatched root's workspace lives under the Hermes state home
    (``~/.hermes/kanban/workspaces/<id>``), and on this install the home is
    itself a git repo. Anchoring there hands the child a linked worktree of the
    CONFIG repo — no code — and the body's fallback for a tree that is "not a
    linked git worktree OF THE HERMES REPO" cannot fire, because it IS one.
    The anchor must be the code checkout; proven through the dispatcher's own
    resolver on the row the decomposer actually wrote."""
    _make_repo(kanban_home)                          # the state home is a git repo
    code = _make_repo(kanban_home / "hermes-agent")  # the code checkout
    scratch = kanban_home / "kanban" / "workspaces" / "t_root0001"
    scratch.mkdir(parents=True)

    assert decomp._main_repo_root(scratch) == kanban_home.resolve()
    assert decomp._is_hermes_state_root(kanban_home.resolve()) is True
    assert decomp._worktree_anchor(SimpleNamespace(workspace_path=str(scratch))) == str(code.resolve())

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="patch the repo", triage=True,
                             workspace_kind="dir", workspace_path=str(scratch))

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "single repo child",
        "tasks": [
            {"title": "implement", "body": "do it", "assignee": "engineer", "parents": [],
             "workspace_kind": "worktree"},
        ],
    })
    patches = _patch_list_profiles(["orchestrator", "engineer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        impl = kb.get_task(conn, outcome.child_ids[0])
    assert impl.workspace_kind == "worktree"
    assert Path(impl.workspace_path).resolve() == code.resolve()
    workspace, branch = kbw._resolve_worktree_workspace(impl, board="default")
    assert workspace == (code / ".worktrees" / impl.id).resolve()
    assert workspace.is_dir()
    assert (workspace / ".git").is_file()
    assert branch == f"wt/{impl.id}"


def test_worktree_anchor_normalises_a_linked_worktree_root(kanban_home):
    """``--show-toplevel`` inside a linked worktree returns the WORKTREE, so a
    root that is itself a worktree task would nest its children under
    ``<parent-worktree>/.worktrees/``. The anchor must be the main repo root."""
    code = _make_repo(kanban_home / "hermes-agent")
    parent_tree = kanban_home.parent / "tmp-worktrees" / "t_parent"
    subprocess.run(
        ["git", "-C", str(code), "worktree", "add", "-b", "wt/t_parent", str(parent_tree)],
        check=True, capture_output=True, text=True,
    )

    assert decomp._main_repo_root(parent_tree) == code.resolve()
    anchor = decomp._worktree_anchor(SimpleNamespace(workspace_path=str(parent_tree)))
    assert anchor == str(code.resolve())


def test_worktree_anchor_finds_the_checkout_from_a_profile_home(kanban_home, tmp_path, monkeypatch):
    """A profile session's ``HERMES_HOME`` is ``<home>/profiles/<name>``, where
    no checkout lives. The anchor must still resolve the default home's code
    checkout instead of silently dropping the worktree kind."""
    code = _make_repo(kanban_home / "hermes-agent")
    profile_home = kanban_home / "profiles" / "builder"
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "elsewhere")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))

    assert decomp._hermes_code_checkout() == code.resolve()
    assert decomp._worktree_anchor(None) == str(code.resolve())


def test_decompose_worktree_child_falls_back_when_no_anchor_is_reachable(kanban_home):
    """No repo to anchor on means no worktree child: emitting kind=worktree with
    an unresolvable path is the spawn-failure this card exists to prevent. The
    child inherits the root's kind and its body still carries the worktree
    command, so the work is not lost — only the per-child provisioning."""
    assert decomp._worktree_anchor(None) is None
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="patch a repo that is not here", triage=True)

    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "single child",
        "tasks": [
            {"title": "implement", "body": "do it", "assignee": "engineer", "parents": [],
             "workspace_kind": "worktree", "workspace_path": "/home/someone/tmp-worktrees/x"},
        ],
    })
    patches = _patch_list_profiles(["orchestrator", "engineer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        child = kb.get_task(conn, outcome.child_ids[0])
    assert child.workspace_kind == "scratch"
    # The LLM's un-resolvable path is dropped, never persisted to fail dispatch.
    assert child.workspace_path is None


def test_deploy_tree_state_reads_live_checkout_and_orders_lanes_by_commit(kanban_home):
    """The prompt's deploy-tree line is READ, not asserted: it reports the
    checkout's actual branch, and lists carry lanes newest-commit-first so
    "the first lane" is the lane a card should branch from."""
    repo = _make_repo(kanban_home / "hermes-agent")
    subprocess.run(["git", "-C", str(repo), "branch", "carry/v0.22.7-release"],
                   check=True, capture_output=True, text=True)
    (repo / "CARRY.md").write_text("bump\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test User",
                    "-c", "user.email=test@example.com", "add", "CARRY.md"],
                   check=True, capture_output=True, text=True)
    # Explicit future dates: two commits inside the same second share a
    # committerdate, and the sort then falls back to the name order this test
    # distinguishes itself from.
    future = {"GIT_AUTHOR_DATE": "2030-01-01T00:00:00 +0000",
              "GIT_COMMITTER_DATE": "2030-01-01T00:00:00 +0000"}
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test User",
                    "-c", "user.email=test@example.com", "commit", "-m", "carry bump"],
                   check=True, capture_output=True, text=True, env={**os.environ, **future})
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "carry/v0.23.0-main"],
                   check=True, capture_output=True, text=True)
    state = decomp._deploy_tree_state()
    assert state.startswith("Deploy checkout:")
    assert "branch=carry/v0.23.0-main" in state
    lanes = state.split("carry lanes: ", 1)[1].splitlines()[0]
    # Newest commit first; alphabetical order would put 0.22.7 ahead of 0.23.0.
    assert lanes.split(", ")[0] == "carry/v0.23.0-main"


def test_deploy_tree_state_reports_unknown_without_a_checkout(kanban_home):
    """An unreadable checkout degrades to a STATED unknown (the fixture home has
    no ``hermes-agent``), never a raise that would fail the fan-out."""
    state = decomp._deploy_tree_state()
    assert state.startswith("Deploy checkout:")
    assert "state unknown" in state


def _routing(names: list[str], *, default_assignee: str = "builder") -> decomp._Routing:
    roster = [{"name": n, "description": f"desc for {n}", "has_description": True} for n in names]
    return decomp._Routing(
        orchestrator="orchestrator",
        default_assignee=default_assignee,
        auto_promote=True,
        roster=roster,
        valid_names=set(names),
    )


def test_review_child_with_no_parents_gets_implement_parent():
    """(a) A review/verify child the LLM left unlinked must wait on the
    implementing sibling instead of running beside it (incident t_bdaf11fc)."""
    payload = [
        {"title": "Implement the decomposer guard", "body": "edit hermes_cli/kanban_decompose.py",
         "assignee": "builder", "parents": []},
        {"title": "Verify the guard", "body": "run the decompose tests and report",
         "assignee": "scout", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert children[1]["parents"] == [0]
    assert children[0]["parents"] == []
    assert any("inferred parents [0]" in r for r in repairs)


def test_review_child_linked_to_all_implement_siblings():
    payload = [
        {"title": "Implement A", "body": "edit hermes_cli/a.py", "assignee": "builder", "parents": []},
        {"title": "Implement B", "body": "edit hermes_cli/b.py", "assignee": "builder", "parents": []},
        {"title": "QA pass", "body": "check both changes", "assignee": "scout", "parents": []},
    ]
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "scout"]))
    assert reason == ""
    assert children[2]["parents"] == [0, 1]


def test_repo_editing_child_gets_worktree_while_readonly_child_keeps_kind():
    """(b) Repo-editing body + null/scratch workspace_kind becomes worktree;
    a genuinely read-only sibling is left alone."""
    payload = [
        {"title": "Implement the fix", "body": "Edit hermes_cli/kanban_decompose.py and commit in the worktree.",
         "assignee": "builder", "parents": [], "workspace_kind": None},
        {"title": "Research prior art", "body": "Read hermes_cli/kanban_decompose.py and report findings only.",
         "assignee": "researcher", "parents": [], "workspace_kind": "scratch"},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "researcher"]),
        worktree_anchor="/home/juozas/.hermes/hermes-agent", repairs=repairs,
    )
    assert reason == ""
    assert children[0]["workspace_kind"] == "worktree"
    assert children[0]["workspace_path"] == "/home/juozas/.hermes/hermes-agent"
    assert children[1]["workspace_kind"] == "scratch"  # read-only child left alone
    assert any("repo-editing task" in r for r in repairs)
    assert not any("tasks[1]" in r for r in repairs)


def test_repo_editing_child_with_scratch_kind_becomes_worktree():
    payload = [
        {"title": "Patch tests", "body": "Add a regression test to tests/hermes_cli/test_kanban_decompose.py.",
         "assignee": "builder", "parents": [], "workspace_kind": "scratch"},
    ]
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder"]))
    assert reason == ""
    assert children[0]["workspace_kind"] == "worktree"


def test_review_child_reassigned_to_reviewer_when_profile_exists():
    """(c) ``reviewer`` in the roster wins over the LLM's assignee choice."""
    payload = [
        {"title": "Implement it", "body": "edit hermes_cli/x.py", "assignee": "builder", "parents": []},
        {"title": "Review the change", "body": "review the diff", "assignee": "builder", "parents": [0]},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert children[1]["assignee"] == "reviewer"
    assert any("reassigned from 'builder' to 'reviewer'" in r for r in repairs)


def test_review_child_keeps_llm_assignee_without_reviewer_profile():
    payload = [
        {"title": "Implement it", "body": "edit hermes_cli/x.py", "assignee": "builder", "parents": []},
        {"title": "Verify it", "body": "check it", "assignee": "scout", "parents": [0]},
    ]
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "scout"]))
    assert reason == ""
    assert children[1]["assignee"] == "scout"


def test_implement_title_wins_over_verify_mention_in_body():
    """An implement child that says 'verify the change' in its acceptance
    criteria is not a review child; a body-only review child still is."""
    payload = [
        {"title": "Implement the guard",
         "body": "Implement X and run pytest to verify the change works.",
         "assignee": "builder", "parents": []},
        {"title": "Final pass", "body": "review the diff and report",
         "assignee": "scout", "parents": []},
    ]
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "scout", "reviewer"]),
    )
    assert reason == ""
    assert children[0]["assignee"] == "builder"
    assert children[1]["assignee"] == "reviewer"
    assert children[1]["parents"] == [0]


@pytest.mark.parametrize("title", [
    # Implement-head titles that merely NAME validation/verification/audit.
    "Implement input validation for config keys",
    "Add validation to the decomposer",
    "Implement push-claim verification guard",
    "Harden kanban auto-decomposer with deterministic post-validation",
    "Implement spawn-time skill validation + fatal-raise removal with hermetic tests",
    "Update hermetic CLI tests to validate fast sync and env inheritance",
    "Extend shared lane enums, version guards, and validation scripts",
    "Fix the audit log rotation",
])
def test_implement_head_title_with_review_word_is_not_a_review_child(title):
    assert decomp._is_review_child(title, "") is False


@pytest.mark.parametrize("title", [
    "Review the change",
    "Verify the fix",
    "QA pass",
    "Audit the change",
    "Land the PR",
])
def test_review_head_title_is_a_review_child(title):
    assert decomp._is_review_child(title, "") is True


def test_implement_titles_with_validation_words_keep_builder_and_no_parents():
    """A validation-word implement sibling is NOT a review child: it must stay
    on builder and wait for nobody, instead of being reassigned to reviewer and
    serialised behind unrelated siblings."""
    payload = [
        {"title": "Implement the guard", "body": "Edit hermes_cli/x.py",
         "assignee": "builder", "parents": []},
        {"title": "Implement input validation for config keys",
         "body": "Edit hermes_cli/config.py to validate keys.",
         "assignee": "builder", "parents": []},
        {"title": "Add validation to the decomposer",
         "body": "Edit hermes_cli/kanban_decompose.py to add validation.",
         "assignee": "builder", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert [c["title"] for c in children] == [
        "Implement the guard",
        "Implement input validation for config keys",
        "Add validation to the decomposer",
    ]
    for child in children:
        assert child["assignee"] == "builder"
        assert child["parents"] == []
    assert not any("review task" in r for r in repairs)


def test_review_and_verify_titles_reassign_to_reviewer_and_wait_for_implement():
    payload = [
        {"title": "Implement the guard", "body": "Edit hermes_cli/x.py",
         "assignee": "builder", "parents": []},
        {"title": "Review the change", "body": "review the diff",
         "assignee": "builder", "parents": []},
        {"title": "Verify the fix", "body": "run the tests",
         "assignee": "builder", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert children[1]["assignee"] == "reviewer"
    assert children[2]["assignee"] == "reviewer"
    assert children[1]["parents"] == [0]
    assert children[2]["parents"] == [0]
    assert sum("reassigned from 'builder' to 'reviewer'" in r for r in repairs) == 2
    assert sum("inferred parents [0]" in r for r in repairs) == 2


_IMPLEMENT_VERB_VALIDATE_TITLES = [
    "Lower WAL journal limit and validate retention caps sum",
    "Tune retention caps and validate the sum",
    "Cap WAL growth and validate the bound",
    "Raise the ceiling after validating the caps",
    "Set retention caps and validate the total",
    "Align prune batches and validate the timing",
    "Switch checkpoint mode and validate the WAL",
    "Bump journal limit and validate the bound",
    "Wire a validation guard into the decomposer",
    "Roll back the cap change after validating",
    "Adjust the retention caps and validate the sum",
    "Tighten the cap and validate the sum",
    "Enforce the fleet ceiling and validate the sum",
    "Prune stale worktrees and validate the result",
    "Rebase the lane and validate the tests",
]


@pytest.mark.parametrize("title", _IMPLEMENT_VERB_VALIDATE_TITLES)
def test_implement_verb_title_with_validate_token_is_implement_child(title):
    """Regression for t_60c3a1b9: an implementation title carrying a later
    'validate' token is an implement child, assigned to builder even when the
    decomposer LLM picked the reviewer profile for it."""
    assert decomp._is_review_child(title, "") is False
    payload = [
        {"title": title, "body": "Edit sqlite_support.py and commit in the worktree.",
         "assignee": "reviewer", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert len(children) == 1
    assert children[0]["assignee"] == "builder"
    assert children[0]["parents"] == []
    assert any(
        "implementation task reassigned from 'reviewer' to 'builder'" in r for r in repairs
    )


def test_exact_incident_title_is_implement_child_builder_with_review_sibling():
    """The live t_60c3a1b9 title beside its review sibling: implement side on
    builder (never reviewer), review sibling on reviewer waiting on it."""
    payload = [
        {"title": "Lower WAL journal limit and validate retention caps sum",
         "body": "Edit sqlite_support.py: lower the WAL limit and validate the caps sum.",
         "assignee": "reviewer", "parents": []},
        {"title": "Review prune, WAL/meta, retention, compaction, and cleanup work",
         "body": "Review the diff and report findings.", "assignee": "builder", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert children[0]["assignee"] == "builder"
    assert children[0]["parents"] == []
    assert children[1]["assignee"] == "reviewer"
    assert children[1]["parents"] == [0]
    assert not any("review task reassigned" in r and "tasks[0]" in r for r in repairs)


@pytest.mark.parametrize("title", [
    "Review prune, WAL/meta, retention, compaction, and cleanup work",
    "Review the change",
    "Review decomposer role-inversion fix and regression tests",
    "Review WAL journal limit and validation guard",
    "Verify the fix after the update",
    "Validate the retention caps sum",
    "QA pass",
    "Audit the change",
    "Land the PR",
])
def test_review_head_titles_stay_review_child_and_reviewer(title):
    """Positive controls: every Review/Verify/Validate/QA/Audit/Land title is
    still a review child assigned to reviewer, waiting on its implement sibling."""
    assert decomp._is_review_child(title, "") is True
    payload = [
        {"title": "Implement the guard", "body": "edit hermes_cli/x.py",
         "assignee": "builder", "parents": []},
        {"title": title, "body": "review the diff", "assignee": "builder", "parents": []},
    ]
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "reviewer"]))
    assert reason == ""
    assert children[0]["assignee"] == "builder"
    assert children[1]["assignee"] == "reviewer"
    assert children[1]["parents"] == [0]


def test_no_non_review_title_ever_receives_reviewer_assignee():
    """Every child the LLM labels reviewer is either a review title (kept on
    reviewer) or an implementation title moved to builder."""
    payload = [
        {"title": "Lower WAL journal limit and validate retention caps sum",
         "body": "Edit sqlite_support.py", "assignee": "reviewer", "parents": []},
        {"title": "Chunk TTL prune and validate receipt writes",
         "body": "Edit persistence/sqlite/housekeeping/maintenance.py",
         "assignee": "reviewer", "parents": []},
        {"title": "Implement the guard", "body": "Edit hermes_cli/x.py",
         "assignee": "reviewer", "parents": []},
        {"title": "Review prune, WAL/meta, retention, compaction, and cleanup work",
         "body": "Review the diff", "assignee": "reviewer", "parents": []},
    ]
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "reviewer"]))
    assert reason == ""
    reviewer_children = [c for c in children if c["assignee"] == "reviewer"]
    assert [c["title"] for c in reviewer_children] == [
        "Review prune, WAL/meta, retention, compaction, and cleanup work"
    ]
    for child in children:
        if child["assignee"] == "reviewer":
            assert decomp._is_review_child(child["title"], child["body"]) is True
        else:
            assert child["assignee"] == "builder"


def test_reviewer_assigned_implementation_sibling_is_reassigned_for_review_child():
    """Sibling independence (t_60c3a1b9): a review child must not wait on an
    implementation sibling the LLM assigned to the reviewer profile — the
    reviewer would have to author then review the same code. The sibling moves
    to builder and the review child keeps its [0] dependency."""
    payload = [
        {"title": "Lower WAL journal limit and validate retention caps sum",
         "body": "Edit sqlite_support.py", "assignee": "reviewer", "parents": []},
        {"title": "Review prune, WAL/meta, retention, compaction, and cleanup work",
         "body": "Review the diff", "assignee": "reviewer", "parents": [0]},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )
    assert reason == ""
    assert children[0]["assignee"] == "builder"
    assert children[1]["assignee"] == "reviewer"
    assert children[1]["parents"] == [0]
    assert any(
        "implementation sibling of review task 1 reassigned from 'reviewer' to 'builder'"
        in r for r in repairs
    )


def test_sibling_independence_conflict_blocks_when_no_implementation_profile_exists():
    """No implementation-role profile in the roster: the reviewer-assigned
    implementation sibling cannot be reassigned, so the decomposition is
    rejected with a diagnostic naming both conflicting children."""
    payload = [
        {"title": "Lower WAL journal limit and validate retention caps sum",
         "body": "Edit sqlite_support.py", "assignee": "reviewer", "parents": []},
        {"title": "Review prune, WAL/meta, retention, compaction, and cleanup work",
         "body": "Review the diff", "assignee": "reviewer", "parents": [0]},
    ]
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["reviewer"], default_assignee="reviewer"),
    )
    assert children == []
    assert "tasks[1] review child waits on tasks[0]" in reason
    assert "no implementation-role profile" in reason


def test_implement_child_on_reviewer_rejected_when_roster_has_only_reviewer():
    payload = [
        {"title": "Lower WAL journal limit and validate retention caps sum",
         "body": "Edit sqlite_support.py", "assignee": "reviewer", "parents": []},
    ]
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["reviewer"], default_assignee="reviewer"),
    )
    assert children == []
    assert "tasks[0] is an implementation task assigned to 'reviewer'" in reason


def test_implementation_child_moves_to_wiki_keeper_when_builder_is_absent():
    payload = [
        {"title": "Update wiki systems page for retention caps",
         "body": "Edit the knowledge wiki page.", "assignee": "reviewer", "parents": []},
    ]
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["reviewer", "wiki-keeper"], default_assignee="wiki-keeper"),
    )
    assert reason == ""
    assert children[0]["assignee"] == "wiki-keeper"


def test_invalid_parent_index_rejects_payload_without_crashing():
    """(d) Out-of-range/self/malformed parent indices reject the fan-out
    instead of emitting a graph with a silently missing edge."""
    for bad_parents in ([99], [-1], [0], ["0"], [True]):
        payload = [
            {"title": "Implement it", "body": "edit hermes_cli/x.py", "assignee": "builder",
             "parents": bad_parents},
            {"title": "Verify it", "body": "check it", "assignee": "reviewer", "parents": [0]},
        ]
        children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "reviewer"]))
        assert children == []
        assert "tasks[0]" in reason

    not_a_list = [{"title": "Implement it", "body": "edit hermes_cli/x.py", "assignee": "builder",
                   "parents": "0"}]
    children, reason = decomp._clean_children("t_x", not_a_list, _routing(["builder"]))
    assert children == []
    assert "must be a list" in reason


def test_apply_fanout_rejects_invalid_parent_index_and_leaves_root_in_triage(kanban_home):
    """The rejected payload never reaches the DB: the root stays in triage so
    the dispatcher can retry instead of fanning out a broken graph."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", triage=True)
    routing = _routing(["builder", "reviewer"])
    parsed = {
        "fanout": True,
        "tasks": [
            {"title": "Implement it", "body": "edit hermes_cli/x.py", "assignee": "builder",
             "parents": [7]},
            {"title": "Verify it", "body": "check it", "assignee": "reviewer", "parents": [0]},
        ],
    }
    outcome = decomp._apply_fanout(tid, parsed, routing, "me")
    assert outcome.ok is False
    assert "out-of-range" in outcome.reason
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "triage"


def test_decompose_repairs_incident_payload_end_to_end(kanban_home):
    """Regression for t_bdaf11fc: unlinked review child + wrong assignee +
    repo child on scratch are all repaired before the graph is created."""
    repo = _make_repo(kanban_home / "hermes-agent")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="harden decomposer", triage=True)
    llm_payload = jsonlib.dumps({
        "fanout": True,
        "rationale": "implement then review",
        "tasks": [
            {"title": "Implement guard", "body": "Edit hermes_cli/kanban_decompose.py to add validation.",
             "assignee": "builder", "parents": [], "workspace_kind": "scratch"},
            {"title": "Review the guard", "body": "review the diff and report",
             "assignee": "builder", "parents": []},
        ],
    })
    patches = _patch_list_profiles(["orchestrator", "builder", "reviewer"])
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(llm_payload):
            outcome = decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()

    assert outcome.ok, outcome.reason
    assert len(outcome.repairs) >= 3
    with kbc.connect() as conn:
        impl = kb.get_task(conn, outcome.child_ids[0])
        review = kb.get_task(conn, outcome.child_ids[1])
        links = conn.execute(
            "SELECT parent_id, child_id FROM task_links WHERE child_id IN (?, ?)",
            (impl.id, review.id),
        ).fetchall()
    assert impl.workspace_kind == "worktree"
    assert Path(impl.workspace_path).resolve() == repo.resolve()
    assert review.assignee == "reviewer"
    assert review.status == "todo"  # waits for the implement child
    assert (impl.id, review.id) in {(row["parent_id"], row["child_id"]) for row in links}


# --------------------------------------------------------------------------- #
# Pipeline order: review before operator gates (2026-12-29 audit, defect 3)
# --------------------------------------------------------------------------- #
def test_decomposition_template_orders_operator_gates_after_review():
    """The decomposer prompt states implement -> review -> operator gate, and
    names the gate steps (gateway restart, downtime compaction) only after review."""
    block = decomp.operator_gate_ordering_rules()
    assert block in decomp._SYSTEM_PROMPT

    stages = [
        line.split("[", 1)[1].split("]", 1)[0]
        for line in block.splitlines()
        if line.startswith("  - [")
    ]
    assert stages == ["implement", "review", "operator_gate"]

    prompt = decomp._SYSTEM_PROMPT
    review_at = prompt.index("[review]")
    gate_at = prompt.index("[operator_gate]")
    assert review_at < gate_at
    gate_text = prompt[gate_at:]
    assert "hermes-gateway restart" in gate_text
    assert "downtime" in gate_text
    # The gate waits on the review child — review never names the gate as a parent.
    assert 'with the review child\'s index in "parents"' in gate_text
    assert "review never waits behind a downtime window" in prompt[review_at:gate_at]


@pytest.mark.parametrize("title", [
    "USER GATE: restart hermes-gateway after landing",
    "Operator gate: downtime compaction of sessions",
    "Restart hermes-gateway and confirm it is live",
    "Downtime compaction of state.db",
])
def test_operator_gate_titles_are_operator_gates(title):
    assert decomp._is_operator_gate_child(title, "") is True


@pytest.mark.parametrize("title", [
    "Review the gateway restart change",
    "Verify post-restart gateway health",
    "Implement gateway restart handoff",
    "Implement downtime compaction for sessions",
    "Fix state.db retention",
])
def test_review_and_implement_titles_are_not_operator_gates(title):
    assert decomp._is_operator_gate_child(title, "") is False


def test_review_child_drops_operator_gate_parent_and_gate_waits_for_review():
    """A review child that named the USER GATE in its parents runs before the
    gate (its edge is dropped), and the gate is wired to wait on the review."""
    payload = [
        {"title": "Implement the retention change", "body": "edit hermes_cli/x.py",
         "assignee": "builder", "parents": []},
        {"title": "Review the retention change", "body": "review the diff",
         "assignee": "builder", "parents": [2]},
        {"title": "USER GATE: restart hermes-gateway after landing",
         "body": "restart the gateway once the review passes",
         "assignee": "builder", "parents": []},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )

    assert reason == ""
    assert children[1]["parents"] == [0]  # review waits on implement, never the gate
    assert children[2]["parents"] == [1]  # gate runs strictly after review
    assert any("review task waited on operator gate [2]" in r for r in repairs)
    assert any("operator gate did not follow review" in r for r in repairs)


def test_operator_gate_listed_before_review_is_reordered_downstream():
    """The LLM's list order does not matter: a gate between implement and review
    is still given the review child as its parent."""
    payload = [
        {"title": "Implement the fix", "body": "edit hermes_cli/kanban_decompose.py",
         "assignee": "builder", "parents": []},
        {"title": "USER GATE: restart hermes-gateway", "body": "restart the gateway",
         "assignee": "builder", "parents": [0]},
        {"title": "Review the fix", "body": "review the diff",
         "assignee": "builder", "parents": [0]},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children(
        "t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs,
    )

    assert reason == ""
    assert children[2]["parents"] == [0]
    assert children[1]["parents"] == [0, 2]
    assert any("operator gate did not follow review" in r for r in repairs)


def test_gate_body_mention_with_implement_title_stays_implement():
    """An implement card whose body mentions a gateway restart is code work, not
    the operator gate: it keeps its own edge and gains no review parent."""
    payload = [
        {"title": "Implement gateway restart handoff",
         "body": "Edit hermes_cli/gateway.py so a gateway restart hands off cleanly.",
         "assignee": "builder", "parents": []},
        {"title": "Review the handoff", "body": "review the diff",
         "assignee": "reviewer", "parents": [0]},
    ]
    repairs: list[str] = []
    children, reason = decomp._clean_children("t_x", payload, _routing(["builder", "reviewer"]), repairs=repairs)

    assert reason == ""
    assert children[0]["parents"] == []
    assert children[1]["parents"] == [0]
    assert not any("operator gate" in r for r in repairs)
