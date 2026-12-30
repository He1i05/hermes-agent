"""Commit-ancestry landing gate (2026-12-29 board audit, defect 3).

A landing card closed ``done`` while the target branch HEAD had not advanced
(``t_c3e4b955``: ``git merge-base --is-ancestor 941c20c9e5 carry/v1.1.1-lane``
exited 1).  The gate must keep *branch staged* (work on a branch, PR open) apart
from *landed on target* (ancestry verified against the target branch ref), and
a refusal must quote the exact command and exit code it ran.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_landing_gate as gate


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _cherry_pick(repo: Path, commit: str) -> None:
    """Cherry-pick with a shifted committer date so the pick gets its own SHA.

    An identical committer date reproduces the original commit hash and the pick
    fast-forwards to the same commit — plain ancestry, not patch equivalence.
    """
    env = {**os.environ, "GIT_COMMITTER_DATE": "2030-01-01T00:00:00+0000"}
    subprocess.run(
        ["git", "-C", str(repo), "cherry-pick", commit],
        capture_output=True, text=True, check=True, env=env,
    )


def _render(repo: Path, *args: str) -> str:
    return shlex.join(["git", "-C", str(repo), *args])


@pytest.fixture
def repo(tmp_path):
    """Real git repo: ``main`` at one commit; ``side`` has a commit NOT on main."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "t")
    (root / "a.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-q", "-m", "one")
    base = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "-b", "side")
    (root / "b.txt").write_text("two\n", encoding="utf-8")
    _git(root, "add", "b.txt")
    _git(root, "commit", "-q", "-m", "two")
    side = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    return {"path": root, "base": base, "side": side}


# --------------------------------------------------------------------------- #
# failing case: tip not an ancestor of target
# --------------------------------------------------------------------------- #
def test_tip_not_ancestor_of_target_refuses_and_names_the_failing_command(repo):
    result = gate.verify_landing(str(repo["path"]), repo["side"], "main")
    main_sha = _git(repo["path"], "rev-parse", "main")

    assert result.state == gate.BRANCH_STAGED
    assert result.landed is False
    assert result.method is None

    failing = result.decisive_failure()
    assert failing is not None
    assert failing.command == _render(
        repo["path"], "merge-base", "--is-ancestor", repo["side"], main_sha
    )
    assert failing.exit_code == 1

    reason = result.refusal_reason()
    assert failing.command in reason
    assert "exit 1" in reason
    assert "kanban_request_changes" in reason
    # Branch staged is never reported as landed.
    assert result.state != gate.LANDED


def test_refusal_quotes_the_exact_command_a_reviewer_can_paste(repo):
    result = gate.verify_landing(str(repo["path"]), "side", "main")
    reason = result.refusal_reason()
    main_sha = _git(repo["path"], "rev-parse", "main")
    assert _render(
        repo["path"], "merge-base", "--is-ancestor", repo["side"], main_sha
    ) in reason
    assert "branch_staged" in reason


# --------------------------------------------------------------------------- #
# positive control: tip is an ancestor of target
# --------------------------------------------------------------------------- #
def test_tip_ancestor_of_target_is_landed(repo):
    head = _git(repo["path"], "rev-parse", "main")
    result = gate.verify_landing(str(repo["path"]), repo["base"], "main")

    assert result.state == gate.LANDED
    assert result.landed is True
    assert result.method == gate.METHOD_ANCESTOR
    assert result.refusal_reason() == ""
    assert result.decisive_failure() is None
    assert result.checks[-1].command == _render(
        repo["path"], "merge-base", "--is-ancestor", repo["base"], head
    )
    assert result.checks[-1].exit_code == 0


def test_fast_forwarded_tip_is_landed(repo):
    _git(repo["path"], "merge", "-q", "--ff-only", "side")
    result = gate.verify_landing(str(repo["path"]), "side", "main")
    assert result.landed is True
    assert result.method == gate.METHOD_ANCESTOR


# --------------------------------------------------------------------------- #
# cherry-pick equivalence (the alternative landing form)
# --------------------------------------------------------------------------- #
def test_cherry_picked_tip_is_landed_by_patch_equivalence(repo):
    _cherry_pick(repo["path"], repo["side"])
    main_sha = _git(repo["path"], "rev-parse", "main")

    result = gate.verify_landing(str(repo["path"]), repo["side"], "main")

    assert result.landed is True
    assert result.method == gate.METHOD_CHERRY_PICK_EQUIVALENT
    assert result.refusal_reason() == ""
    assert result.checks[-1].command == _render(
        repo["path"], "cherry", main_sha, repo["side"]
    )
    assert result.checks[-1].exit_code == 0


def test_cherry_pick_equivalence_refuses_when_disabled(repo):
    _cherry_pick(repo["path"], repo["side"])

    result = gate.verify_landing(
        str(repo["path"]), repo["side"], "main", allow_cherry_pick_equivalence=False
    )

    assert result.state == gate.BRANCH_STAGED
    assert result.landed is False
    assert result.method is None
    assert "cherry-pick equivalence was not checked" in result.detail
    assert result.decisive_failure().exit_code == 1


def test_unrelated_commit_on_target_is_not_cherry_pick_equivalent(repo):
    # Target advanced with a DIFFERENT change: not a cherry-pick of the tip.
    (repo["path"] / "c.txt").write_text("three\n", encoding="utf-8")
    _git(repo["path"], "add", "c.txt")
    _git(repo["path"], "commit", "-q", "-m", "unrelated")

    result = gate.verify_landing(str(repo["path"]), repo["side"], "main")

    assert result.state == gate.BRANCH_STAGED
    assert result.landed is False
    assert result.method is None
    assert "no equivalent patch" in result.detail


# --------------------------------------------------------------------------- #
# unresolved refs fail closed
# --------------------------------------------------------------------------- #
def test_unresolvable_tip_is_not_landed(repo):
    result = gate.verify_landing(str(repo["path"]), "no-such-ref", "main")
    assert result.state == gate.BRANCH_STAGED
    assert result.tip_sha is None
    assert "does not resolve" in result.detail
    assert result.decisive_failure().exit_code != 0
    assert _render(repo["path"], "rev-parse", "--verify", "--quiet", "no-such-ref^{commit}") in (
        result.refusal_reason()
    )


def test_unresolvable_target_is_not_landed(repo):
    result = gate.verify_landing(str(repo["path"]), repo["side"], "no-such-branch")
    assert result.state == gate.BRANCH_STAGED
    assert result.target_sha is None
    assert "does not resolve" in result.detail


# --------------------------------------------------------------------------- #
# metadata shape
# --------------------------------------------------------------------------- #
def test_metadata_lists_every_check_in_order_with_exit_codes(repo):
    result = gate.verify_landing(str(repo["path"]), repo["side"], "main")
    payload = result.as_metadata()

    assert payload["landed"] is False
    assert payload["state"] == gate.BRANCH_STAGED
    assert payload["tip_sha"] == repo["side"]
    assert payload["target_sha"] == _git(repo["path"], "rev-parse", "main")
    assert [c["exit_code"] for c in payload["checks"]] == [0, 0, 1, 0]
    assert "merge-base --is-ancestor" in payload["checks"][2]["command"]
    json.dumps(payload)  # JSON-serialisable for completion metadata


# --------------------------------------------------------------------------- #
# CLI surface: `hermes kanban landing-gate`
# --------------------------------------------------------------------------- #
def _run(argv: list[str], capsys) -> tuple[int, str]:
    parser = kc.build_parser(argparse.ArgumentParser().add_subparsers(dest="_top"))
    rc = kc.kanban_command(parser.parse_args(argv))
    return rc, capsys.readouterr().out


def test_cli_landing_gate_exit_code_1_when_branch_staged(repo, tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    rc, out = _run(
        ["landing-gate", repo["side"], "--target", "main", "--repo", str(repo["path"])],
        capsys,
    )
    assert rc == 1
    assert "LANDING GATE REFUSED" in out
    assert "merge-base --is-ancestor" in out
    # The gate opens no board DB: no kanban.db was created under HERMES_HOME.
    assert not (home / "kanban.db").exists()


def test_cli_landing_gate_exit_code_0_when_landed(repo, tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    rc, out = _run(
        ["landing-gate", repo["base"], "--target", "main", "--repo", str(repo["path"])],
        capsys,
    )
    assert rc == 0
    assert out.startswith("LANDED")
    assert "ancestor" in out


def test_cli_landing_gate_json_output(repo, tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    rc, out = _run(
        ["landing-gate", repo["side"], "--target", "main", "--repo", str(repo["path"]), "--json"],
        capsys,
    )
    assert rc == 1
    payload = json.loads(out)
    assert payload["state"] == gate.BRANCH_STAGED
    assert payload["landed"] is False
    assert payload["refusal"]
    assert any(c["exit_code"] == 1 for c in payload["checks"])
