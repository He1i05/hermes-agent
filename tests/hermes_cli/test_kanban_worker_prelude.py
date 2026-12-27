"""Shared worker prelude: canonical Step-0 once, boilerplate stripped, execution rules present."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_worker_prelude as prelude


def test_strip_worker_boilerplate_removes_step0_and_lifecycle_only():
    body = (
        "## Step 0 — KNOWLEDGE LOOKUP (verb-first, MANDATORY)\n"
        "This card touches the knowledge wiki. Before any other action...\n"
        "- <=2 BM25 phrasing retries\n"
        "Then record `wiki_lookup` in completion metadata.\n\n"
        "## Goal\n"
        "Implement the bounded thing with a real test.\n\n"
        "## Kanban task execution protocol\n"
        "1. Orient. Call kanban_show() first.\n"
        "2. Work inside the workspace.\n\n"
        "## Acceptance\n"
        "- tests pass\n"
    )
    cleaned = prelude.strip_worker_boilerplate(body)
    assert "Step 0" not in cleaned
    assert "Kanban task execution protocol" not in cleaned
    assert "## Goal" in cleaned and "Implement the bounded thing" in cleaned
    assert "## Acceptance" in cleaned and "- tests pass" in cleaned

    condensed = (
        'Step 0 (mandatory): query the knowledge wiki before any other action: '
        '`python3 ~/.hermes/scripts/wiki_index.py search "x"`. Do not use execute_code.\n\n'
        "## Goal\nKeep this paragraph.\n"
    )
    cleaned2 = prelude.strip_worker_boilerplate(condensed)
    assert "Step 0 (mandatory)" not in cleaned2
    assert cleaned2.strip() == "## Goal\nKeep this paragraph."

    empty = prelude.strip_worker_boilerplate("")
    assert empty == ""


def test_strip_step0_heading_keeps_following_unheaded_task_prose():
    """Scout defect D1: a Step-0 heading block followed by unheaded task prose keeps that prose."""
    body = (
        prelude.STEP0_BLOCK
        + "\n"
        + "CRITICAL requirement: keep every backup under /srv/backups intact.\n"
    )
    cleaned = prelude.strip_worker_boilerplate(body)
    assert "Step 0" not in cleaned
    assert "wiki_index.py search" not in cleaned
    assert "CRITICAL requirement" in cleaned
    assert "keep every backup under /srv/backups intact." in cleaned

    # Variant Step-0 heading + boilerplate wording (not the exact STEP0_BLOCK) + unheaded prose
    # after a blank line.
    variant = (
        "## Step 0 — KNOWLEDGE LOOKUP (manual)\n"
        "- <=2 BM25 phrasing retries\n"
        "- Do NOT use `execute_code`; python3 <scriptfile> is permitted.\n"
        "Then record `wiki_lookup` in completion metadata.\n\n"
        "IMPORTANT: also update the CHANGELOG.\n"
    )
    cleaned_variant = prelude.strip_worker_boilerplate(variant)
    assert "Step 0" not in cleaned_variant
    assert "BM25" not in cleaned_variant
    assert "IMPORTANT: also update the CHANGELOG." in cleaned_variant

    # A Step-0 heading immediately followed by prose drops only the heading line.
    heading_only = "## Step 0 — NOTES\nKeep this unheaded paragraph.\n"
    assert prelude.strip_worker_boilerplate(heading_only) == "Keep this unheaded paragraph."

    # Same class for a lifecycle heading: protocol lines go, the prose after them stays.
    lifecycle = (
        "## Kanban task execution protocol\n"
        "1. **Orient.** Call kanban_show() first.\n\n"
        "UNHEADED task note: never push to a remote.\n"
    )
    cleaned_lifecycle = prelude.strip_worker_boilerplate(lifecycle)
    assert "Kanban task execution protocol" not in cleaned_lifecycle
    assert "Orient" not in cleaned_lifecycle
    assert "UNHEADED task note: never push to a remote." in cleaned_lifecycle


def test_build_worker_prelude_canonical_once_and_rules():
    wiki_body = prelude.STEP0_BLOCK + "\n## Goal\nWrite the wiki page.\n"
    out = prelude.build_worker_prelude(title="Update wiki page", body=wiki_body)
    assert out.count("## Step 0 — KNOWLEDGE LOOKUP") == 1
    assert prelude.STEP0_BLOCK.strip() in out
    assert "python3 ~/.hermes/scripts/wiki_index.py search" in out
    assert "`python3 <scriptfile>` is permitted" in out
    assert "execute_code" in out and "auto-denied" in out
    assert "preservation/backup-diff evidence" in out
    assert "capped at 2 rounds" in out
    assert "Mega-card slicing" in out
    assert "kanban_complete" in out and "terminal state" in out
    # repeated blocks in the source body do not multiply the prelude's canonical copy
    twice = prelude.build_worker_prelude(title="Update wiki", body=wiki_body + "\n" + prelude.STEP0_BLOCK)
    assert twice.count("## Step 0 — KNOWLEDGE LOOKUP") == 1


def test_non_wiki_card_gets_no_step0_but_keeps_execution_rules():
    out = prelude.build_worker_prelude(
        title="Fix gateway timeout", body="Adjust the retry timer and add a test."
    )
    assert "## Step 0" not in out
    assert "Worker execution rules" in out
    assert "python3 <scriptfile>" in out
    assert "kanban_request_review" in out
    assert "2 rounds" in out


def test_body_has_step0_and_wiki_owning_predicates():
    assert prelude.body_has_step0("## Step 0 — KNOWLEDGE LOOKUP\n...")
    assert prelude.body_has_step0("Step 0 (mandatory): query the wiki...")
    assert not prelude.body_has_step0("## Goal\nFix the gateway.")
    assert prelude.is_wiki_owning("Update wiki page", "")
    assert prelude.is_wiki_owning("Fix bug", "record provenance for this change")
    assert not prelude.is_wiki_owning("Fix gateway timeout", "Adjust the retry timer.")


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db_path = home / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    kb.init_db(db_path=db_path)
    return {"db": db_path, "kb": kb, "kbc": kbc}


def test_build_worker_context_renders_prelude_once_and_strips_body_boilerplate(board):
    kb, kbc = board["kb"], board["kbc"]
    body = (
        "Step 0 (mandatory): query the knowledge wiki before any other action: "
        '`python3 ~/.hermes/scripts/wiki_index.py search "worker budget"`.\n\n'
        + prelude.STEP0_BLOCK
        + "\n## Goal\nBound the prompt size with a tested ceiling.\n"
        "## Acceptance\n- tests pass\n"
    )
    with kbc.connect_closing(board["db"]) as conn:
        tid = kb.create_task(
            conn, title="Bound worker context", body=body, assignee="builder",
            workspace_kind="scratch",
        )
        ctx = kb.build_worker_context(conn, tid)
    assert ctx.count("## Step 0 — KNOWLEDGE LOOKUP") == 1
    assert "Bound the prompt size with a tested ceiling." in ctx
    assert "Worker execution rules" in ctx
    assert "python3 <scriptfile>" in ctx
    # The rendered body section no longer carries the repeated Step-0 block.
    body_section = ctx.split("## Body", 1)[1]
    assert "Step 0" not in body_section
    assert "## Goal" in body_section


def test_build_worker_context_keeps_unheaded_prose_after_step0_heading(board):
    """Scout defect D1 end-to-end: build_worker_context keeps unheaded task prose after Step-0."""
    kb, kbc = board["kb"], board["kbc"]
    body = (
        prelude.STEP0_BLOCK
        + "\n"
        + "CRITICAL requirement: keep every backup under /srv/backups intact.\n"
    )
    with kbc.connect_closing(board["db"]) as conn:
        tid = kb.create_task(
            conn, title="Restore the backup set", body=body, assignee="builder",
            workspace_kind="scratch",
        )
        ctx = kb.build_worker_context(conn, tid)
    assert ctx.count("## Step 0 — KNOWLEDGE LOOKUP") == 1
    assert "## Body" in ctx, "unheaded task prose must not vanish from the worker context"
    body_section = ctx.split("## Body", 1)[1]
    assert "Step 0" not in body_section
    assert "CRITICAL requirement" in body_section
    assert "keep every backup under /srv/backups intact." in body_section
