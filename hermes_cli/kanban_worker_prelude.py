"""Shared worker prelude for Kanban cards: the one canonical Step-0 block + execution rules.

Card bodies used to repeat the full Step-0 knowledge-lookup block (and sometimes the kanban
lifecycle contract) on every card, which multiplied prompt tokens across every turn/attempt
and inflated the worker context. This module owns the canonical wording ONCE:

* :func:`strip_worker_boilerplate` removes embedded Step-0 blocks and duplicated kanban
  lifecycle boilerplate from a card body before it is rendered.
* :func:`build_worker_prelude` renders the shared preamble a worker reads once: the canonical
  Step-0 block when the card is wiki-owning (or carried a Step-0 block), the no-execute_code
  execution rule, the review-evidence rule, and a pointer to the kanban-lifecycle protocol
  that already lives in the worker's system prompt (``agent/prompt_builder.KANBAN_GUIDANCE``).

``STEP0_BLOCK`` mirrors ``~/.hermes/scripts/knowledge_intake_sweep.py::STEP0_BLOCK`` verbatim
and is the only copy that should appear in worker-facing output. The worker path works
without ``execute_code``, ``python3 -c`` or heredocs: the prelude names ``python3 <scriptfile>``
as the permitted form and no code in this module relies on the denied ones.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# Canonical verb-first knowledge lookup block: keep byte-identical with
# ``~/.hermes/scripts/knowledge_intake_sweep.py::STEP0_BLOCK`` (the sweep renders the same
# wording for authored cards; tests assert both copies agree while the script is present).
STEP0_BLOCK = """## Step 0 — KNOWLEDGE LOOKUP (verb-first, MANDATORY)
This card touches the knowledge wiki. Before any other action, query the index:
  python3 ~/.hermes/scripts/wiki_index.py search "<your query>"
(verbs: search | backlinks | related | outline | related_skills | goals_query)
- <=2 BM25 phrasing retries (strip qualifiers, use single tokens/aliases) BEFORE any grep.
- grep/search_files/read_file over ~/knowledge/wiki is legal only after 2 failed verb
  attempts AND with a concrete file target — record which attempts failed.
- Structure questions: `outline <slug>` first, not a whole-page read.
- Provenance ("what grounds X"): `related` + `backlinks`, not grep.
- Do NOT use `execute_code`, `python3 -c`, or `python3 - <<'PY'` — all three are
  auto-denied in a worker session. `python3 <scriptfile>` is permitted.
Then record `wiki_lookup: {verbs:[...], fallback_reason: null|<text>}` in completion metadata.
"""

WORKER_EXECUTION_RULE = (
    "- **Shell/Python in a worker session:** write a script file under the workspace and run "
    "`python3 <scriptfile>` (permitted). `execute_code`, `python3 -c`, and `python3 - <<'PY'` "
    "heredocs are auto-denied — never propose or depend on them.\n"
    "- **Workspace:** `cd $HERMES_KANBAN_WORKSPACE` before file operations; the branch is "
    "`${HERMES_KANBAN_BRANCH:-wt/$HERMES_KANBAN_TASK}`. Commit locally; never push.\n"
    "- **Kanban lifecycle:** follow the Kanban task execution protocol already in your system "
    "prompt. End with a landed `kanban_complete`, `kanban_request_review`, "
    "`kanban_request_changes`, `kanban_block`, or `kanban_schedule` call — a plain-text reply "
    "is not a terminal state. A refused terminal call is not a handoff: read the result and "
    "re-file it.\n"
    "- **Review evidence:** implementer handoffs must include preservation/backup-diff evidence "
    "(backup path + sha256, diff summary) for any modification to protected or existing files. "
    "Review is capped at 2 rounds before triage/escalation.\n"
    "- **Mega-card slicing:** if a card exceeds one bounded run, split the remaining work into "
    "small dependent `kanban_create` child cards with explicit `parents=[...]` instead of "
    "starting a second sprawling objective in one run.\n"
)

_WIKI_TOKENS = ("knowledge/wiki", "~/knowledge/wiki", "wiki", "index", "verb", "provenance", "doctrine", "ground")

_STEP0_HEADING_RE = re.compile(r"^#{1,3}\s*Step\s*0\b.*$", re.IGNORECASE | re.MULTILINE)
_STEP0_PARA_RE = re.compile(r"^(?:\*\*|__)?Step\s*0\b[^\n]*(?:\n(?!\s*(?:\n|#))[^\n]*)*", re.IGNORECASE | re.MULTILINE)
_LIFECYCLE_HEADING_RE = re.compile(
    r"^#{1,3}\s*Kanban\s+(?:task\s+execution\s+protocol|lifecycle|worker\s+(?:protocol|lifecycle))\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _drop_section_to_next_heading(text: str, match: re.Match[str]) -> str:
    """Remove from ``match`` start up to the next markdown heading (or end)."""
    start = match.start()
    rest = text[match.end():]
    next_heading = _HEADING_RE.search(rest)
    end = match.end() + (next_heading.start() if next_heading else len(rest))
    return text[:start] + text[end:]


def strip_worker_boilerplate(body: Optional[str]) -> str:
    """Remove repeated Step-0 / kanban-lifecycle boilerplate from a card body.

    Only the known boilerplate shapes are removed; the author's spec prose is untouched.
    """
    if not body:
        return ""
    text = str(body)
    # Embedded canonical protocol block (full KANBAN_GUIDANCE paste) is stripped wholesale.
    try:
        from agent.prompt_builder import KANBAN_GUIDANCE

        if KANBAN_GUIDANCE and KANBAN_GUIDANCE in text:
            text = text.replace(KANBAN_GUIDANCE, "")
    except Exception:  # health: allow BLE001 -- prompt_builder is optional for pure rendering
        pass
    while True:
        match = _STEP0_HEADING_RE.search(text)
        if not match:
            break
        text = _drop_section_to_next_heading(text, match)
    while True:
        match = _LIFECYCLE_HEADING_RE.search(text)
        if not match:
            break
        text = _drop_section_to_next_heading(text, match)
    text = _STEP0_PARA_RE.sub("", text)
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def body_has_step0(body: Optional[str]) -> bool:
    if not body:
        return False
    return bool(_STEP0_HEADING_RE.search(body) or _STEP0_PARA_RE.search(body))


def is_wiki_owning(title: Optional[str], body: Optional[str]) -> bool:
    """Whether the card touches the knowledge wiki (mirrors knowledge_intake_sweep's predicate)."""
    blob = f"{title or ''} {body or ''}".lower()
    return any(token in blob for token in _WIKI_TOKENS)


def build_worker_prelude(*, title: Optional[str] = None, body: Optional[str] = None) -> str:
    """The shared worker preamble rendered once per card context.

    The canonical Step-0 block appears when the card is wiki-owning or originally carried a
    Step-0 block (its wording is never repeated in the stripped body).
    """
    include_step0 = body_has_step0(body) or is_wiki_owning(title, body)
    parts: list[str] = ["## Worker prelude", ""]
    if include_step0:
        parts.append(STEP0_BLOCK.rstrip())
        parts.append("")
    parts.append("### Worker execution rules")
    parts.append(WORKER_EXECUTION_RULE.rstrip())
    return "\n".join(parts).rstrip() + "\n"


def render_worker_task_context(task: Any, *, now: Optional[int] = None) -> dict[str, Any]:
    """Small convenience wrapper used by ``build_worker_context`` and tests.

    Returns ``{"prelude": str, "body": stripped_body, "had_step0": bool}`` — pure, no I/O.
    """
    title = getattr(task, "title", "") or ""
    body = getattr(task, "body", "") or ""
    return {
        "prelude": build_worker_prelude(title=title, body=body),
        "body": strip_worker_boilerplate(body),
        "had_step0": body_has_step0(body),
    }


__all__ = [
    "STEP0_BLOCK",
    "WORKER_EXECUTION_RULE",
    "body_has_step0",
    "build_worker_prelude",
    "is_wiki_owning",
    "render_worker_task_context",
    "strip_worker_boilerplate",
]
