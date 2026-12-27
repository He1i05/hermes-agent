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
_STEP0_PARA_RE = re.compile(r"^(?:\*\*|__)?Step\s*0\b", re.IGNORECASE | re.MULTILINE)
_LIFECYCLE_HEADING_RE = re.compile(
    r"^#{1,3}\s*Kanban\s+(?:task\s+execution\s+protocol|lifecycle|worker\s+(?:protocol|lifecycle))\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Known boilerplate lines of the canonical Step-0 knowledge-lookup block. Only lines matching
# this vocabulary are dropped after a Step-0 heading/paragraph: everything else — task prose,
# an unheaded `CRITICAL requirement:` line, a whole paragraph — is preserved.
_STEP0_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"this card touches the knowledge wiki\b"
    r"|python3\s+\S*wiki_index\.py\s+search\b"
    r"|\(verbs:\s*search\b"
    r"|[-*]?\s*(?:<=|<|≤)\s*2\s+bm25\b"
    r"|[-*]?\s*grep/search_files/read_file\s+over\b.*knowledge/wiki\b"
    r"|attempts and with a concrete file target\b"
    r"|[-*]?\s*structure questions:\s*`?outline\b"
    r"|[-*]?\s*provenance\b.*backlinks\b"
    r"|[-*]?\s*do not use\s+`?execute_code\b"
    r"|auto-denied in a worker session\b"
    r"|then record\s+`?wiki_lookup\b"
    r")",
    re.IGNORECASE,
)

# Known lines of a pasted kanban-lifecycle protocol. The canonical KANBAN_GUIDANCE paste is
# removed wholesale before this table runs; these shapes cover abbreviated repeats.
_LIFECYCLE_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"#{2,6}\s*(?:lifecycle|orchestrator mode|reference details that change outcomes|do not)\b"
    r"|you have been assigned one task from the shared board\b"
    r"|\d+[.)]\s*(?:\*\*)?(?:orient|work inside the workspace|heartbeat|block on genuine ambiguity"
    r"|finish with the review model|if follow-up work appears|flag collision hotspots)\b"
    r"|[-*]\s*(?:\*\*)?(?:workspace|deliverables|attachments|created cards)\b"
    r"|\*\*when spawned with\b"
    r")",
    re.IGNORECASE,
)


def _normalized_line(line: str) -> str:
    return line.strip().strip("*_").strip()


def _is_step0_boilerplate_line(line: str) -> bool:
    text = _normalized_line(line)
    return bool(text) and bool(_STEP0_BOILERPLATE_LINE_RE.match(text))


def _is_lifecycle_boilerplate_line(line: str) -> bool:
    text = _normalized_line(line)
    return bool(text) and bool(_LIFECYCLE_BOILERPLATE_LINE_RE.match(text))


def _skip_boilerplate_lines(lines: list[str], index: int, predicate) -> int:
    """Advance past contiguous known-boilerplate lines.

    Blank lines are skipped only when another boilerplate line follows: the scan stops at the
    first non-boilerplate line (task prose) or at a blank line that ends the boilerplate block.
    """
    total = len(lines)
    while index < total:
        if predicate(lines[index]):
            index += 1
            continue
        if not lines[index].strip():
            nxt = index
            while nxt < total and not lines[nxt].strip():
                nxt += 1
            if nxt < total and predicate(lines[nxt]):
                index = nxt
                continue
        break
    return index


def _strip_known_blocks(text: str) -> str:
    """Drop only known Step-0 / kanban-lifecycle boilerplate; preserve all other lines."""
    lines = text.splitlines()
    kept: list[str] = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        if _STEP0_HEADING_RE.match(line):
            index = _skip_boilerplate_lines(lines, index + 1, _is_step0_boilerplate_line)
            continue
        if _LIFECYCLE_HEADING_RE.match(line):
            index = _skip_boilerplate_lines(lines, index + 1, _is_lifecycle_boilerplate_line)
            continue
        if _STEP0_PARA_RE.match(line):
            index = _skip_boilerplate_lines(lines, index + 1, _is_step0_boilerplate_line)
            continue
        kept.append(line)
        index += 1
    return "\n".join(kept)


def strip_worker_boilerplate(body: Optional[str]) -> str:
    """Remove repeated Step-0 / kanban-lifecycle boilerplate from a card body.

    Only the known boilerplate shapes are removed: the exact canonical ``STEP0_BLOCK`` /
    ``KANBAN_GUIDANCE`` text, a Step-0 heading or paragraph followed by lines matching the
    known Step-0 boilerplate vocabulary, and a lifecycle heading followed by known protocol
    lines. Any following task-specific prose — headed or unheaded, including paragraph
    breaks — is preserved.
    """
    if not body:
        return ""
    text = str(body)
    canonical_step0 = STEP0_BLOCK.strip()
    if canonical_step0 and canonical_step0 in text:
        text = text.replace(canonical_step0, "")
    # Embedded canonical protocol block (full KANBAN_GUIDANCE paste) is stripped wholesale.
    try:
        from agent.prompt_builder import KANBAN_GUIDANCE

        if KANBAN_GUIDANCE and KANBAN_GUIDANCE in text:
            text = text.replace(KANBAN_GUIDANCE, "")
    except Exception:  # health: allow BLE001 -- prompt_builder is optional for pure rendering
        pass
    text = _strip_known_blocks(text)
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
