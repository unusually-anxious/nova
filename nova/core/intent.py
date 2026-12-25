"""Explicit execution-intent detection for chat -> goal proposals.

Conservative by design: only a direct instruction to *do* something
("complete these five challenges", "please fix the login bug now",
"build me a script that...") counts. Questions about how/what/why,
hypotheticals, and discussion never create proposals. A detected
intent creates a *proposal* only — approval (step-up) still gates
execution exactly as in the Goals flow; nothing runs from chat alone.
"""

from __future__ import annotations

import re

_ACTION_VERBS = (
    "complete|finish|do|run|execute|build|create|write|fix|implement|"
    "make|generate|research|investigate|analyze|analyse|review|test|"
    "deploy|install|set up|setup|prepare|draft|send|schedule|book|"
    "find|check|update|refactor|debug|solve|handle|start|begin|"
    "work on|take care of|go through"
)
_INTENT = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+|would you\s+|"
    r"i (?:want|need) you to\s+|go ahead and\s+|just\s+)*"
    rf"(?:{_ACTION_VERBS})\b",
    re.IGNORECASE,
)
# Explicit execution phrasing anywhere in the message.
_EXPLICIT = re.compile(
    r"\b(?:complete|finish|execute|run|do)\s+(?:all\s+|these\s+|those\s+|"
    r"the\s+|my\s+)?(?:\w+\s+){0,3}?(?:challenges?|tasks?|items?|steps?|"
    r"list)\b"
    r"|\bdon'?t ask(?:\s+for)?\s+permission\b"
    r"|\bjust execute\b",
    re.IGNORECASE,
)
_NOT_INTENT = re.compile(
    r"^\s*(?:how|what|why|when|where|who|which|should|would it|"
    r"do you think|can you explain|explain|tell me about|"
    r"what if|imagine|suppose)\b",
    re.IGNORECASE,
)


def detect_execution_intent(text: str) -> dict | None:
    """Return {title, description} for an explicit execution request.

    Returns None for ordinary conversation. Title is the first line,
    trimmed to a goal-sized label; description keeps the full request
    so no specifics are lost between chat and the proposal.
    """
    cleaned = " ".join(str(text).split())
    if len(cleaned) < 8 or _NOT_INTENT.search(cleaned):
        return None
    # Vague-object requests ("fix the thing/it/that") lack the specifics
    # a goal needs; let the model ask what's meant instead of filing a
    # content-free proposal.
    if re.search(rf"^(?:please\s+)?(?:{_ACTION_VERBS})\s+"
                 r"(?:the\s+thing|it|that|this|stuff)\b",
                 cleaned, re.IGNORECASE):
        return None
    if not (_INTENT.search(cleaned) or _EXPLICIT.search(cleaned)):
        return None
    first = cleaned.split(". ")[0].strip()
    title = first[:120].rstrip()
    return {"title": title, "description": cleaned[:5000]}
