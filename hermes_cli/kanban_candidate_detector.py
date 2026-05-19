"""Deterministic kanban candidate scorer — zero LLM calls.

Phrase-based scoring with explicit signal emission.  Used to decide whether
a user message should trigger kanban board creation, a suggestion prompt, or
be ignored entirely.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum


class CandidateAction(str, Enum):
    IGNORE = "ignore"
    SUGGEST = "suggest"
    CREATE_REVIEW_CARD = "create_review_card"
    AUTO_DECOMPOSE = "auto_decompose"


@dataclass
class DetectorConfig:
    enabled: bool = True
    mode: str = "suggest"
    min_score: int = 3


@dataclass
class CandidateScore:
    action: CandidateAction
    score: int
    signals: list[str] = field(default_factory=list)
    suppressed: bool = False
    forced: bool = False


# ---------------------------------------------------------------------------
# Phrase lists
# ---------------------------------------------------------------------------
_NEVER_PHRASES = [
    "no kanban",
    "just answer",
    "don't create a board",
    "do not create a board",
    "no board",
    "dont create a board",
]

_FORCE_PHRASES = [
    "make a board",
    "create a kanban",
    "add to board",
    "create a board",
    "kanban for this",
    "board for this",
]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _detect_never_phrase(text: str) -> bool:
    return any(phrase in text for phrase in _NEVER_PHRASES)


def _detect_force_phrase(text: str) -> bool:
    return any(phrase in text for phrase in _FORCE_PHRASES)


def _score_signals(text: str) -> tuple[int, list[str]]:
    score = 0
    signals = []

    if "tracer" in text:
        score += 1
        signals.append("tracer")

    specialist_count = text.count("specialist")
    if specialist_count >= 2:
        score += 1
        signals.append("multi_specialist")

    if "frontend" in text and "backend" in text:
        score += 1
        signals.append("parallelizable")

    if "review" in text:
        score += 1
        signals.append("review_gate")

    if specialist_count >= 2 and "review" in text:
        score += 1
        signals.append("risk_human_gate")
    elif "risk" in text or "human gate" in text:
        score += 1
        signals.append("risk_human_gate")

    if any(w in text for w in ("break down", "decompose", "implement", "build", "architecture")):
        score += 1
        signals.append("complex_task")

    return score, signals


def _resolve_action(mode: str, score: int, min_score: int) -> CandidateAction:
    if mode == "triage_review" and score >= min_score:
        return CandidateAction.CREATE_REVIEW_CARD
    if mode == "suggest" and score >= 2:
        return CandidateAction.SUGGEST
    if score >= 5:
        return CandidateAction.AUTO_DECOMPOSE
    return CandidateAction.IGNORE


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def score_message(message: str, config: DetectorConfig) -> CandidateScore:
    """Score *message* and return a ``CandidateScore``.

    The scorer is entirely deterministic: phrase matching, keyword counting,
    and explicit signal emission.  No network or LLM calls are made.
    """
    if not config.enabled:
        return CandidateScore(
            action=CandidateAction.IGNORE,
            score=0,
            signals=[],
            suppressed=False,
            forced=False,
        )

    text = message.lower()

    if _detect_never_phrase(text):
        return CandidateScore(
            action=CandidateAction.IGNORE,
            score=0,
            signals=["never_phrase"],
            suppressed=True,
            forced=False,
        )

    if _detect_force_phrase(text):
        return CandidateScore(
            action=CandidateAction.SUGGEST,
            score=2,
            signals=["force_phrase"],
            suppressed=False,
            forced=True,
        )

    raw_score, signals = _score_signals(text)
    action = _resolve_action(config.mode, raw_score, config.min_score)

    return CandidateScore(
        action=action,
        score=raw_score,
        signals=signals,
        suppressed=False,
        forced=False,
    )


def make_idempotency_key(session_id: str, turn_index: int, user_message: str) -> str:
    """Return a stable, deterministic idempotency key for a candidate request."""
    payload = f"{session_id}:{turn_index}:{user_message}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"kanban-candidate:v1:{digest}"
