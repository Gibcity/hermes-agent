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
    enabled: bool = False
    mode: str = "suggest"
    min_score: int = 3
    auto_create_min_score: int = 4
    force_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_FORCE_PHRASES))
    never_phrases: list[str] = field(default_factory=lambda: list(DEFAULT_NEVER_PHRASES))


@dataclass
class CandidateDecision:
    action: CandidateAction
    score: int
    signals: list[str] = field(default_factory=list)
    suppressed: bool = False
    forced: bool = False


# Backwards alias — harmless for existing consumers.
CandidateScore = CandidateDecision


# ---------------------------------------------------------------------------
# Phrase lists
# ---------------------------------------------------------------------------
DEFAULT_NEVER_PHRASES = [
    "don't create tasks",
    "do not create tasks",
    "no kanban",
    "just answer",
    "answer only",
]

DEFAULT_FORCE_PHRASES = [
    "dispatch",
    "parallel",
    "workers",
    "night shift",
    "keep track of this",
    "break this into tasks",
]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _detect_never_phrase(text: str, phrases: list[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _detect_force_phrase(text: str, phrases: list[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _score_signals(text: str) -> tuple[int, list[str]]:
    score = 0
    signals = []

    specialist_count = text.count("specialist")
    domain_keywords = ["frontend", "backend", "devops", "qa", "design", "mobile", "security"]
    found_domains = [kw for kw in domain_keywords if kw in text]
    has_multi = specialist_count >= 2 or len(found_domains) >= 2
    has_parallel = "frontend" in text and "backend" in text
    has_review = "review" in text
    has_risk = "risk" in text or "human gate" in text
    has_complexity = any(
        w in text
        for w in (
            "break down",
            "decompose",
            "implement",
            "build",
            "architecture",
            "compare",
            "audit",
            "fix what is safe",
        )
    )
    has_durable = any(
        w in text for w in ("workers", "dispatch", "night shift", "keep track of this")
    )

    if has_durable:
        score += 1
        signals.append("durable_background")

    if has_multi:
        score += 1
        signals.append("multi_specialist")

    if has_parallel:
        score += 1
        signals.append("parallelizable")

    if has_review:
        score += 1
        signals.append("review_gate")

    if (has_review and (has_multi or has_parallel)) or has_risk:
        score += 1
        signals.append("risk_human_gate")

    if has_complexity:
        score += 1
        signals.append("complexity")

    return score, signals


def _resolve_action(cfg: DetectorConfig, score: int, forced: bool) -> CandidateAction:
    if not forced and score < cfg.min_score:
        return CandidateAction.IGNORE
    if cfg.mode == "suggest" or score < cfg.auto_create_min_score:
        return CandidateAction.SUGGEST
    if cfg.mode == "auto_decompose":
        return CandidateAction.AUTO_DECOMPOSE
    return CandidateAction.CREATE_REVIEW_CARD


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def score_message(message: str, config: DetectorConfig) -> CandidateDecision:
    """Score *message* and return a ``CandidateDecision``.

    The scorer is entirely deterministic: phrase matching, keyword counting,
    and explicit signal emission.  No network or LLM calls are made.
    """
    if not config.enabled:
        return CandidateDecision(
            action=CandidateAction.IGNORE,
            score=0,
            signals=[],
            suppressed=False,
            forced=False,
        )

    text = message.lower()

    if _detect_never_phrase(text, config.never_phrases):
        return CandidateDecision(
            action=CandidateAction.IGNORE,
            score=0,
            signals=["never_phrase"],
            suppressed=True,
            forced=False,
        )

    forced = _detect_force_phrase(text, config.force_phrases)
    raw_score, signals = _score_signals(text)

    if forced:
        signals.append("force_phrase")

    action = _resolve_action(config, raw_score, forced)

    return CandidateDecision(
        action=action,
        score=raw_score,
        signals=signals,
        suppressed=False,
        forced=forced,
    )


def make_idempotency_key(session_id: str, turn_index: int, user_message: str) -> str:
    """Return a stable, deterministic idempotency key for a candidate request."""
    safe_session = session_id or "no-session"
    digest = hashlib.sha256(user_message.encode("utf-8")).hexdigest()
    return f"kanban-candidate:v1:{safe_session}:{turn_index}:{digest}"
