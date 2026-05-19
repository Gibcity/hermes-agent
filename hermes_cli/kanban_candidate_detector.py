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


# ---------------------------------------------------------------------------
# Phrase lists
# ---------------------------------------------------------------------------
DEFAULT_FORCE_PHRASES = (
    "make a board",
    "kanban this",
    "dispatch",
    "parallel",
    "workers",
    "night shift",
    "keep track of this",
    "break this into tasks",
)

DEFAULT_NEVER_PHRASES = (
    "don't create tasks",
    "do not create tasks",
    "no kanban",
    "just answer",
    "answer only",
)


@dataclass
class DetectorConfig:
    enabled: bool = False
    mode: str = "suggest"
    min_score: int = 3
    auto_create_min_score: int = 4
    create_status: str = "blocked"
    force_phrases: tuple[str, ...] = DEFAULT_FORCE_PHRASES
    never_phrases: tuple[str, ...] = DEFAULT_NEVER_PHRASES


@dataclass
class CandidateDecision:
    action: CandidateAction
    score: int
    signals: list[str] = field(default_factory=list)
    suppressed: bool = False
    forced: bool = False


# Backwards alias — harmless for existing consumers.
CandidateScore = CandidateDecision


def _safe_int(val, default: int) -> int:
    """Coerce *val* to int; return *default* on any failure."""
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------
def config_from_mapping(config: dict | None) -> DetectorConfig:
    """Build a ``DetectorConfig`` from a nested config dict.

    Reads ``kanban.candidate_detector`` when present; falls back to
    dataclass defaults for any missing or malformed keys.
    """
    if config is None:
        return DetectorConfig()

    kanban = config.get("kanban") if isinstance(config, dict) else None
    cd = kanban.get("candidate_detector") if isinstance(kanban, dict) else None
    if not isinstance(cd, dict):
        return DetectorConfig()

    def _get(key: str, default):
        val = cd.get(key)
        if val is None:
            return default
        return val

    enabled = bool(_get("enabled", False))
    mode = str(_get("mode", "suggest"))
    min_score = _safe_int(_get("min_score", 3), 3)
    auto_create_min_score = _safe_int(_get("auto_create_min_score", 4), 4)
    create_status = str(_get("create_status", "blocked"))

    force = _get("force_phrases", DEFAULT_FORCE_PHRASES)
    never = _get("never_phrases", DEFAULT_NEVER_PHRASES)
    force_phrases = tuple(force) if isinstance(force, (list, tuple)) else DEFAULT_FORCE_PHRASES
    never_phrases = tuple(never) if isinstance(never, (list, tuple)) else DEFAULT_NEVER_PHRASES

    return DetectorConfig(
        enabled=enabled,
        mode=mode,
        min_score=min_score,
        auto_create_min_score=auto_create_min_score,
        create_status=create_status,
        force_phrases=force_phrases,
        never_phrases=never_phrases,
    )


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def _detect_never_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _detect_force_phrase(text: str, phrases: tuple[str, ...]) -> bool:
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

    if config.mode == "off":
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


# ---------------------------------------------------------------------------
# Card creation helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CandidateCardResult:
    task_id: str
    created_status: str
    idempotency_key: str


def _title_from_message(user_message: str) -> str:
    """Normalize whitespace and build a short review-card title."""
    text = " ".join(user_message.split())
    if not text:
        text = "Review Kanban candidate"
    title = ("Review: " + text)[:80]
    return title


def _card_body(decision: CandidateDecision, user_message: str) -> str:
    """Build a structured body for the candidate review card."""
    lines = []
    lines.append("## Original request")
    lines.append(user_message)
    lines.append("")
    lines.append("## Detector evidence")
    lines.append(f"- score: {decision.score}")
    lines.append(f"- action: {decision.action.value}")
    lines.append(f"- signals: {', '.join(decision.signals) or '(none)'}")
    lines.append(f"- forced: {decision.forced}")
    lines.append("")
    lines.append("## Required first action")
    lines.append(
        "This card must be reviewed by a human before dispatch. "
        "Do not auto-start workers until the review gate is cleared."
    )
    return "\n".join(lines)


def create_candidate_card(
    *,
    decision: CandidateDecision,
    user_message: str,
    session_id: str | None = None,
    turn_index: int = 0,
    assignee: str | None = None,
    create_status: str = "blocked",
    board: str | None = None,
) -> CandidateCardResult:
    """Create a kanban review card for a scored candidate message.

    The creation is idempotent: calling with the same arguments returns the
    existing task instead of creating a duplicate.
    """
    import hermes_cli.kanban_db as kb

    idempotency_key = make_idempotency_key(
        session_id=session_id or "no-session",
        turn_index=turn_index,
        user_message=user_message,
    )
    title = _title_from_message(user_message)
    body = _card_body(decision, user_message)
    triage = create_status == "triage"
    initial_status = "running" if triage else "blocked"

    with kb.connect(board=board) as conn:
        task_id = kb.create_task(
            conn,
            title=title,
            body=body,
            assignee=assignee,
            created_by="kanban-candidate-detector",
            priority=1,
            triage=triage,
            initial_status=initial_status,
            idempotency_key=idempotency_key,
            session_id=session_id,
            board=board,
        )
        task = kb.get_task(conn, task_id)

    if task is None:
        raise RuntimeError(f"Task {task_id} not found immediately after creation")

    return CandidateCardResult(
        task_id=task_id,
        created_status=task.status,
        idempotency_key=idempotency_key,
    )
