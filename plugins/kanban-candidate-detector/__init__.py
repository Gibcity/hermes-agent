"""Kanban candidate detector plugin.

Deterministically detect Kanban-worthy prompts and suggest or create review
cards via the pre_llm_call hook.  Zero LLM or network calls.
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resolve_assignee(config: dict) -> str | None:
    """Return the intended assignee from kanban config, or None."""
    kanban = config.get("kanban") if isinstance(config, dict) else None
    if isinstance(kanban, dict):
        profile = kanban.get("orchestrator_profile")
        if isinstance(profile, str) and profile.strip():
            return profile.strip()
        default = kanban.get("default_assignee")
        if isinstance(default, str) and default.strip():
            return default.strip()
    return None


def _create_status(config: dict) -> str:
    """Determine the card creation status, downgrading triage when auto_decompose is on."""
    kanban = config.get("kanban") if isinstance(config, dict) else None
    cd = kanban.get("candidate_detector") if isinstance(kanban, dict) else None
    requested = str(cd.get("create_status", "blocked")) if isinstance(cd, dict) else "blocked"
    auto_decompose = bool(kanban.get("auto_decompose")) if isinstance(kanban, dict) else False
    allow_auto = bool(cd.get("allow_auto_decompose_triage")) if isinstance(cd, dict) else False
    if requested == "triage" and auto_decompose and not allow_auto:
        return "blocked"
    if requested == "triage":
        return "triage"
    return "blocked"


def _turn_index(conversation_history: list | None) -> int:
    """Return the turn index from conversation history length."""
    return len(conversation_history) if isinstance(conversation_history, list) else 0


# ---------------------------------------------------------------------------
# Hook handler
# ---------------------------------------------------------------------------
def _on_pre_llm_call(
    session_id: str = "",
    user_message: str = "",
    conversation_history: list | None = None,
    **_kwargs: Any,
) -> dict[str, str] | None:
    """pre_llm_call hook — score message and suggest or create a review card."""
    from hermes_cli.config import load_config
    from hermes_cli.kanban_candidate_detector import (
        CandidateAction,
        config_from_mapping,
        create_candidate_card,
        score_message,
    )

    config = load_config()
    cfg = config_from_mapping(config)

    if not cfg.enabled:
        return None

    decision = score_message(user_message, cfg)

    if decision.action == CandidateAction.IGNORE:
        return None

    if decision.action == CandidateAction.SUGGEST:
        context = (
            "[Kanban candidate detector]\n"
            f"This looks like a Kanban candidate (score={decision.score}, "
            f"signals={', '.join(decision.signals) or '(none)'}).\n"
            "Consider creating a review card to track and decompose this request."
        )
        return {"context": context}

    # CREATE_REVIEW_CARD or AUTO_DECOMPOSE — create the card
    assignee = _resolve_assignee(config)
    status = _create_status(config)
    turn = _turn_index(conversation_history)

    result = create_candidate_card(
        decision=decision,
        user_message=user_message,
        session_id=session_id,
        turn_index=turn,
        assignee=assignee,
        create_status=status,
    )

    context = (
        "[Kanban candidate detector]\n"
        f"Created review card {result.task_id} with status '{result.created_status}'.\n"
        "No worker execution will start until the review gate is cleared."
    )
    return {"context": context}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
def register(ctx) -> None:
    """Register the pre_llm_call hook."""
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
