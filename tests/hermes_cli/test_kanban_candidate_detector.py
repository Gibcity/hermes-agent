"""Tests for the deterministic kanban candidate scorer.

Zero LLM calls — pure phrase-based scoring with explicit signals.
"""

from __future__ import annotations

import pytest

from hermes_cli.kanban_candidate_detector import (
    CandidateAction,
    CandidateScore,
    DetectorConfig,
    make_idempotency_key,
    score_message,
)


class TestScoreMessage:
    def test_simple_question_scores_ignore(self):
        """A trivial question should score IGNORE with no signals."""
        result = score_message("what time is it?", DetectorConfig(enabled=True))
        assert result.action == CandidateAction.IGNORE
        assert result.score <= 1
        assert result.signals == []
        assert result.suppressed is False
        assert result.forced is False

    def test_never_phrase_suppresses(self):
        """A never-phrase overrides everything to IGNORE."""
        result = score_message(
            "audit this and break it down, but no kanban / just answer",
            DetectorConfig(enabled=True),
        )
        assert result.action == CandidateAction.IGNORE
        assert result.suppressed is True
        assert "never_phrase" in result.signals
        assert result.forced is False

    def test_force_phrase_creates_suggestion(self):
        """A force-phrase creates SUGGEST even when the raw score is low."""
        result = score_message(
            "make a board for this",
            DetectorConfig(enabled=True, mode="suggest"),
        )
        assert result.action == CandidateAction.SUGGEST
        assert result.forced is True
        assert "force_phrase" in result.signals
        assert result.suppressed is False

    def test_multi_lane_tracer_review_card(self):
        """A multi-lane TRACER request in triage_review mode creates a review card."""
        result = score_message(
            "TRACER: build auth service with frontend specialist, backend specialist, and devops reviewer",
            DetectorConfig(enabled=True, mode="triage_review", min_score=3),
        )
        assert result.action == CandidateAction.CREATE_REVIEW_CARD
        assert result.score >= 4
        assert "multi_specialist" in result.signals
        assert "parallelizable" in result.signals
        assert "review_gate" in result.signals
        assert "risk_human_gate" in result.signals
        assert result.suppressed is False
        assert result.forced is False


class TestMakeIdempotencyKey:
    def test_stable_prefix(self):
        key = make_idempotency_key(
            session_id="s1", turn_index=4, user_message="same request"
        )
        assert key.startswith("kanban-candidate:v1:")

    def test_stable_across_calls(self):
        key1 = make_idempotency_key(
            session_id="s1", turn_index=4, user_message="same request"
        )
        key2 = make_idempotency_key(
            session_id="s1", turn_index=4, user_message="same request"
        )
        assert key1 == key2

    def test_differentiates_inputs(self):
        key1 = make_idempotency_key(
            session_id="s1", turn_index=4, user_message="same request"
        )
        key2 = make_idempotency_key(
            session_id="s1", turn_index=5, user_message="same request"
        )
        assert key1 != key2
