"""Tests for the deterministic kanban candidate scorer.

Zero LLM calls — pure phrase-based scoring with explicit signals.
"""

from __future__ import annotations

import hashlib

import pytest

from hermes_cli.kanban_candidate_detector import (
    CandidateAction,
    CandidateDecision,
    CandidateScore,
    DEFAULT_FORCE_PHRASES,
    DEFAULT_NEVER_PHRASES,
    DetectorConfig,
    config_from_mapping,
    make_idempotency_key,
    score_message,
)


class TestCandidateDecision:
    def test_class_name_is_candidate_decision(self):
        """The result dataclass must be named CandidateDecision."""
        result = CandidateDecision(action=CandidateAction.IGNORE, score=0)
        assert result.action == CandidateAction.IGNORE
        assert result.score == 0

    def test_backwards_alias_candidate_score(self):
        """CandidateScore must remain available as a backwards alias."""
        result = CandidateScore(action=CandidateAction.IGNORE, score=0)
        assert isinstance(result, CandidateDecision)


class TestConfigDefaults:
    def test_enabled_defaults_to_false(self):
        """DetectorConfig must default to enabled=False for later config tests."""
        cfg = DetectorConfig()
        assert cfg.enabled is False

    def test_mode_defaults_to_suggest(self):
        cfg = DetectorConfig()
        assert cfg.mode == "suggest"

    def test_min_score_defaults_to_three(self):
        cfg = DetectorConfig()
        assert cfg.min_score == 3

    def test_auto_create_min_score_defaults_to_four(self):
        cfg = DetectorConfig()
        assert cfg.auto_create_min_score == 4

    def test_force_phrases_defaults_to_default_force_phrases(self):
        cfg = DetectorConfig()
        assert cfg.force_phrases == DEFAULT_FORCE_PHRASES

    def test_never_phrases_defaults_to_default_never_phrases(self):
        cfg = DetectorConfig()
        assert cfg.never_phrases == DEFAULT_NEVER_PHRASES


class TestDefaultPhraseLists:
    def test_default_force_phrases_contents(self):
        expected = (
            "make a board",
            "kanban this",
            "dispatch",
            "parallel",
            "workers",
            "night shift",
            "keep track of this",
            "break this into tasks",
        )
        assert DEFAULT_FORCE_PHRASES == expected

    def test_default_never_phrases_contents(self):
        expected = (
            "don't create tasks",
            "do not create tasks",
            "no kanban",
            "just answer",
            "answer only",
        )
        assert DEFAULT_NEVER_PHRASES == expected


class TestScoreMessage:
    def test_simple_question_scores_ignore(self):
        """A trivial question should score IGNORE with no signals."""
        result = score_message("what time is it?", DetectorConfig(enabled=True))
        assert result.action == CandidateAction.IGNORE
        assert result.score == 0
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

    def test_force_phrase_in_triage_review_with_low_score_suggests(self):
        """Forced low-score message in triage_review mode still suggests."""
        result = score_message(
            "break this into tasks",
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.SUGGEST
        assert result.forced is True

    def test_exact_multi_lane_message_creates_review_card(self):
        """The exact plan multi-lane message must score CREATE_REVIEW_CARD."""
        msg = (
            "Audit the TRACER backend and frontend, compare both approaches, "
            "fix what is safe, then review with browser QA before dispatching workers."
        )
        result = score_message(
            msg,
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.CREATE_REVIEW_CARD
        assert result.score >= 4
        assert "multi_specialist" in result.signals
        assert "parallelizable" in result.signals
        assert "review_gate" in result.signals
        assert "risk_human_gate" in result.signals
        assert result.suppressed is False

    def test_score_below_min_score_ignores(self):
        """Non-forced score below min_score must result in IGNORE."""
        result = score_message(
            "what time is it?",
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.IGNORE
        assert result.forced is False

    def test_mode_suggest_always_suggests_when_above_min_score(self):
        """mode='suggest' with score >= min_score returns SUGGEST."""
        result = score_message(
            "build auth service with frontend specialist and backend specialist",
            DetectorConfig(enabled=True, mode="suggest", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.SUGGEST

    def test_score_below_auto_create_min_score_suggests_in_triage_review(self):
        """In triage_review, score >= min_score but < auto_create_min_score -> SUGGEST."""
        # "review" alone gives score=1 (review_gate) which is < min_score=3 -> IGNORE
        # We need a message that scores 3 (>= min_score) but < 4 (auto_create_min_score)
        # 3 signals: parallelizable + review_gate + risk_human_gate (needs multi_specialist too)
        # Let's craft a message with frontend+backend+review but no specialist/domain count >=2
        # Actually frontend+backend gives parallelizable, and we need multi_specialist too
        # multi_specialist needs >=2 domains OR >=2 "specialist"
        # So "frontend and backend review" gives parallelizable + review_gate + multi_specialist + risk_human_gate = 4
        # Hmm that's 4. We need exactly 3.
        # Let's use "frontend and backend" -> parallelizable + multi_specialist = 2
        # Not enough for min_score=3.
        # We need something with score=3.
        # How about: "implement frontend and backend" -> complexity + parallelizable + multi_specialist = 3
        result = score_message(
            "implement frontend and backend",
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.SUGGEST
        assert result.score == 3

    def test_auto_decompose_mode_returns_auto_decompose(self):
        """mode='auto_decompose' with sufficient score returns AUTO_DECOMPOSE."""
        result = score_message(
            (
                "Audit the TRACER backend and frontend, compare both approaches, "
                "fix what is safe, then review with browser QA before dispatching workers."
            ),
            DetectorConfig(enabled=True, mode="auto_decompose", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.AUTO_DECOMPOSE

    def test_triage_review_sufficient_score_creates_review_card(self):
        """mode='triage_review' with score >= auto_create_min_score returns CREATE_REVIEW_CARD."""
        result = score_message(
            (
                "Audit the TRACER backend and frontend, compare both approaches, "
                "fix what is safe, then review with browser QA before dispatching workers."
            ),
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action == CandidateAction.CREATE_REVIEW_CARD

    def test_signals_match_plan_names_no_extra_tracer_signal(self):
        """Only plan-named signals should be emitted; no 'tracer' signal."""
        msg = (
            "Audit the TRACER backend and frontend, compare both approaches, "
            "fix what is safe, then review with browser QA before dispatching workers."
        )
        result = score_message(
            msg,
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        allowed = {
            "durable_background",
            "multi_specialist",
            "parallelizable",
            "review_gate",
            "risk_human_gate",
            "complexity",
            "force_phrase",
            "never_phrase",
        }
        for sig in result.signals:
            assert sig in allowed, f"Unexpected signal: {sig}"


class TestMakeIdempotencyKey:
    def test_exact_key_shape(self):
        """Key must include visible parts: prefix, session, turn_index, digest."""
        key = make_idempotency_key(
            session_id="s1", turn_index=4, user_message="same request"
        )
        expected_digest = hashlib.sha256("same request".encode("utf-8")).hexdigest()
        assert key == f"kanban-candidate:v1:s1:4:{expected_digest}"

    def test_uses_no_session_for_empty_session_id(self):
        key = make_idempotency_key(
            session_id="", turn_index=2, user_message="msg"
        )
        expected_digest = hashlib.sha256("msg".encode("utf-8")).hexdigest()
        assert key == f"kanban-candidate:v1:no-session:2:{expected_digest}"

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


class TestConfigFromMapping:
    def test_config_from_mapping_reads_nested_candidate_detector(self):
        cfg = config_from_mapping(
            {
                "kanban": {
                    "candidate_detector": {
                        "enabled": True,
                        "mode": "triage_review",
                        "min_score": 2,
                        "auto_create_min_score": 5,
                    }
                }
            }
        )
        assert cfg.enabled is True
        assert cfg.mode == "triage_review"
        assert cfg.min_score == 2
        assert cfg.auto_create_min_score == 5

    def test_config_from_mapping_defaults_disabled(self):
        cfg = config_from_mapping({})
        assert cfg.enabled is False
        assert cfg.mode == "suggest"

    def test_config_from_mapping_coerces_malformed_min_score(self):
        """Malformed min_score/auto_create_min_score should not raise; fall back to defaults."""
        cfg = config_from_mapping(
            {
                "kanban": {
                    "candidate_detector": {
                        "enabled": True,
                        "min_score": "not_a_number",
                        "auto_create_min_score": None,
                    }
                }
            }
        )
        assert cfg.enabled is True
        assert cfg.min_score == 3  # default
        assert cfg.auto_create_min_score == 4  # default

    def test_config_from_mapping_coerces_float_min_score(self):
        """Float-like values should coerce safely to int."""
        cfg = config_from_mapping(
            {
                "kanban": {
                    "candidate_detector": {
                        "enabled": True,
                        "min_score": 2.7,
                        "auto_create_min_score": "5",
                    }
                }
            }
        )
        assert cfg.min_score == 2
        assert cfg.auto_create_min_score == 5


class TestModeOff:
    def test_mode_off_ignores_even_with_force_phrase(self):
        """mode='off' must return IGNORE even if enabled and force phrase is present."""
        result = score_message(
            "make a board for this",
            DetectorConfig(enabled=True, mode="off"),
        )
        assert result.action == CandidateAction.IGNORE
        assert result.forced is False


class TestRiskyTracerCodeSafety:
    def test_triage_review_risky_tracer_does_not_auto_decompose(self):
        """Risky TRACER code/review request in triage_review must never return AUTO_DECOMPOSE."""
        msg = (
            "Audit the TRACER backend and frontend, compare both approaches, "
            "fix what is safe, then review with browser QA before dispatching workers."
        )
        result = score_message(
            msg,
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action != CandidateAction.AUTO_DECOMPOSE
        assert result.action in (CandidateAction.CREATE_REVIEW_CARD, CandidateAction.SUGGEST)

    def test_triage_review_code_request_does_not_auto_decompose(self):
        """A code-heavy request in triage_review mode must not return AUTO_DECOMPOSE."""
        result = score_message(
            "build auth service with frontend specialist and backend specialist",
            DetectorConfig(enabled=True, mode="triage_review", min_score=3, auto_create_min_score=4),
        )
        assert result.action != CandidateAction.AUTO_DECOMPOSE
        assert result.action in (CandidateAction.CREATE_REVIEW_CARD, CandidateAction.SUGGEST)


class TestCandidateCardCreation:
    """Tests for create_candidate_card and helpers — requires kanban_db."""

    @pytest.fixture
    def kanban_home(self, tmp_path, monkeypatch):
        """Create a temporary Hermes home, init kanban DB, and return the path."""
        from pathlib import Path
        import hermes_cli.kanban_db as kb

        home = tmp_path / ".hermes"
        home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        kb.init_db()
        return home

    def test_create_candidate_card_is_idempotent(self, kanban_home):
        from hermes_cli.kanban_candidate_detector import (
            CandidateCardResult,
            CandidateDecision,
            CandidateAction,
            create_candidate_card,
            score_message,
            DetectorConfig,
        )
        import hermes_cli.kanban_db as kb

        msg = "Audit TRACER backend and frontend, then review with browser QA."
        cfg = DetectorConfig(enabled=True, mode="triage_review", min_score=3)
        decision = score_message(msg, cfg)
        assert decision.action == CandidateAction.CREATE_REVIEW_CARD

        first = create_candidate_card(
            decision=decision,
            user_message=msg,
            session_id="s1",
            turn_index=2,
            assignee="tracer-agent-studio-dev",
            create_status="blocked",
        )
        second = create_candidate_card(
            decision=decision,
            user_message=msg,
            session_id="s1",
            turn_index=2,
            assignee="tracer-agent-studio-dev",
            create_status="blocked",
        )

        assert isinstance(first, CandidateCardResult)
        assert first.task_id == second.task_id
        assert first.created_status == "blocked"

        with kb.connect() as conn:
            tasks = kb.list_tasks(conn)
            task = kb.get_task(conn, first.task_id)

        assert len(tasks) == 1
        assert task.status == "blocked"
        assert task.assignee == "tracer-agent-studio-dev"
        assert "Detector evidence" in task.body
        assert "risk_human_gate" in task.body

    def test_create_candidate_card_triage_status(self, kanban_home):
        from hermes_cli.kanban_candidate_detector import (
            CandidateCardResult,
            CandidateAction,
            create_candidate_card,
            score_message,
            DetectorConfig,
        )
        import hermes_cli.kanban_db as kb

        msg = "Audit TRACER backend and frontend, then review with browser QA."
        cfg = DetectorConfig(enabled=True, mode="triage_review", min_score=3)
        decision = score_message(msg, cfg)
        assert decision.action == CandidateAction.CREATE_REVIEW_CARD

        result = create_candidate_card(
            decision=decision,
            user_message=msg,
            session_id="s1",
            turn_index=3,
            assignee="tracer-agent-studio-dev",
            create_status="triage",
        )

        assert isinstance(result, CandidateCardResult)
        assert result.created_status == "triage"

        with kb.connect() as conn:
            task = kb.get_task(conn, result.task_id)

        assert task.status == "triage"

    def test_create_candidate_card_unknown_status_defaults_to_blocked(self, kanban_home):
        """Any create_status other than 'triage' should be treated as blocked."""
        from hermes_cli.kanban_candidate_detector import (
            CandidateCardResult,
            CandidateAction,
            create_candidate_card,
            score_message,
            DetectorConfig,
        )
        import hermes_cli.kanban_db as kb

        msg = "Audit TRACER backend and frontend, then review with browser QA."
        cfg = DetectorConfig(enabled=True, mode="triage_review", min_score=3)
        decision = score_message(msg, cfg)
        assert decision.action == CandidateAction.CREATE_REVIEW_CARD

        result = create_candidate_card(
            decision=decision,
            user_message=msg,
            session_id="s1",
            turn_index=4,
            assignee="tracer-agent-studio-dev",
            create_status="random_status",
        )

        assert isinstance(result, CandidateCardResult)
        assert result.created_status == "blocked"

        with kb.connect() as conn:
            task = kb.get_task(conn, result.task_id)

        assert task.status == "blocked"
