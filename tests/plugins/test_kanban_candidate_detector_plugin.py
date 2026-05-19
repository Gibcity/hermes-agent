from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _load_plugin():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_dir = repo_root / "plugins" / "kanban-candidate-detector"
    spec = importlib.util.spec_from_file_location(
        "hermes_plugins.kanban_candidate_detector",
        plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plugin from {plugin_dir}")
    if "hermes_plugins" not in sys.modules:
        ns = types.ModuleType("hermes_plugins")
        ns.__path__ = []
        sys.modules["hermes_plugins"] = ns
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "hermes_plugins.kanban_candidate_detector"
    mod.__path__ = [str(plugin_dir)]
    sys.modules["hermes_plugins.kanban_candidate_detector"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pre_llm_call_suggests_without_card(kanban_home):
    plugin = _load_plugin()
    cfg = {"kanban": {"candidate_detector": {"enabled": True, "mode": "suggest"}}}

    with patch("hermes_cli.config.load_config", return_value=cfg):
        result = plugin._on_pre_llm_call(
            session_id="s1",
            user_message="make a board for this",
            conversation_history=[{"role": "user", "content": "make a board for this"}],
        )

    assert result is not None
    assert "Kanban candidate" in result["context"]
    with kb.connect() as conn:
        assert kb.list_tasks(conn) == []


def test_pre_llm_call_creates_blocked_review_card(kanban_home):
    plugin = _load_plugin()
    cfg = {
        "kanban": {
            "auto_decompose": True,
            "orchestrator_profile": "tracer-agent-studio-dev",
            "candidate_detector": {
                "enabled": True,
                "mode": "triage_review",
                "min_score": 3,
                "auto_create_min_score": 4,
                "create_status": "triage",
            },
        }
    }

    with patch("hermes_cli.config.load_config", return_value=cfg):
        result = plugin._on_pre_llm_call(
            session_id="s1",
            user_message="Audit TRACER frontend and backend, compare both, then review with browser QA.",
            conversation_history=[{"role": "user", "content": "x"}],
        )

    assert result is not None
    assert "created review card" in result["context"].lower()
    with kb.connect() as conn:
        tasks = kb.list_tasks(conn)
    assert len(tasks) == 1
    assert tasks[0].status == "blocked"


def test_pre_llm_call_idempotent_double_call_one_task(kanban_home):
    """Calling _on_pre_llm_call twice with identical args must create exactly one task."""
    plugin = _load_plugin()
    cfg = {
        "kanban": {
            "auto_decompose": True,
            "orchestrator_profile": "tracer-agent-studio-dev",
            "candidate_detector": {
                "enabled": True,
                "mode": "triage_review",
                "min_score": 3,
                "auto_create_min_score": 4,
                "create_status": "triage",
            },
        }
    }

    msg = "Audit TRACER frontend and backend, compare both, then review with browser QA."
    history = [{"role": "user", "content": "x"}]

    with patch("hermes_cli.config.load_config", return_value=cfg):
        result1 = plugin._on_pre_llm_call(
            session_id="s1",
            user_message=msg,
            conversation_history=history,
        )
        result2 = plugin._on_pre_llm_call(
            session_id="s1",
            user_message=msg,
            conversation_history=history,
        )

    assert result1 is not None
    assert result2 is not None
    # Both contexts should reference the same card id
    assert result1["context"] == result2["context"]

    with kb.connect() as conn:
        tasks = kb.list_tasks(conn)
    assert len(tasks) == 1


def test_pre_llm_call_auto_decompose_downgrade_without_override(kanban_home):
    """When auto_decompose is true and create_status is triage, default is blocked."""
    plugin = _load_plugin()
    cfg = {
        "kanban": {
            "auto_decompose": True,
            "orchestrator_profile": "tracer-agent-studio-dev",
            "candidate_detector": {
                "enabled": True,
                "mode": "triage_review",
                "min_score": 3,
                "auto_create_min_score": 4,
                "create_status": "triage",
            },
        }
    }

    with patch("hermes_cli.config.load_config", return_value=cfg):
        result = plugin._on_pre_llm_call(
            session_id="s2",
            user_message="Audit TRACER frontend and backend, compare both, then review with browser QA.",
            conversation_history=[{"role": "user", "content": "x"}],
        )

    assert result is not None
    with kb.connect() as conn:
        tasks = kb.list_tasks(conn)
    assert len(tasks) == 1
    assert tasks[0].status == "blocked"


def test_pre_llm_call_auto_decompose_override_allows_triage(kanban_home):
    """When allow_auto_decompose_triage is true, triage status is allowed even with auto_decompose."""
    plugin = _load_plugin()
    cfg = {
        "kanban": {
            "auto_decompose": True,
            "orchestrator_profile": "tracer-agent-studio-dev",
            "candidate_detector": {
                "enabled": True,
                "mode": "triage_review",
                "min_score": 3,
                "auto_create_min_score": 4,
                "create_status": "triage",
                "allow_auto_decompose_triage": True,
            },
        }
    }

    with patch("hermes_cli.config.load_config", return_value=cfg):
        result = plugin._on_pre_llm_call(
            session_id="s3",
            user_message="Audit TRACER frontend and backend, compare both, then review with browser QA.",
            conversation_history=[{"role": "user", "content": "x"}],
        )

    assert result is not None
    with kb.connect() as conn:
        tasks = kb.list_tasks(conn)
    assert len(tasks) == 1
    assert tasks[0].status == "triage"


def test_register_adds_pre_llm_call_hook():
    plugin = _load_plugin()
    calls = []

    class Ctx:
        def register_hook(self, name, callback):
            calls.append((name, callback.__name__))

    plugin.register(Ctx())

    assert calls == [("pre_llm_call", "_on_pre_llm_call")]
