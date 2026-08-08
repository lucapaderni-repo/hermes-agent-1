"""Behavior contracts for internal CLI delegation handoff into ``hermes -z``."""

from __future__ import annotations

import json
import sys
import types

import hermes_cli.oneshot as oneshot
import pytest


def _module(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _install_oneshot_dependencies(monkeypatch, captured: dict) -> None:
    class FakeAgent:
        def __init__(self, **kwargs):
            captured["agent_kwargs"] = kwargs
            self.suppress_status_output = False
            self.stream_delta_callback = object()
            self.tool_gen_callback = object()
            self._session_messages = []

        def run_conversation(self, prompt, **_kwargs):
            captured["prompt"] = prompt
            captured["delegate_role"] = getattr(self, "_delegate_role", None)
            captured["delegate_depth"] = getattr(self, "_delegate_depth", None)
            return {
                "final_response": "ok",
                "failed": False,
                "partial": False,
                "session_id": captured["agent_kwargs"].get("session_id"),
            }

        def shutdown_memory_provider(self, *_args):
            return None

        def close(self):
            return None

    class FakeSessionDB:
        def get_session(self, session_id):
            if captured.get("missing_session"):
                return None
            return {"id": session_id}

        def close(self):
            return None

    monkeypatch.setitem(sys.modules, "run_agent", _module("run_agent", AIAgent=FakeAgent))
    monkeypatch.setitem(sys.modules, "hermes_state", _module("hermes_state", SessionDB=FakeSessionDB))
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.config",
        _module("hermes_cli.config", load_config=lambda: {"model": {"default": "m"}}),
    )
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.models",
        _module("hermes_cli.models", detect_provider_for_model=lambda *_args, **_kwargs: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.runtime_provider",
        _module(
            "hermes_cli.runtime_provider",
            resolve_runtime_provider=lambda **_kwargs: {
                "api_key": "k",
                "base_url": "u",
                "provider": "p",
                "requested_provider": "p",
                "api_mode": "chat_completions",
                "credential_pool": None,
            },
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.tools_config",
        _module("hermes_cli.tools_config", _get_platform_tools=lambda *_args, **_kwargs: {"web"}),
    )


def test_delegated_oneshot_uses_exact_child_identity_and_isolation(monkeypatch, tmp_path):
    from hermes_cli.oneshot import _run_agent

    captured = {}
    _install_oneshot_dependencies(monkeypatch, captured)
    prompt_path = tmp_path / "prompt.txt"
    system_prompt_path = tmp_path / "system.txt"
    prompt_path.write_text("perform the delegated task", encoding="utf-8")
    system_prompt_path.write_text("isolated delegated system prompt", encoding="utf-8")
    envelope = {
        "HERMES_DELEGATE_SESSION_ID": "child-session-123",
        "HERMES_DELEGATE_PARENT_SESSION_ID": "parent-session-456",
        "HERMES_DELEGATE_ROLE": "leaf",
        "HERMES_DELEGATE_DEPTH": "2",
        "HERMES_DELEGATE_MAX_ITERATIONS": "17",
        "HERMES_DELEGATE_ENABLED_TOOLSETS": json.dumps(["terminal", "web"]),
        "HERMES_DELEGATE_DISABLED_TOOLSETS": json.dumps(
            ["delegation", "memory", "messaging", "clarify", "cron"]
        ),
        "HERMES_DELEGATE_PROMPT_FILE": str(prompt_path),
        "HERMES_DELEGATE_SYSTEM_PROMPT_FILE": str(system_prompt_path),
        "HERMES_SESSION_SOURCE": "delegate-cli",
    }
    for name, value in envelope.items():
        monkeypatch.setenv(name, value)

    text, result = _run_agent("ignored argv placeholder")

    assert text == "ok"
    assert result["session_id"] == "child-session-123"
    kwargs = captured["agent_kwargs"]
    assert kwargs["session_id"] == "child-session-123"
    assert kwargs["parent_session_id"] == "parent-session-456"
    assert kwargs["platform"] == "delegate-cli"
    assert kwargs["enabled_toolsets"] == ["terminal", "web"]
    assert kwargs["disabled_toolsets"] == [
        "delegation",
        "memory",
        "messaging",
        "clarify",
        "cron",
    ]
    assert kwargs["ephemeral_system_prompt"] == "isolated delegated system prompt"
    assert kwargs["max_iterations"] == 17
    assert kwargs["skip_context_files"] is True
    assert kwargs["skip_memory"] is True
    assert captured["delegate_role"] == "leaf"
    assert captured["delegate_depth"] == 2
    assert captured["prompt"] == "perform the delegated task"


def test_delegated_oneshot_default_clears_ordinary_oneshot_yolo(
    monkeypatch, capsys, tmp_path
):
    prompt_path = tmp_path / "prompt.txt"
    system_prompt_path = tmp_path / "system.txt"
    prompt_path.write_text("task", encoding="utf-8")
    system_prompt_path.write_text("delegated prompt", encoding="utf-8")
    envelope = {
        "HERMES_DELEGATE_SESSION_ID": "child-session-123",
        "HERMES_DELEGATE_PARENT_SESSION_ID": "parent-session-456",
        "HERMES_DELEGATE_ROLE": "leaf",
        "HERMES_DELEGATE_DEPTH": "1",
        "HERMES_DELEGATE_MAX_ITERATIONS": "9",
        "HERMES_DELEGATE_ENABLED_TOOLSETS": json.dumps(["terminal"]),
        "HERMES_DELEGATE_DISABLED_TOOLSETS": json.dumps(["delegation"]),
        "HERMES_DELEGATE_PROMPT_FILE": str(prompt_path),
        "HERMES_DELEGATE_SYSTEM_PROMPT_FILE": str(system_prompt_path),
        "HERMES_DELEGATE_AUTO_APPROVE": "0",
    }
    for name, value in envelope.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    monkeypatch.setenv("HERMES_ACCEPT_HOOKS", "1")

    def fake_run(*_args, **_kwargs):
        assert "HERMES_YOLO_MODE" not in os.environ
        assert "HERMES_ACCEPT_HOOKS" not in os.environ
        return "ok", {"final_response": "ok"}

    import os
    monkeypatch.setattr(oneshot, "_run_agent", fake_run)
    assert oneshot.run_oneshot("task") == 0
    assert capsys.readouterr().out == "ok\n"


def test_delegated_auto_approval_false_overrides_frozen_yolo(monkeypatch):
    import tools.approval as approval

    monkeypatch.setenv("HERMES_DELEGATE_AUTO_APPROVE", "0")
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.delenv("HERMES_CRON_JOB_ID", raising=False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", True)
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_session_approved", {})

    result = approval.check_dangerous_command("rm -rf /tmp/delegated-child", "local")

    assert result["approved"] is False
    assert "delegated cli child" in result["message"].lower()


def test_delegated_oneshot_refuses_success_without_exact_durable_row(
    monkeypatch, tmp_path
):
    captured = {"missing_session": True}
    _install_oneshot_dependencies(monkeypatch, captured)
    prompt_path = tmp_path / "prompt.txt"
    system_prompt_path = tmp_path / "system.txt"
    prompt_path.write_text("task", encoding="utf-8")
    system_prompt_path.write_text("system", encoding="utf-8")
    envelope = {
        "HERMES_DELEGATE_SESSION_ID": "missing-child",
        "HERMES_DELEGATE_PARENT_SESSION_ID": "parent",
        "HERMES_DELEGATE_ROLE": "leaf",
        "HERMES_DELEGATE_DEPTH": "1",
        "HERMES_DELEGATE_MAX_ITERATIONS": "5",
        "HERMES_DELEGATE_ENABLED_TOOLSETS": "[]",
        "HERMES_DELEGATE_DISABLED_TOOLSETS": "[]",
        "HERMES_DELEGATE_PROMPT_FILE": str(prompt_path),
        "HERMES_DELEGATE_SYSTEM_PROMPT_FILE": str(system_prompt_path),
    }
    for name, value in envelope.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError, match="not durably persisted"):
        oneshot._run_agent("ignored")
