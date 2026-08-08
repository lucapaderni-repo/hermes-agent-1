"""Behavior contracts for the dedicated CLI delegation runtime."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tools.delegate_tool import DELEGATE_TASK_SCHEMA, _build_cli_child, delegate_task
from tools.cli_delegate_child import CLIDelegateChild


def _parent() -> MagicMock:
    parent = MagicMock()
    parent.base_url = "https://example.invalid/v1"
    parent.api_key = "test-key"
    parent.provider = "configured-parent"
    parent.api_mode = "chat_completions"
    parent.model = "configured-parent-model"
    parent.platform = "cli"
    parent._session_db = None
    parent._delegate_depth = 0
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = None
    parent.tool_progress_callback = None
    parent.thinking_callback = None
    parent.session_id = "parent-session"
    return parent


def test_schema_exposes_cli_runtime_and_independent_routing_overrides():
    props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
    task_props = props["tasks"]["items"]["properties"]

    assert props["runtime"]["enum"] == ["native", "cli"]
    assert task_props["runtime"]["enum"] == ["native", "cli"]
    for name in ("provider", "model"):
        assert props[name]["type"] == "string"
        assert task_props[name]["type"] == "string"


def test_model_dispatch_forwards_cli_runtime_and_routing_overrides():
    import run_agent

    captured = {}

    def fake_delegate_task(**kwargs):
        captured.update(kwargs)
        return "{}"

    with patch("tools.delegate_tool.delegate_task", fake_delegate_task):
        run_agent.AIAgent._dispatch_delegate_task(
            _parent(),
            {
                "goal": "review",
                "runtime": "cli",
                "provider": "local-openai",
                "model": "review-model",
            },
        )

    assert captured["runtime"] == "cli"
    assert captured["provider"] == "local-openai"
    assert captured["model"] == "review-model"


def test_cli_runtime_uses_dedicated_process_and_returns_launch_receipt():
    parent = _parent()
    cli_child = MagicMock()
    cli_child.session_id = "child-session"
    cli_child.provider = "local-openai"
    cli_child.model = "review-model"
    cli_child.pid = 4312
    cli_child._delegate_role = "leaf"
    cli_child._delegate_saved_tool_names = []
    cli_child._credential_pool = None
    cli_child.session_prompt_tokens = 10
    cli_child.session_completion_tokens = 4
    cli_child.session_reasoning_tokens = 0
    cli_child.session_estimated_cost_usd = 0.0
    cli_child.run_conversation.return_value = {
        "final_response": "review complete",
        "completed": True,
        "api_calls": 1,
        "messages": [],
        "cli_exit_code": 0,
    }

    with (
        patch("tools.delegate_tool._build_cli_child", return_value=cli_child) as build_cli,
        patch("tools.delegate_tool._build_child_preserving_parent_tools") as build_native,
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="local-openai",
                model="review-model",
                parent_agent=parent,
            )
        )

    build_native.assert_not_called()
    build_cli.assert_called_once()
    build_kwargs = build_cli.call_args.kwargs
    assert build_kwargs["provider"] == "local-openai"
    assert build_kwargs["model"] == "review-model"
    assert build_kwargs["parent_session_id"] == "parent-session"

    entry = result["results"][0]
    assert entry["status"] == "completed"
    assert entry["summary"] == "review complete"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == "child-session"
    assert entry["pid"] == 4312
    assert entry["provider"] == "local-openai"
    assert entry["model"] == "review-model"
    assert entry["cli_exit_code"] == 0


def test_cli_background_dispatches_without_native_credentials_and_keeps_requested_model():
    """Top-level CLI delegation may dispatch async without building a native child."""
    parent = _parent()
    child = MagicMock()
    child.session_id = "cli-background-child"
    child._subagent_id = "sa-0-cli-background"
    child._delegate_role = "leaf"
    child.model = "cli-background-model"
    captured = {}

    def unexpected_native_credentials(*_args, **_kwargs):
        raise AssertionError("CLI-only delegation must not resolve native credentials")

    def dispatch(**kwargs):
        captured.update(kwargs)
        return {"status": "dispatched", "delegation_id": "deleg-cli-background"}

    with (
        patch("tools.delegate_tool._build_cli_child", return_value=child),
        patch(
            "tools.delegate_tool._resolve_delegation_credentials",
            side_effect=unexpected_native_credentials,
        ),
        patch(
            "tools.delegation_live_log.create_live_transcripts",
            return_value=("deleg-cli-background", [], []),
        ),
        patch("gateway.session_context.async_delivery_supported", return_value=True),
        patch("tools.async_delegation.dispatch_async_delegation_batch", side_effect=dispatch),
    ):
        result = json.loads(
            delegate_task(
                goal="run in a dedicated CLI process",
                runtime="cli",
                model="cli-background-model",
                background=True,
                parent_agent=parent,
            )
        )

    assert result["status"] == "dispatched"
    assert captured["model"] == "cli-background-model"


def test_cli_background_progress_treats_a_dedicated_process_as_idle(tmp_path):
    """A subprocess label must not grant CLI work the long-tool stall window."""
    parent = _parent()
    child = _cli_child(tmp_path)
    child._process = MagicMock()
    captured = {}

    def dispatch(**kwargs):
        captured.update(kwargs)
        return {"status": "dispatched", "delegation_id": "deleg-cli-progress"}

    with (
        patch("tools.delegate_tool._build_cli_child", return_value=child),
        patch(
            "tools.delegation_live_log.create_live_transcripts",
            return_value=("deleg-cli-progress", [], []),
        ),
        patch("gateway.session_context.async_delivery_supported", return_value=True),
        patch("tools.async_delegation.dispatch_async_delegation_batch", side_effect=dispatch),
    ):
        result = json.loads(
            delegate_task(
                goal="run in a dedicated CLI process",
                runtime="cli",
                model="cli-background-model",
                background=True,
                parent_agent=parent,
            )
        )

    assert result["status"] == "dispatched"
    token, in_tool = captured["progress_fn"]()
    assert token == ((0, None, child._last_activity_ts),)
    assert in_tool is False


def test_cli_runtime_process_failure_does_not_fall_back_to_native():
    parent = _parent()
    cli_child = MagicMock()
    cli_child.session_id = "failed-child"
    cli_child.provider = "openai-codex"
    cli_child.model = "bad-model"
    cli_child.pid = 9001
    cli_child._delegate_role = "leaf"
    cli_child._delegate_saved_tool_names = []
    cli_child._credential_pool = None
    cli_child.session_prompt_tokens = 0
    cli_child.session_completion_tokens = 0
    cli_child.session_reasoning_tokens = 0
    cli_child.session_estimated_cost_usd = 0.0
    cli_child.run_conversation.return_value = {
        "final_response": "",
        "completed": False,
        "failed": True,
        "error": "CLI subprocess exited with code 7: provider unavailable",
        "api_calls": 0,
        "messages": [],
        "cli_exit_code": 7,
    }

    with (
        patch("tools.delegate_tool._build_cli_child", return_value=cli_child),
        patch("tools.delegate_tool._build_child_preserving_parent_tools") as build_native,
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="openai-codex",
                model="bad-model",
                parent_agent=parent,
            )
        )

    build_native.assert_not_called()
    entry = result["results"][0]
    assert entry["status"] == "failed"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == "failed-child"
    assert entry["pid"] == 9001
    assert "code 7" in entry["error"]
    assert entry["cli_exit_code"] == 7


def test_cli_runtime_worker_exception_keeps_an_auditable_failure_receipt():
    """A failure before the adapter returns still identifies the CLI child."""
    parent = _parent()
    cli_child = MagicMock()
    cli_child.session_id = "exception-child"
    cli_child.provider = "custom:review"
    cli_child.model = "review-model"
    cli_child.pid = 9002
    cli_child._delegate_role = "leaf"
    cli_child._delegate_saved_tool_names = []
    cli_child._credential_pool = None
    cli_child.run_conversation.side_effect = RuntimeError("worker exploded")

    with patch("tools.delegate_tool._build_cli_child", return_value=cli_child):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:review",
                model="review-model",
                parent_agent=parent,
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "error"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == "exception-child"
    assert entry["pid"] == 9002
    assert entry["provider"] == "custom:review"
    assert entry["model"] == "review-model"
    assert entry["cli_exit_code"] is None
    assert "worker exploded" in entry["error"]


def test_cli_runtime_outer_setup_exception_keeps_an_auditable_failure_receipt():
    """A heartbeat-start failure still returns the CLI launch receipt."""
    parent = _parent()
    cli_child = MagicMock()
    cli_child.session_id = "outer-exception-child"
    cli_child.provider = "custom:review"
    cli_child.model = "review-model"
    cli_child.pid = 9004
    cli_child._delegate_role = "leaf"
    cli_child._delegate_saved_tool_names = []
    cli_child._credential_pool = None

    with (
        patch("tools.delegate_tool._build_cli_child", return_value=cli_child),
        patch(
            "tools.delegate_tool.threading.Thread.start",
            side_effect=RuntimeError("heartbeat thread unavailable"),
        ),
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:review",
                model="review-model",
                parent_agent=parent,
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "error"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == "outer-exception-child"
    assert entry["pid"] == 9004
    assert entry["provider"] == "custom:review"
    assert entry["model"] == "review-model"
    assert entry["cli_exit_code"] is None
    assert "heartbeat thread unavailable" in entry["error"]


def test_cli_runtime_timeout_keeps_an_auditable_failure_receipt():
    parent = _parent()
    cli_child = MagicMock()
    cli_child.session_id = "timeout-child"
    cli_child.provider = "custom:review"
    cli_child.model = "review-model"
    cli_child.pid = 9003
    cli_child._delegate_role = "leaf"
    cli_child._delegate_saved_tool_names = []
    cli_child._credential_pool = None
    cli_child.get_activity_summary.return_value = {"api_call_count": 1}
    cli_child.run_conversation.side_effect = TimeoutError("adapter wait expired")

    with patch("tools.delegate_tool._build_cli_child", return_value=cli_child):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:review",
                model="review-model",
                parent_agent=parent,
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "timeout"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == "timeout-child"
    assert entry["pid"] == 9003
    assert entry["provider"] == "custom:review"
    assert entry["model"] == "review-model"
    assert entry["cli_exit_code"] is None
    assert entry["timeout_phase"] == "after_llm_calls"


def test_cli_provider_without_model_fails_before_any_child_is_built():
    with (
        patch("tools.delegate_tool._build_cli_child") as build_cli,
        patch("tools.delegate_tool._build_child_preserving_parent_tools") as build_native,
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="openai-codex",
                parent_agent=_parent(),
            )
        )

    build_cli.assert_not_called()
    build_native.assert_not_called()
    assert "requires" in result["error"].lower()
    assert "model" in result["error"].lower()


def test_cli_child_handoff_preserves_depth_and_current_checkout(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/existing/import/path")
    child = CLIDelegateChild(
        provider="custom:review",
        model="review-model",
        context=None,
        cwd=str(tmp_path),
        parent_session_id="parent-session",
        enabled_toolsets=["terminal"],
        disabled_toolsets=["delegation"],
        system_prompt="delegated prompt",
        role="orchestrator",
        depth=2,
        max_iterations=23,
        auto_approve=False,
        task_index=0,
    )

    env = child._environment("/tmp/prompt", "/tmp/system-prompt")

    checkout = str(Path(__file__).resolve().parents[2])
    assert env["HERMES_DELEGATE_DEPTH"] == "2"
    assert env["HERMES_DELEGATE_MAX_ITERATIONS"] == "23"
    assert env["PYTHONPATH"].split(os.pathsep) == [
        checkout,
        "/existing/import/path",
    ]


def test_cli_child_preserves_an_explicitly_empty_parent_toolset():
    parent = _parent()
    parent.enabled_toolsets = []
    parent.disabled_toolsets = []
    child = MagicMock()
    child.session_id = "child-session"
    child._subagent_id = "sa-0-test"

    with (
        patch("tools.cli_delegate_child.CLIDelegateChild", return_value=child) as cls,
        patch("tools.terminal_tool.get_session_cwd", return_value="/tmp"),
        patch("hermes_cli.lifecycle.invoke_hook"),
    ):
        _build_cli_child(
            task_index=0,
            task_count=1,
            goal="review",
            context=None,
            provider=None,
            model=None,
            role="leaf",
            max_iterations=19,
            parent_agent=parent,
            parent_session_id=parent.session_id,
        )

    assert cls.call_args.kwargs["enabled_toolsets"] == []


def test_cli_child_spawn_callback_failure_unregisters_and_closes_child():
    """A post-registration relay failure cannot strand a CLI child."""
    parent = _parent()
    child = MagicMock()
    child.session_id = "child-session"
    child._subagent_id = "sa-0-test"

    def raise_on_spawn(event, **_kwargs):
        assert event == "subagent.spawn_requested"
        raise RuntimeError("spawn relay exploded")

    with (
        patch("tools.cli_delegate_child.CLIDelegateChild", return_value=child),
        patch("tools.terminal_tool.get_session_cwd", return_value="/tmp"),
        patch(
            "tools.delegate_tool._build_child_progress_callback",
            return_value=raise_on_spawn,
        ),
    ):
        with pytest.raises(RuntimeError, match="spawn relay exploded"):
            _build_cli_child(
                task_index=0,
                task_count=1,
                goal="review",
                context=None,
                provider=None,
                model=None,
                role="leaf",
                max_iterations=19,
                parent_agent=parent,
                parent_session_id=parent.session_id,
            )

    assert parent._active_children == []
    child.close.assert_called_once_with()


def test_malformed_batch_task_returns_tool_error_instead_of_raising():
    result = json.loads(delegate_task(tasks=[None], parent_agent=_parent()))

    assert "Task 0 must be an object" in result["error"]


def _cli_child(tmp_path) -> CLIDelegateChild:
    return CLIDelegateChild(
        provider="custom:test",
        model="test-model",
        context=None,
        cwd=str(tmp_path),
        parent_session_id="parent-session",
        enabled_toolsets=[],
        disabled_toolsets=["delegation"],
        system_prompt="delegated prompt",
        role="leaf",
        depth=1,
        max_iterations=11,
        auto_approve=False,
        task_index=0,
    )


def test_cli_child_spawn_environment_keeps_provider_credentials_and_strips_internal_secrets(
    tmp_path, monkeypatch
):
    from agent.delegation_context import (
        DELEGATED_CHILD_ENV_MARKER,
        delegated_child_context,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "test-provider-key")
    monkeypatch.setenv("GH_TOKEN", "test-github-token")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-bot-token")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "test-modal-token")
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "test-dashboard-token")
    monkeypatch.setenv("AUXILIARY_VISION_API_KEY", "test-auxiliary-key")
    monkeypatch.setenv("GATEWAY_RELAY_SECRET", "test-relay-secret")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "parent-dispatcher-task")
    monkeypatch.setenv("HERMES_YOLO_MODE", "1")
    monkeypatch.setenv("HERMES_ACCEPT_HOOKS", "1")

    child = _cli_child(tmp_path)
    with delegated_child_context(child.session_id):
        env = child._environment("/tmp/prompt", "/tmp/system-prompt")

    assert env["OPENAI_API_KEY"] == "test-provider-key"
    assert env["HERMES_DELEGATE_SESSION_ID"] == child.session_id
    assert env[DELEGATED_CHILD_ENV_MARKER] == "1"
    for key in (
        "GH_TOKEN",
        "TELEGRAM_BOT_TOKEN",
        "MODAL_TOKEN_SECRET",
        "HERMES_DASHBOARD_SESSION_TOKEN",
        "AUXILIARY_VISION_API_KEY",
        "GATEWAY_RELAY_SECRET",
        "HERMES_KANBAN_TASK",
        "HERMES_YOLO_MODE",
        "HERMES_ACCEPT_HOOKS",
    ):
        assert key not in env, f"{key} leaked into CLI delegation subprocess env"


def test_cli_child_launch_oserror_is_fail_closed(tmp_path):
    child = _cli_child(tmp_path)

    with patch("tools.cli_delegate_child.subprocess.Popen", side_effect=OSError("boom")):
        result = child.run_conversation("task")

    assert result["failed"] is True
    assert result["cli_exit_code"] is None
    assert "could not start" in result["error"]


def test_cli_child_nonzero_exit_uses_stderr_as_diagnostic_not_summary(tmp_path):
    child = _cli_child(tmp_path)
    process = MagicMock(pid=444, returncode=7)
    process.communicate.return_value = ("plausible success", "provider unavailable")

    with patch("tools.cli_delegate_child.subprocess.Popen", return_value=process):
        result = child.run_conversation("task")

    assert result["failed"] is True
    assert result["cli_exit_code"] == 7
    assert result["final_response"] == ""
    assert "provider unavailable" in result["error"]
    assert "plausible success" not in result["error"]


def test_cli_child_rejects_mismatched_usage_session_and_preserves_provider_alias(
    tmp_path,
):
    child = _cli_child(tmp_path)

    def fake_popen(command, **kwargs):
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": "different-child",
                    "provider": "canonical-runtime-provider",
                    "model": "test-model",
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=445, returncode=0)
        process.communicate.return_value = ("plausible success", "")
        return process

    with patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen):
        result = child.run_conversation("task")

    assert result["failed"] is True
    assert "expected durable child session" in result["error"]
    assert child.provider == "custom:test"
    assert child.runtime_provider == "canonical-runtime-provider"


def test_cli_child_moves_large_prompt_off_argv_and_accepts_exact_usage_identity(
    tmp_path,
):
    child = _cli_child(tmp_path)
    large_goal = "goal-" + ("x" * 100_000)
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["stdin"] = kwargs["stdin"]
        captured["prompt"] = Path(kwargs["env"]["HERMES_DELEGATE_PROMPT_FILE"]).read_text(
            encoding="utf-8"
        )
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": child.session_id,
                    "provider": "canonical-runtime-provider",
                    "model": "test-model",
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=446, returncode=0)
        process.communicate.return_value = ("done", "")
        return process

    with patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen):
        result = child.run_conversation(large_goal)

    assert result["completed"] is True
    assert captured["prompt"] == large_goal
    assert large_goal not in captured["command"]
    assert captured["stdin"] is subprocess.DEVNULL
    assert child.provider == "custom:test"


def test_cli_runtime_receipt_keeps_requested_model_when_child_reports_canonical_model(
    tmp_path,
):
    child = _cli_child(tmp_path)
    child.model = "requested-alias"

    def fake_popen(command, **_kwargs):
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": child.session_id,
                    "provider": "canonical-runtime-provider",
                    "model": "canonical-runtime-model",
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=447, returncode=0)
        process.communicate.return_value = ("done", "")
        return process

    with (
        patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen),
        patch("tools.delegate_tool._build_cli_child", return_value=child),
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:test",
                model="requested-alias",
                parent_agent=_parent(),
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "completed"
    assert entry["provider"] == "custom:test"
    assert entry["model"] == "requested-alias"
    assert child.runtime_provider == "canonical-runtime-provider"
    assert child.runtime_model == "canonical-runtime-model"


@pytest.mark.parametrize(
    ("usage_status", "expected_status"),
    [
        ({"failed": True, "completed": False, "failure": "provider rejected run"}, "failed"),
        ({"partial": True, "completed": False}, "partial"),
    ],
)
def test_cli_child_rejects_failed_or_partial_usage_despite_nonempty_stdout(
    tmp_path, usage_status, expected_status
):
    child = _cli_child(tmp_path)

    def fake_popen(command, **_kwargs):
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": child.session_id,
                    "provider": "canonical-runtime-provider",
                    "model": "test-model",
                    **usage_status,
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=448, returncode=0)
        process.communicate.return_value = ("plausible but incomplete output", "")
        return process

    with patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen):
        result = child.run_conversation("task")

    assert result["failed"] is True
    assert result["completed"] is False
    assert result["final_response"] == ""
    assert result["cli_exit_code"] == 0
    assert expected_status in result["error"].lower()


def test_cli_runtime_malformed_usage_receipt_keeps_zero_exit_audit_receipt(tmp_path):
    """A malformed zero-exit receipt is structured and remains auditable."""
    child = _cli_child(tmp_path)

    def fake_popen(command, **_kwargs):
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": child.session_id,
                    "provider": "canonical-runtime-provider",
                    "model": "canonical-runtime-model",
                    "input_tokens": "not-an-integer",
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=449, returncode=0)
        process.communicate.return_value = ("plausible success", "")
        return process

    with (
        patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen),
        patch("tools.delegate_tool._build_cli_child", return_value=child),
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:test",
                model="test-model",
                parent_agent=_parent(),
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "failed"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == child.session_id
    assert entry["pid"] == 449
    assert entry["provider"] == "custom:test"
    assert entry["model"] == "test-model"
    assert entry["cli_exit_code"] == 0
    assert "invalid usage receipt" in entry["error"].lower()


def test_cli_runtime_malformed_api_calls_keeps_zero_exit_audit_receipt(tmp_path):
    child = _cli_child(tmp_path)

    def fake_popen(command, **_kwargs):
        usage_path = Path(command[command.index("--usage-file") + 1])
        usage_path.write_text(
            json.dumps(
                {
                    "session_id": child.session_id,
                    "provider": "canonical-runtime-provider",
                    "model": "canonical-runtime-model",
                    "api_calls": "not-an-integer",
                }
            ),
            encoding="utf-8",
        )
        process = MagicMock(pid=450, returncode=0)
        process.communicate.return_value = ("plausible success", "")
        return process

    with (
        patch("tools.cli_delegate_child.subprocess.Popen", side_effect=fake_popen),
        patch("tools.delegate_tool._build_cli_child", return_value=child),
    ):
        result = json.loads(
            delegate_task(
                goal="review",
                runtime="cli",
                provider="custom:test",
                model="test-model",
                parent_agent=_parent(),
            )
        )

    entry = result["results"][0]
    assert entry["status"] == "failed"
    assert entry["runtime"] == "cli"
    assert entry["session_id"] == child.session_id
    assert entry["pid"] == 450
    assert entry["provider"] == "custom:test"
    assert entry["model"] == "test-model"
    assert entry["cli_exit_code"] == 0
    assert "invalid usage receipt" in entry["error"].lower()


def test_cli_batch_setup_failure_closes_built_child_and_returns_audit_receipt():
    built = MagicMock()
    built.session_id = "built-child"
    built._subagent_id = "sa-built"
    built._delegate_role = "leaf"
    built._delegate_saved_tool_names = []
    built._credential_pool = None
    built.provider = "first-provider"
    built.model = "m1"
    built.pid = 4241

    with patch(
        "tools.delegate_tool._build_cli_child",
        side_effect=[built, RuntimeError("setup exploded")],
    ):
        result = json.loads(
            delegate_task(
                tasks=[
                    {"goal": "first", "runtime": "cli", "model": "m1"},
                    {
                        "goal": "second",
                        "runtime": "cli",
                        "provider": "custom:review",
                        "model": "m2",
                    },
                ],
                parent_agent=_parent(),
            )
        )

    built.close.assert_called_once()
    cancelled_entry, failed_entry = result["results"]
    assert cancelled_entry == {
        "task_index": 0,
        "status": "cancelled",
        "summary": None,
        "error": "Delegation batch setup failed before this child started.",
        "api_calls": 0,
        "duration_seconds": 0,
        "exit_reason": "setup_failed",
        "runtime": "cli",
        "session_id": "built-child",
        "pid": 4241,
        "provider": "first-provider",
        "model": "m1",
        "cli_exit_code": None,
    }
    assert failed_entry == {
        "task_index": 1,
        "status": "failed",
        "summary": None,
        "error": "CLI child setup failed: setup exploded",
        "api_calls": 0,
        "duration_seconds": 0,
        "runtime": "cli",
        "session_id": None,
        "pid": None,
        "provider": "custom:review",
        "model": "m2",
        "cli_exit_code": None,
    }


def test_native_setup_failure_unwinds_built_cli_child_and_live_state():
    """A later native setup error must close every already-announced child."""
    parent = _parent()
    built = MagicMock()
    built.session_id = "built-cli-child"
    built._subagent_id = "sa-built-cli"
    built._delegate_role = "leaf"
    built._delegate_saved_tool_names = []
    built._credential_pool = None
    built.provider = "cli-provider"
    built.model = "cli-model"
    built.pid = 4242
    writers = [MagicMock(), MagicMock()]

    def build_cli(**_kwargs):
        parent._active_children.append(built)
        return built

    credentials = {
        "model": "native-model",
        "provider": "configured-parent",
        "base_url": None,
        "api_key": None,
        "api_mode": "chat_completions",
        "request_overrides": {},
        "max_output_tokens": None,
        "command": None,
        "args": None,
    }
    with (
        patch("tools.delegate_tool._build_cli_child", side_effect=build_cli),
        patch(
            "tools.delegate_tool._build_child_preserving_parent_tools",
            side_effect=RuntimeError("native setup exploded"),
        ),
        patch("tools.delegate_tool._resolve_delegation_credentials", return_value=credentials),
        patch(
            "tools.delegation_live_log.create_live_transcripts",
            return_value=("deleg-test", writers, ["live-0", "live-1"]),
        ),
        patch("tools.delegation_live_log.update_manifest_statuses") as update_manifest,
        patch("hermes_cli.plugins.invoke_hook") as invoke_hook,
    ):
        result = json.loads(
            delegate_task(
                tasks=[
                    {"goal": "CLI task", "runtime": "cli", "model": "cli-model"},
                    {"goal": "native task", "runtime": "native"},
                ],
                parent_agent=parent,
            )
        )

    assert "native child setup failed" in result["error"].lower()
    visible_entries = result["results"]
    assert visible_entries == [
        {
            "task_index": 0,
            "status": "cancelled",
            "summary": None,
            "error": "Delegation batch setup failed before this child started.",
            "api_calls": 0,
            "duration_seconds": 0,
            "exit_reason": "setup_failed",
            "runtime": "cli",
            "session_id": "built-cli-child",
            "pid": 4242,
            "provider": "cli-provider",
            "model": "cli-model",
            "cli_exit_code": None,
        },
        {
            "task_index": 1,
            "status": "failed",
            "summary": None,
            "error": "Native child setup failed: native setup exploded",
            "api_calls": 0,
            "duration_seconds": 0,
            "runtime": "native",
        },
    ]
    assert parent._active_children == []
    built.close.assert_called_once()

    stop_calls = [
        call for call in invoke_hook.call_args_list if call.args[0] == "subagent_stop"
    ]
    assert len(stop_calls) == 1
    assert stop_calls[0].kwargs["child_session_id"] == "built-cli-child"
    assert stop_calls[0].kwargs["child_status"] == "cancelled"

    assert [writer.finalize.call_count for writer in writers] == [1, 1]
    manifest_entries = update_manifest.call_args.args[1]
    assert [(entry["task_index"], entry["status"]) for entry in manifest_entries] == [
        (0, "cancelled"),
        (1, "failed"),
    ]


@pytest.mark.live_system_guard_bypass
def test_cli_child_cancellation_terminates_the_real_process(tmp_path, monkeypatch):
    child = _cli_child(tmp_path)
    monkeypatch.setattr(
        child,
        "_command",
        lambda _usage: [
            os.sys.executable,
            "-c",
            "import time; time.sleep(30)",
        ],
    )
    holder = {}
    worker = threading.Thread(
        target=lambda: holder.setdefault("result", child.run_conversation("task"))
    )
    worker.start()
    deadline = time.monotonic() + 5
    while child.pid is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert child.pid is not None

    child.hard_interrupt("cancel test")
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert holder["result"]["failed"] is True
    assert holder["result"]["interrupted"] is True


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.live_system_guard_bypass
def test_cli_child_cancellation_reaps_descendant_created_during_termination(
    tmp_path, monkeypatch
):
    """A SIGTERM handler cannot create a descendant that escapes cleanup."""
    child = _cli_child(tmp_path)
    descendant_path = tmp_path / "descendant.pid"
    ready_path = tmp_path / "ready"
    program = (
        "import pathlib, signal, subprocess, sys, time\n"
        f"pid_path = pathlib.Path({str(descendant_path)!r})\n"
        f"ready_path = pathlib.Path({str(ready_path)!r})\n"
        "def on_term(_signum, _frame):\n"
        '    descendant = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
        "    pid_path.write_text(str(descendant.pid), encoding='utf-8')\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "ready_path.write_text('ready', encoding='utf-8')\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    monkeypatch.setattr(
        child,
        "_command",
        lambda _usage: [os.sys.executable, "-c", program],
    )
    holder = {}
    worker = threading.Thread(
        target=lambda: holder.setdefault("result", child.run_conversation("task"))
    )
    worker.start()
    deadline = time.monotonic() + 5
    while child.pid is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert child.pid is not None
    while not ready_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ready_path.exists()

    descendant_pid = None
    try:
        child.hard_interrupt("cancel descendant race")
        while not descendant_path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert descendant_path.exists()
        descendant_pid = int(descendant_path.read_text(encoding="utf-8"))

        worker.join(timeout=5)
        assert not worker.is_alive()
        assert holder["result"]["failed"] is True
        assert holder["result"]["interrupted"] is True

        def descendant_is_alive() -> bool:
            try:
                os.kill(descendant_pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            return True

        deadline = time.monotonic() + 2
        while descendant_is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not descendant_is_alive()
    finally:
        if descendant_pid is not None:
            try:
                os.kill(descendant_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        worker.join(timeout=5)
