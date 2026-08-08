"""Dedicated Hermes CLI subprocess adapter for ``delegate_task``.

The adapter intentionally presents the small AIAgent-shaped surface consumed by
``tools.delegate_tool._run_single_child`` while executing the task in a separate
``python -m hermes_cli.main -z`` process.  The process boundary is the feature:
provider/model resolution, session state, and tool execution belong to the
child CLI, not the parent agent object.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from hermes_cli._subprocess_compat import windows_hide_flags
from tools.environments.local import hermes_subprocess_env


class CLIDelegateChild:
    """A minimal child-agent facade backed by a dedicated Hermes CLI process."""

    def __init__(
        self,
        *,
        provider: Optional[str],
        model: Optional[str],
        context: Optional[str],
        cwd: str,
        parent_session_id: Optional[str],
        enabled_toolsets: list[str],
        disabled_toolsets: list[str],
        system_prompt: str,
        role: str,
        depth: int,
        max_iterations: int,
        auto_approve: bool,
        task_index: int,
    ) -> None:
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{now}_{uuid.uuid4().hex[:6]}"
        self.provider = provider or ""
        self.runtime_provider = ""
        self.model = model or ""
        self.runtime_model = ""
        self.context = context or ""
        self.cwd = cwd
        self.parent_session_id = parent_session_id or ""
        self.enabled_toolsets = list(enabled_toolsets)
        self.disabled_toolsets = list(disabled_toolsets)
        self.system_prompt = system_prompt
        self._delegate_role = role
        self._delegate_depth = depth
        self._delegate_auto_approve = bool(auto_approve)
        self._subagent_id = f"sa-{task_index}-{uuid.uuid4().hex[:8]}"
        self._parent_subagent_id = None
        self._delegate_saved_tool_names: list[str] = []
        self._credential_pool = None
        self._process: subprocess.Popen[str] | None = None
        self._process_lock = threading.Lock()
        self._interrupt_requested = False
        self._last_activity_ts = time.time()
        self.pid: int | None = None
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_estimated_cost_usd = 0.0
        self.session_cost_status = "unknown"
        self.session_cost_source = "none"
        self.max_iterations = int(max_iterations)
        self.tool_progress_callback = None
        self._print_fn = None

    def _command(self, usage_path: str) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "hermes_cli.main",
            "-z",
            "[internal delegated prompt]",
            "--usage-file",
            usage_path,
        ]
        if self.model:
            command.extend(["--model", self.model])
        if self.provider:
            command.extend(["--provider", self.provider])
        return command

    def _environment(self, prompt_path: str, system_prompt_path: str) -> dict[str, str]:
        # This is a model-driving CLI, so it needs inference credentials—but it
        # must not inherit Tier-1 gateway, messaging, GitHub, or infra secrets.
        env = hermes_subprocess_env(inherit_credentials=True)
        env.update(
            {
                "HERMES_DELEGATE_SESSION_ID": self.session_id,
                "HERMES_DELEGATE_PARENT_SESSION_ID": self.parent_session_id,
                "HERMES_DELEGATE_ROLE": self._delegate_role,
                "HERMES_DELEGATE_DEPTH": str(self._delegate_depth),
                "HERMES_DELEGATE_MAX_ITERATIONS": str(self.max_iterations),
                "HERMES_DELEGATE_AUTO_APPROVE": (
                    "1" if self._delegate_auto_approve else "0"
                ),
                "HERMES_DELEGATE_ENABLED_TOOLSETS": json.dumps(self.enabled_toolsets),
                "HERMES_DELEGATE_DISABLED_TOOLSETS": json.dumps(self.disabled_toolsets),
                "HERMES_DELEGATE_PROMPT_FILE": prompt_path,
                "HERMES_DELEGATE_SYSTEM_PROMPT_FILE": system_prompt_path,
            }
        )
        # The child policy must win before hermes_cli.main imports plugins and
        # approval.py freezes YOLO. Delaying this until run_oneshot() lets a
        # parent process's ambient flags silently override the child envelope.
        if self._delegate_auto_approve:
            env["HERMES_YOLO_MODE"] = "1"
            env["HERMES_ACCEPT_HOOKS"] = "1"
        else:
            env.pop("HERMES_YOLO_MODE", None)
            env.pop("HERMES_ACCEPT_HOOKS", None)
        # These describe the parent conversation and must not impersonate it in
        # the child process. The explicit delegate variables above are the only
        # cross-process identity handoff.
        env.pop("HERMES_SESSION_ID", None)
        env.pop("HERMES_UI_SESSION_ID", None)
        env["HERMES_SESSION_SOURCE"] = "delegate-cli"
        checkout = str(Path(__file__).resolve().parents[1])
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (checkout, existing_pythonpath) if part
        )
        return env

    def run_conversation(
        self,
        user_message: str,
        task_id: Optional[str] = None,
        stream_callback=None,
        **_: Any,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="hermes-cli-delegate-") as temp_dir:
            usage_path = str(Path(temp_dir) / "usage.json")
            prompt_path = Path(temp_dir) / "prompt.txt"
            system_prompt_path = Path(temp_dir) / "system-prompt.txt"
            prompt_path.write_text(user_message, encoding="utf-8")
            system_prompt_path.write_text(self.system_prompt, encoding="utf-8")
            command = self._command(usage_path)
            started = time.monotonic()
            try:
                process_kwargs: dict[str, Any] = {}
                if sys.platform == "win32":
                    process_kwargs["creationflags"] = (
                        windows_hide_flags() | subprocess.CREATE_NEW_PROCESS_GROUP
                    )
                else:
                    process_kwargs["start_new_session"] = True
                process = subprocess.Popen(
                    command,
                    cwd=self.cwd,
                    env=self._environment(str(prompt_path), str(system_prompt_path)),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **process_kwargs,
                )
            except OSError as exc:
                return self._failure_result(
                    f"CLI subprocess could not start: {exc}", exit_code=None
                )

            with self._process_lock:
                self._process = process
                self.pid = process.pid
                self._last_activity_ts = time.time()
                interrupt_already_requested = self._interrupt_requested
            if interrupt_already_requested:
                self._terminate_process_tree(process)
            stdout, stderr = process.communicate()
            with self._process_lock:
                self._process = None
                self._last_activity_ts = time.time()

            usage: dict[str, Any] = {}
            try:
                usage = json.loads(Path(usage_path).read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                usage = {}
            try:
                api_calls = self._apply_usage(usage)
            except (AttributeError, TypeError, ValueError) as exc:
                return self._failure_result(
                    f"CLI subprocess wrote an invalid usage receipt: {exc}",
                    exit_code=process.returncode,
                    duration=time.monotonic() - started,
                )

            if process.returncode != 0:
                detail = (stderr or stdout or "no diagnostic output").strip()
                return self._failure_result(
                    f"CLI subprocess exited with code {process.returncode}: {detail}",
                    exit_code=process.returncode,
                    duration=time.monotonic() - started,
                )

            usage_session_id = str(usage.get("session_id") or "")
            if usage_session_id != self.session_id:
                return self._failure_result(
                    "CLI subprocess did not prove the expected durable child session "
                    f"(expected {self.session_id}, got {usage_session_id or 'none'}).",
                    exit_code=process.returncode,
                    duration=time.monotonic() - started,
                )

            usage_failed = usage.get("failed") is True
            usage_partial = usage.get("partial") is True
            usage_incomplete = usage.get("completed") is False
            if usage_failed or usage_partial or usage_incomplete:
                reported_state = (
                    "failed"
                    if usage_failed
                    else "partial" if usage_partial else "incomplete"
                )
                detail = str(usage.get("failure") or "").strip()
                return self._failure_result(
                    "CLI subprocess usage receipt reported "
                    f"{reported_state}{f': {detail}' if detail else ''}.",
                    exit_code=process.returncode,
                    duration=time.monotonic() - started,
                )

            summary = stdout.strip()
            if not summary:
                return self._failure_result(
                    "CLI subprocess exited successfully but produced no final response.",
                    exit_code=process.returncode,
                    duration=time.monotonic() - started,
                )
            return {
                "final_response": summary,
                "completed": True,
                "api_calls": api_calls,
                "messages": [],
                "cli_exit_code": process.returncode,
            }

    def _apply_usage(self, usage: dict[str, Any]) -> int:
        self.runtime_provider = str(usage.get("provider") or "")
        if not self.provider:
            self.provider = self.runtime_provider
        self.runtime_model = str(usage.get("model") or "")
        if not self.model:
            self.model = self.runtime_model
        self.session_prompt_tokens = int(usage.get("input_tokens") or 0)
        self.session_completion_tokens = int(usage.get("output_tokens") or 0)
        self.session_reasoning_tokens = int(usage.get("reasoning_tokens") or 0)
        self.session_estimated_cost_usd = float(usage.get("estimated_cost_usd") or 0.0)
        self.session_cost_status = str(usage.get("cost_status") or "unknown")
        self.session_cost_source = str(usage.get("cost_source") or "none")
        return int(usage.get("api_calls") or 0)

    def _failure_result(
        self,
        error: str,
        *,
        exit_code: Optional[int],
        duration: Optional[float] = None,
    ) -> dict[str, Any]:
        return {
            "final_response": "",
            "completed": False,
            "failed": True,
            "interrupted": self._interrupt_requested,
            "error": error,
            "api_calls": 0,
            "messages": [],
            "cli_exit_code": exit_code,
            "duration_seconds": duration,
        }

    def get_activity_summary(self) -> dict[str, Any]:
        # The wrapper process is not a child tool call. While communicate() is
        # blocked we cannot observe an internal CLI tool transition, so expose
        # no current tool and let the async monitor apply its idle threshold to
        # a frozen launch timestamp rather than treating the whole subprocess
        # lifetime as a legitimately slow tool operation.
        return {
            "api_call_count": 0,
            "max_iterations": self.max_iterations,
            "current_tool": None,
            "last_activity_ts": self._last_activity_ts,
            "last_activity_desc": "running dedicated CLI session",
        }

    def hard_interrupt(self, message: Optional[str] = None) -> None:
        self._interrupt_requested = True
        with self._process_lock:
            process = self._process
        if process is not None and process.poll() is None:
            self._terminate_process_tree(process)

    interrupt = hard_interrupt

    def steer(self, text: str) -> bool:
        # One-shot CLI sessions have no interactive input channel. Refuse rather
        # than pretending a steer was delivered.
        return False

    def close(self) -> None:
        with self._process_lock:
            process = self._process
        if process is not None and process.poll() is None:
            self._terminate_process_tree(process)

    @staticmethod
    def _terminate_process_tree(
        process: subprocess.Popen[str], timeout_seconds: float = 2.0
    ) -> None:
        """Terminate a CLI process and descendants without an unbounded wait."""
        if process.poll() is not None:
            return

        # The POSIX launch path uses ``start_new_session=True``, so this PID is
        # also the process-group leader. Signal that stable boundary before
        # taking a psutil snapshot: a child created after recursive enumeration
        # still inherits the group and cannot retain this process's pipes.
        process_group: int | None = None
        if os.name == "posix":
            try:
                if os.getpgid(process.pid) == process.pid:
                    process_group = process.pid
                    os.killpg(process_group, signal.SIGTERM)
            except OSError:
                pass

        try:
            import psutil

            root = psutil.Process(process.pid)
            processes = root.children(recursive=True) + [root]
            for item in reversed(processes):
                try:
                    item.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(processes, timeout=timeout_seconds)
            for item in alive:
                try:
                    item.kill()
                except psutil.Error:
                    pass
            if alive:
                psutil.wait_procs(alive, timeout=timeout_seconds)
        except Exception:
            try:
                process.terminate()
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        finally:
            if process_group is not None:
                try:
                    # A SIGTERM handler can fork after psutil enumerates. Kill
                    # the group one last time so such a late child cannot hold
                    # stdout/stderr open after the root has exited.
                    os.killpg(process_group, signal.SIGKILL)
                except OSError:
                    pass
