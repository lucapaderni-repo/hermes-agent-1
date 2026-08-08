"""Real-process proof for the dedicated CLI delegation runtime."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from gateway.session_context import declare_stateless_channel
from hermes_state import SessionDB
from tools.delegate_tool import DELEGATE_BLOCKED_TOOLS, delegate_task


class _DeterministicOpenAIHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            self._json(200, {"object": "list", "data": [{"id": "deterministic-model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).requests.append(payload)
        chunks = [
            {
                "id": "chatcmpl-e2e",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "deterministic-model",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "CLI_CHILD_OK"},
                    "finish_reason": None,
                }],
            },
            {
                "id": "chatcmpl-e2e",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "deterministic-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            },
        ]
        raw = b"".join(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks)
        raw += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, status: int, body: dict):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_standard_cli_delegation_creates_exact_durable_restricted_child(monkeypatch):
    hermes_home = Path(os.environ["HERMES_HOME"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), _DeterministicOpenAIHandler)
    _DeterministicOpenAIHandler.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    (hermes_home / "config.yaml").write_text(
        "model:\n"
        "  default: deterministic-model\n"
        "  provider: custom:deterministic\n"
        "providers:\n"
        "  deterministic:\n"
        "    name: Deterministic E2E\n"
        f"    base_url: http://127.0.0.1:{port}/v1\n"
        "    api_key: test-key\n"
        "    default_model: deterministic-model\n"
        "    api_mode: chat_completions\n"
        "memory:\n"
        "  memory_enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_UI_SESSION_ID", raising=False)
    declare_stateless_channel()

    db = SessionDB()
    db.create_session(
        session_id="parent-e2e-session",
        source="cli",
        model="parent-model",
        system_prompt="parent",
        cwd=os.getcwd(),
    )
    parent = SimpleNamespace(
        session_id="parent-e2e-session",
        model="parent-model",
        provider="custom",
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="test-key",
        api_mode="chat_completions",
        platform="cli",
        enabled_toolsets=[
            "hermes-cli", "terminal", "web", "memory", "delegation",
            "clarify", "cron", "messaging",
        ],
        disabled_toolsets=None,
        valid_tool_names=set(),
        _delegate_depth=0,
        _active_children=[],
        _active_children_lock=threading.Lock(),
        _print_fn=None,
        tool_progress_callback=None,
        thinking_callback=None,
        _session_db=db,
        _interrupt_requested=False,
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0,
    )

    try:
        result = json.loads(delegate_task(
            goal="Return the exact marker CLI_CHILD_OK without calling tools.",
            runtime="cli",
            provider="custom:deterministic",
            model="deterministic-model",
            parent_agent=parent,
        ))
        entry = result["results"][0]
        row = db.get_session(entry["session_id"])
        request = _DeterministicOpenAIHandler.requests[-1]
        tool_names = {
            tool.get("function", {}).get("name")
            for tool in request.get("tools", [])
            if isinstance(tool, dict)
        }

        assert entry["status"] == "completed"
        assert entry["summary"] == "CLI_CHILD_OK"
        assert entry["runtime"] == "cli"
        assert entry["provider"] == "custom:deterministic"
        assert entry["model"] == "deterministic-model"
        assert entry["pid"] != os.getpid()
        assert entry["cli_exit_code"] == 0
        assert row is not None and row["id"] == entry["session_id"]
        assert row["source"] == "delegate-cli"
        assert row["parent_session_id"] == "parent-e2e-session"
        assert row["cwd"] == os.getcwd()
        assert request["model"] == "deterministic-model"
        assert not (DELEGATE_BLOCKED_TOOLS & tool_names)
    finally:
        server.shutdown()
        db.close()
