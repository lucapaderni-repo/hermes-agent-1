"""B5: session-boundary passes — value gate (extract-at-end) + curate-at-start.

ADR-0001's two gated passes:
- extract-at-end: additive distillation of durable facts, gated on session
  value (message count) — short sessions skip.
- curate-at-start: subtractive fresh-eye compaction of over-cap dynamic
  components, gated on cap — no churn when under cap.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


def _make_minimal_agent(memory_manager, context_compressor, session_id="abc"):
    obj = SimpleNamespace(
        _memory_manager=memory_manager,
        context_compressor=context_compressor,
        session_id=session_id,
    )
    obj.commit_memory_session = AIAgent.commit_memory_session.__get__(obj)
    obj.shutdown_memory_provider = AIAgent.shutdown_memory_provider.__get__(obj)
    return obj


class TestExtractAtEndValueGate:
    """B5: extract-at-end skips short sessions (value gate = message count)."""

    def test_short_session_skips_extraction(self):
        mm = MagicMock()
        ctx = MagicMock()
        agent = _make_minimal_agent(mm, ctx)
        msgs = [{"role": "user", "content": "hi"}]  # 1 message < 5 gate
        with patch("run_agent._session_boundary_min_messages", return_value=5):
            agent.commit_memory_session(msgs)
        mm.on_session_end.assert_not_called()

    def test_valuable_session_runs_extraction(self):
        mm = MagicMock()
        ctx = MagicMock()
        agent = _make_minimal_agent(mm, ctx)
        msgs = [{"role": "user", "content": f"m{i}"} for i in range(8)]
        with patch("run_agent._session_boundary_min_messages", return_value=5):
            agent.commit_memory_session(msgs)
        mm.on_session_end.assert_called_once()

    def test_shutdown_also_gated(self):
        mm = MagicMock()
        ctx = MagicMock()
        agent = _make_minimal_agent(mm, ctx)
        msgs = [{"role": "user", "content": "hi"}]
        with patch("run_agent._session_boundary_min_messages", return_value=5):
            agent.shutdown_memory_provider(msgs)
        mm.on_session_end.assert_not_called()


class TestCurateAtStart:
    """B5: curate-at-start runs only when a dynamic component is over cap."""

    def _store(self, tmp_path, memory_entries, user_entries, mem_limit=2200, user_limit=1375):
        from tools.memory_tool import MemoryStore

        store = MemoryStore(memory_char_limit=mem_limit, user_char_limit=user_limit)
        with patch("tools.memory_tool.get_memory_dir", return_value=tmp_path):
            store.memory_entries = memory_entries
            store.user_entries = user_entries
            store.save_to_disk("memory")
            store.save_to_disk("user")
            store.load_from_disk()
        return store

    def test_over_cap_memory_signals_curation(self, tmp_path):
        store = self._store(
            tmp_path,
            memory_entries=["x" * 1000, "y" * 1000, "z" * 1000],  # 3000 > 2200
            user_entries=["short"],
        )
        result = store.curate_at_start()
        assert result["memory_over_cap"] is True
        assert result["user_over_cap"] is False

    def test_under_cap_is_noop(self, tmp_path):
        store = self._store(
            tmp_path,
            memory_entries=["a" * 100, "b" * 100],
            user_entries=["c" * 100],
        )
        result = store.curate_at_start()
        assert result["memory_over_cap"] is False
        assert result["user_over_cap"] is False
        assert result["curated"] is False

    def test_over_cap_user_signals_curation(self, tmp_path):
        store = self._store(
            tmp_path,
            memory_entries=["a" * 100],
            user_entries=["x" * 800, "y" * 800],  # 1600 > 1375
        )
        result = store.curate_at_start()
        assert result["memory_over_cap"] is False
        assert result["user_over_cap"] is True
