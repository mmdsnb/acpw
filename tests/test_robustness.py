from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    NewSessionResponse,
    PromptResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SetSessionConfigOptionResponse,
    TextContentBlock,
)

from acpw.cli import _http_agent_factory
from acpw.config import Backend
from acpw.proxy.agent import ProxyAgent
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


class _StubClient:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self.updates.append((session_id, update))


class _StubBackendClient:
    def __init__(self, *, model_option_id: str = "model", models: list[str] | None = None) -> None:
        self.model_option_id = model_option_id
        self.models = models or ["m1", "m2"]
        self.new_session_calls: list[dict[str, Any]] = []
        self.prompt_calls: list[tuple[str, str]] = []
        self.config_calls: list[tuple[str, str, Any]] = []
        self._seq = 0

    def _model_select(self, current: str | None = None) -> SessionConfigOptionSelect:
        return SessionConfigOptionSelect(
            id=self.model_option_id,
            name="Model",
            category="model",
            type="select",
            current_value=current or self.models[0],
            options=[SessionConfigSelectOption(value=m, name=m.upper()) for m in self.models],
        )

    async def new_session(self, **kw: Any) -> NewSessionResponse:
        self._seq += 1
        self.new_session_calls.append(kw)
        return NewSessionResponse(session_id=f"b-{self._seq}", config_options=[self._model_select()])

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool
    ) -> SetSessionConfigOptionResponse:
        self.config_calls.append((config_id, session_id, value))
        return SetSessionConfigOptionResponse(config_options=[self._model_select(str(value))])

    async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
        text = "".join(getattr(b, "text", "") for b in prompt)
        self.prompt_calls.append((session_id, text))
        return PromptResponse(stop_reason="end_turn")


class _StubBackendProc:
    def __init__(self, client: _StubBackendClient) -> None:
        self.client = client
        self.alive = True
        self.last_activity = time.monotonic()

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    async def stop(self) -> None:
        self.alive = False


def test_handoff_does_not_duplicate_current_prompt(tmp_path: Path) -> None:
    """崩溃重建时，handoff 只包含此前历史，不会把当前新消息重复注入一遍。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        sess = agent._get_session("acpw-1", cwd=str(tmp_path))
        store.add_session("acpw-1", str(tmp_path))
        store.add_message("acpw-1", 1, "user", "first-turn")
        store.add_message("acpw-1", 1, "assistant", "first-reply")
        sess.needs_rebuild = True

        resp = await agent.prompt("acpw-1", [TextContentBlock(text="second-turn")])
        assert resp.stop_reason == "end_turn"
        assert len(backend_client.prompt_calls) == 2
        handoff_text = backend_client.prompt_calls[0][1]
        actual_text = backend_client.prompt_calls[1][1]
        assert "用户: first-turn" in handoff_text
        assert "second-turn" not in handoff_text
        assert actual_text == "second-turn"
        await agent.shutdown()

    asyncio.run(run())


def test_model_picker_survives_cache_ttl_expiry(tmp_path: Path) -> None:
    """缓存超过 600s TTL 后，聚合模型下拉仍保持可用，不会突然消失。"""
    store = Store(tmp_path / "acpw.db")
    stale_ts = time.time() - 3600
    store.set_setting(
        "models:a",
        json.dumps(
            {"option_id": "llm_model", "current": "a1", "options": [{"value": "a1", "name": "A1"}], "ts": stale_ts}
        ),
    )
    store.set_setting(
        "models:b",
        json.dumps({"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}], "ts": stale_ts}),
    )
    # 带 TTL 的查询视为过期（会触发后台/新建探测），但聚合渲染使用 ttl=None 不会退化为 None
    assert store.cached_models("a") is None
    assert store.cached_models("a", ttl=None) is not None

    agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store)
    agg = agent._aggregate("acpw-1")
    assert agg is not None
    assert agg.id == "llm_model"
    assert [o.value for o in agg.options] == ["a/a1", "b/b1"]
    assert agent._is_model_config("llm_model") is True
    assert agent._is_model_config("model") is True
    store.close()


def test_session_params_preserved_on_rebuild(tmp_path: Path) -> None:
    """mcp_servers / system_prompt / additional_directories 在会话重建后保持完整透传。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        agent._seed_catalog("a", [backend_client._model_select()])

        mcp_stub = [{"name": "upstream-mcp", "url": "http://example/mcp"}]
        created = await agent.new_session(
            cwd=str(tmp_path),
            additional_directories=["/extra"],
            mcp_servers=mcp_stub,
            system_prompt="be concise",
        )
        sess = agent._get_session(created.session_id)
        sess.needs_rebuild = True

        await agent._ensure_session(created.session_id)
        assert len(backend_client.new_session_calls) == 2
        rebuilt = backend_client.new_session_calls[1]
        assert rebuilt["mcp_servers"] == mcp_stub
        assert rebuilt["additional_directories"] == ["/extra"]
        assert rebuilt["system_prompt"] == "be concise"
        await agent.shutdown()

    asyncio.run(run())


def test_assistant_chunks_buffered_into_single_row(tmp_path: Path) -> None:
    """流式输出在内存中缓冲，turn 结束时合并为单条 DB 记录而非每 chunk 一次事务。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(client)

    async def run() -> None:
        sess = agent._get_session("acpw-1", cwd=str(tmp_path))
        agent._bind(sess, "b-1")
        sess.turn = 1
        for piece in ("hel", "lo ", "world"):
            await agent.forward_update("b-1", AgentMessageChunk(content=TextContentBlock(text=piece)))
        # 未 flush 前不产生碎片行
        assert store.history("acpw-1") == []
        agent._flush_assistant(sess)
        assert store.history("acpw-1") == [("assistant", "hello world")]
        await agent.shutdown()

    asyncio.run(run())


def test_switch_blocked_when_other_session_busy(tmp_path: Path) -> None:
    """多会话共享同一后端进程时，任意会话正在运行都禁止切换后端。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        s1 = agent._get_session("acpw-1", cwd=str(tmp_path))
        s2 = agent._get_session("acpw-2", cwd=str(tmp_path))
        agent._bind(s1, "b-1")
        agent._bind(s2, "b-2")
        s1.busy = True

        with pytest.raises(RequestError, match="turn 边界"):
            await agent.set_config_option("model", "acpw-2", "b/m1")
        await agent.shutdown()

    asyncio.run(run())


def test_handoff_truncates_oversized_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACPW_HANDOFF_MAX_CHARS", "80")
    store = Store(tmp_path / "acpw.db")
    store.add_session("acpw-1", str(tmp_path))
    store.add_message("acpw-1", 1, "user", "A" * 100)
    store.add_message("acpw-1", 2, "user", "LATEST_MARKER")

    agent = ProxyAgent([Backend("a", ["echo"])], store)
    material = agent._handoff_material("acpw-1")
    assert material is not None
    assert len(material) <= 80
    assert "更早的对话已截断" in material
    assert "LATEST_MARKER" in material
    store.close()


def test_http_factory_shuts_down_agent_on_connection_close(tmp_path: Path) -> None:
    """HTTP 连接关闭时立即回收对应的 ProxyAgent，不再堆积泄漏。"""
    active: set[ProxyAgent] = set()
    factory = _http_agent_factory(
        [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])],
        tmp_path / "acpw.db",
        "test",
        active,
    )

    class _FakeConn:
        def __init__(self) -> None:
            self.orig_closed = False

        async def close(self) -> None:
            self.orig_closed = True

    conn = _FakeConn()
    agent = factory(conn)
    assert agent in active

    asyncio.run(conn.close())
    assert conn.orig_closed is True
    assert len(active) == 0
    assert agent._closed is True  # type: ignore[attr-defined]
