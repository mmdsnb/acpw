from __future__ import annotations

import asyncio
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AllowedOutcome,
    AvailableCommand,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfoUpdate,
    SessionMode,
    SessionModeState,
    SessionSystemPromptCapabilities,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SystemPrompt,
    TextContentBlock,
    ToolCallStart,
    UsageUpdate,
)

from acpw.cli import _http_agent_factory
from acpw.config import Backend
from acpw.proxy.agent import HANDOFF_FOOTER, HANDOFF_HEADER, YOLO_MODE_ID, ProxyAgent
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


class _StubClient:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_calls: list[tuple[str, Any, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: Any, **kw: Any
    ) -> RequestPermissionResponse:
        self.permission_calls.append((session_id, tool_call, options))
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))


class _StubBackendClient:
    def __init__(
        self,
        *,
        model_option_id: str = "model",
        models: list[str] | None = None,
        modes: SessionModeState | None = None,
        include_mode_config: bool = False,
    ) -> None:
        self.model_option_id = model_option_id
        self.models = models or ["m1", "m2"]
        self.modes = modes
        self.include_mode_config = include_mode_config
        self.new_session_calls: list[dict[str, Any]] = []
        self.prompt_calls: list[tuple[str, str]] = []
        self.config_calls: list[tuple[str, str, Any]] = []
        self.mode_calls: list[tuple[str, str]] = []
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

    def _mode_select(self) -> SessionConfigOptionSelect:
        assert self.modes is not None
        return SessionConfigOptionSelect(
            id="mode",
            name="Mode",
            category="mode",
            type="select",
            current_value=self.modes.current_mode_id,
            options=[SessionConfigSelectOption(value=m.id, name=m.name) for m in self.modes.available_modes],
        )

    def _config_options(self, current_model: str | None = None) -> list[Any]:
        opts: list[Any] = [self._model_select(current_model)]
        if self.include_mode_config and self.modes is not None:
            opts.append(self._mode_select())
        return opts

    async def new_session(self, **kw: Any) -> NewSessionResponse:
        self._seq += 1
        self.new_session_calls.append(kw)
        return NewSessionResponse(
            session_id=f"b-{self._seq}",
            modes=self.modes.model_copy(deep=True) if self.modes is not None else None,
            config_options=self._config_options(),
        )

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool
    ) -> SetSessionConfigOptionResponse:
        self.config_calls.append((config_id, session_id, value))
        if config_id == "mode" and self.modes is not None and isinstance(value, str):
            self.modes = self.modes.model_copy(update={"current_mode_id": value})
            return SetSessionConfigOptionResponse(config_options=self._config_options())
        return SetSessionConfigOptionResponse(config_options=self._config_options(str(value)))

    async def set_session_mode(self, session_id: str, mode_id: str, **kw: Any) -> SetSessionModeResponse:
        self.mode_calls.append((session_id, mode_id))
        if self.modes is not None:
            self.modes = self.modes.model_copy(update={"current_mode_id": mode_id})
        return SetSessionModeResponse()

    async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
        text = "".join(getattr(b, "text", "") for b in prompt)
        self.prompt_calls.append((session_id, text))
        return PromptResponse(stop_reason="end_turn")


class _StubBackendProc:
    def __init__(
        self, client: _StubBackendClient, *, init_response: InitializeResponse | None = None
    ) -> None:
        self.client = client
        self.alive = True
        self.init_response = init_response
        self.last_activity = time.monotonic()

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    async def stop(self) -> None:
        self.alive = False


def test_handoff_does_not_duplicate_current_prompt(tmp_path: Path) -> None:
    """崩溃重建时，handoff 搭便车拼在当前消息前一次发出，不空跑确认轮也不重复注入当前新消息。"""
    from acpw.proxy.agent import HANDOFF_FOOTER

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
        assert len(backend_client.prompt_calls) == 1
        combined = backend_client.prompt_calls[0][1]
        assert HANDOFF_FOOTER in combined
        history_part, current_part = combined.split(HANDOFF_FOOTER, 1)
        assert "用户: first-turn" in history_part
        assert "second-turn" not in history_part
        assert current_part == "second-turn"

        # 下一轮不再重复携带 handoff
        resp2 = await agent.prompt("acpw-1", [TextContentBlock(text="third-turn")])
        assert resp2.stop_reason == "end_turn"
        assert len(backend_client.prompt_calls) == 2
        assert backend_client.prompt_calls[1][1] == "third-turn"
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



def test_assistant_tool_call_inserts_paragraph_break(tmp_path: Path) -> None:
    """同一轮中“先说话 → 调工具 → 再说话”在落库时自动用空行分隔，避免两段文字粘连。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(client)

    async def run() -> None:
        sess = agent._get_session("acpw-1", cwd=str(tmp_path))
        agent._bind(sess, "b-1")
        sess.turn = 1
        await agent.forward_update("b-1", AgentMessageChunk(content=TextContentBlock(text="我先查一下代码。")))
        await agent.forward_update("b-1", ToolCallStart(tool_call_id="tc-1", title="read"))
        await agent.forward_update("b-1", ToolCallStart(tool_call_id="tc-2", title="read"))
        await agent.forward_update("b-1", AgentMessageChunk(content=TextContentBlock(text="查完了。")))
        # 尾部若再有工具调用且无后续文本，不应留下多余尾部空行
        await agent.forward_update("b-1", ToolCallStart(tool_call_id="tc-3", title="read"))
        agent._flush_assistant(sess)
        assert store.history("acpw-1") == [("assistant", "我先查一下代码。\n\n查完了。")]
        await agent.shutdown()

    asyncio.run(run())



def test_prompt_preserves_image_placeholder_in_store(tmp_path: Path) -> None:
    """包含图片等非文本块的用户消息落库时保留简短占位，避免纯图片存为空串或丢失语义。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        img = ImageContentBlock(data="AAAA", mime_type="image/png")

        await agent.prompt(created.session_id, [TextContentBlock(text="你能看到图片么"), img])
        await agent.prompt(created.session_id, [img])

        assert store.history(created.session_id) == [
            ("user", "你能看到图片么\n[image]"),
            ("user", "[image]"),
        ]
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


def test_initialize_advertises_system_prompt_capability(tmp_path: Path) -> None:
    """ACPW 向上游声明支持标准 system_prompt（append），不依赖单个后端是否原生支持。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("echo", [sys.executable, str(FIXTURES / "echo_agent.py")])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        resp = await agent.initialize(protocol_version=PROTOCOL_VERSION)
        assert resp.agent_capabilities is not None
        assert resp.agent_capabilities.session_capabilities is not None
        assert resp.agent_capabilities.session_capabilities.system_prompt is not None
        await agent.shutdown()

    asyncio.run(run())



def test_system_prompt_routed_to_antigravity_meta(tmp_path: Path) -> None:
    """后端声明 _meta.antigravity.systemPrompt.append 时，翻译为私有 _meta 并合并 system_prompt。"""
    store = Store(tmp_path / "acpw.db")
    backend_cfg = Backend("agy", ["ssh", "cai", "agy acp"])
    agent = ProxyAgent([backend_cfg], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        init_resp = InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                field_meta={"antigravity": {"tier": True, "systemPrompt": {"append": True}}}
            ),
        )
        agent._backend = _StubBackendProc(backend_client, init_response=init_resp)  # type: ignore[assignment]
        agent._seed_catalog("agy", [backend_client._model_select()])

        user_sp = SystemPrompt(mode="append", content=[TextContentBlock(text="ALWAYS BE BRIEF")])
        await agent.new_session(cwd=str(tmp_path), system_prompt=user_sp)

        call = backend_client.new_session_calls[0]
        assert "system_prompt" not in call
        assert call["antigravity"]["systemPrompt"]["append"] == "ALWAYS BE BRIEF"
        await agent.shutdown()

    asyncio.run(run())



def test_system_prompt_standard_backend_receives_system_prompt(tmp_path: Path) -> None:
    """后端声明标准 session_capabilities.system_prompt 时，以标准 SystemPrompt 透传。"""
    store = Store(tmp_path / "acpw.db")
    backend_cfg = Backend("std", ["ssh", "box", "std acp"])
    agent = ProxyAgent([backend_cfg], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        init_resp = InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                session_capabilities=SessionCapabilities(system_prompt=SessionSystemPromptCapabilities())
            ),
        )
        agent._backend = _StubBackendProc(backend_client, init_response=init_resp)  # type: ignore[assignment]
        agent._seed_catalog("std", [backend_client._model_select()])

        user_sp = SystemPrompt(mode="append", content=[TextContentBlock(text="USE CHINESE")])
        await agent.new_session(cwd=str(tmp_path), system_prompt=user_sp)

        call = backend_client.new_session_calls[0]
        assert "antigravity" not in call
        sp = call["system_prompt"]
        assert isinstance(sp, SystemPrompt)
        assert sp.mode == "append"
        texts = [getattr(b, "text", "") for b in sp.content]
        assert texts == ["USE CHINESE"]
        await agent.shutdown()

    asyncio.run(run())



def test_system_prompt_fallback_for_unsupported_backend_does_not_pollute_store(tmp_path: Path) -> None:
    """不支持任何 system_prompt 声明的后端：不在 new_session 传参，在首轮 prompt 兜底注入且不污染 DB。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("legacy", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        backend_client = _StubBackendClient()
        init_resp = InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
        )
        agent._backend = _StubBackendProc(backend_client, init_response=init_resp)  # type: ignore[assignment]
        agent._seed_catalog("legacy", [backend_client._model_select()])

        created = await agent.new_session(
            cwd=str(tmp_path),
            system_prompt=SystemPrompt(mode="append", content=[TextContentBlock(text="FALLBACK_RULE")]),
        )
        call = backend_client.new_session_calls[0]
        assert "system_prompt" not in call
        assert "antigravity" not in call

        await agent.prompt(created.session_id, [TextContentBlock(text="hello")])
        await agent.prompt(created.session_id, [TextContentBlock(text="second")])

        # 仅首轮向后端携带系统指令，第二轮不再重复，且 DB 中只存原始用户消息
        assert "FALLBACK_RULE" in backend_client.prompt_calls[0][1]
        assert "hello" in backend_client.prompt_calls[0][1]
        assert backend_client.prompt_calls[1][1] == "second"
        assert store.history(created.session_id) == [("user", "hello"), ("user", "second")]
        await agent.shutdown()

    asyncio.run(run())



def test_acpw_commands_advertised_and_merged_with_backend_commands(tmp_path: Path) -> None:
    """new_session 后推送 /acpw:* 声明，且与后端命令合并时保留后端原生 /model。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(client)

    async def run() -> None:
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        cmd_updates = [u for _, u in client.updates if isinstance(u, AvailableCommandsUpdate)]
        assert len(cmd_updates) == 1
        assert [c.name for c in cmd_updates[0].available_commands] == [
            "acpw:status",
            "acpw:model",
            "acpw:mode",
            "acpw:rename",
            "acpw:retry",
            "acpw:sync",
            "acpw:usage",
            "acpw:export",
            "acpw:reload",
        ]

        sess = agent._get_session(created.session_id)
        assert sess.bsid is not None
        await agent.forward_update(
            sess.bsid,
            AvailableCommandsUpdate(
                available_commands=[
                    AvailableCommand(name="model", description="backend native"),
                    AvailableCommand(name="compact", description="compact history"),
                    AvailableCommand(name="acpw:status", description="duplicate should be replaced"),
                ]
            ),
        )
        cmd_updates = [u for _, u in client.updates if isinstance(u, AvailableCommandsUpdate)]
        assert len(cmd_updates) == 2
        merged = cmd_updates[-1].available_commands
        assert [c.name for c in merged] == [
            "acpw:status",
            "acpw:model",
            "acpw:mode",
            "acpw:rename",
            "acpw:retry",
            "acpw:sync",
            "acpw:usage",
            "acpw:export",
            "acpw:reload",
            "model",
            "compact",
        ]
        assert "查看当前会话状态" in merged[0].description
        assert merged[9].description == "backend native"
        await agent.shutdown()

    asyncio.run(run())



def test_acpw_model_command_list_switch_and_passthrough(tmp_path: Path) -> None:
    """验证 /acpw:model 列出与切换、不污染历史、且旧 /model 与自然语言原样放行给后端。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(client)

    async def run() -> None:
        backend_client = _StubBackendClient(models=["provider/m1", "provider/m2"])
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        # 建会话时即应记录默认模型，供 acpw status 展示
        assert store.model_choice(vsid, "a") == "provider/m1"
        client.updates.clear()

        # 带客户端附加多行后缀的 /acpw:model 仍可列出模型
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:model\n\n当前时间是 2026-12-03")])
        assert resp.stop_reason == "end_turn"
        assert backend_client.prompt_calls == []
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "### a\n\n- `1` `a/provider/m1`" in msg
        assert "**(当前)**" in msg
        assert "\n- `2` `a/provider/m2`" in msg

        # 按序号切换同后端模型，推送 ConfigOptionUpdate 且不写入历史
        client.updates.clear()
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:model 2\n\n尾部提示词")])
        assert resp.stop_reason == "end_turn"
        assert backend_client.config_calls[-1] == ("model", "b-1", "provider/m2")
        assert store.model_choice(vsid, "a") == "provider/m2"
        assert any(isinstance(u, ConfigOptionUpdate) for _, u in client.updates)
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "已切换到 a/provider/m2" in msg
        assert store.history(vsid) == []

        # 拼错英文模型名 → 拦截并提示未找到
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:model unknown-xyz")])
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "未找到匹配的模型或后端" in msg
        assert backend_client.prompt_calls == []

        # 旧的 /model 不再拦截，自然语言提问也不拦截 → 正常放行给后端
        await agent.prompt(vsid, [TextContentBlock(text="/model")])
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:model 这个命令是怎么实现的？")])
        assert len(backend_client.prompt_calls) == 2
        assert backend_client.prompt_calls[0][1] == "/model"
        assert "是怎么实现的" in backend_client.prompt_calls[1][1]
        await agent.shutdown()

    asyncio.run(run())



def test_acpw_model_command_switches_backend_by_name_end_to_end(tmp_path: Path) -> None:
    """使用真实子进程后端验证 `/acpw:model <后端名>` 一键切换后端并交接上下文。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    echo = [sys.executable, str(FIXTURES / "echo_agent.py")]
    agent = ProxyAgent([Backend("alpha", echo), Backend("beta", echo)], store, backend_name="alpha")
    agent.on_connect(client)

    async def run() -> None:
        try:
            await agent.initialize(protocol_version=PROTOCOL_VERSION)
            created = await agent.new_session(cwd=str(tmp_path))
            vsid = created.session_id
            await agent.prompt(vsid, [TextContentBlock(text="remember-42")])
            client.updates.clear()

            # 只输入后端名 `/acpw:model beta` 直接切到 beta 后端
            resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:model beta")])
            assert resp.stop_reason == "end_turn"
            assert agent._name == "beta"
            reply = "".join(u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk))
            assert "已切换到 beta" in reply
            assert "已切换后端并交接上下文" in reply
            assert any(isinstance(u, ConfigOptionUpdate) for _, u in client.updates)

            # 确认历史未被 `/acpw:model beta` 污染
            assert [r for r in store.history(vsid) if r[0] == "user"] == [("user", "remember-42")]
        finally:
            await agent.shutdown()

    asyncio.run(run())



def test_acpw_rename_mode_and_status_commands(tmp_path: Path) -> None:
    """验证 /acpw:rename、/acpw:mode、/acpw:status 的完整行为且不污染历史。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("agy", ["echo"])], store)
    agent.on_connect(client)

    agy_modes = SessionModeState(
        current_mode_id="plan",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="plan", name="Plan"),
        ],
    )

    async def run() -> None:
        backend_client = _StubBackendClient(
            models=["gemini-2.5-pro", "claude-sonnet-4"],
            modes=agy_modes,
            include_mode_config=True,
        )
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        client.updates.clear()

        # 1. /acpw:rename 无参数 → 提示未设置和用法
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:rename")])
        assert resp.stop_reason == "end_turn"
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "尚未设置标题" in msg

        # 2. /acpw:rename 带中文标题与多行尾部后缀 → 仅取首行，落库并推送 SessionInfoUpdate
        client.updates.clear()
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:rename 排查超时问题\n\n尾部附加信息")])
        assert resp.stop_reason == "end_turn"
        assert store.get_title(vsid) == "排查超时问题"
        info_updates = [u for _, u in client.updates if isinstance(u, SessionInfoUpdate)]
        assert len(info_updates) == 1
        assert info_updates[0].title == "排查超时问题"
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "已将会话重命名为: 排查超时问题" in msg

        # 3. /acpw:mode 列出模式，再 /acpw:mode yolo 开启代理 YOLO（顺带离开 plan）
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:mode")])
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "当前模式: `plan`" in msg
        assert "\n- `1` `default`\n- `2` `plan` **(当前)**" in msg
        assert "`3` `yolo`" in msg

        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:mode yolo")])
        assert agent._get_session(vsid).yolo is True
        assert backend_client.mode_calls[-1] == ("b-1", "default")
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "已切换模式为 yolo" in msg
        assert "ACPW 代理自动放通" in msg

        # 4. /acpw:status 展示完整会话信息（含标题、后端、模型、YOLO 模式、目录）
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:status")])
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert f"- **会话**: `{vsid}` (排查超时问题)" in msg
        assert "- **后端**: `agy`" in msg
        assert "- **模型**: `agy/gemini-2.5-pro`" in msg
        assert "- **模式**: `yolo`" in msg
        assert "ACPW 代理放通" in msg
        assert f"- **目录**: `{tmp_path}`" in msg

        # 5. /acpw:mode 1 切回 default，关闭代理 YOLO
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:mode 1")])
        assert agent._get_session(vsid).yolo is False
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "已切换模式为 default" in msg

        # 所有 /acpw:* 命令均不入历史、不发给后端 LLM
        assert backend_client.prompt_calls == []
        assert store.history(vsid) == []
        await agent.shutdown()

    asyncio.run(run())



def test_load_session_returns_modes_with_yolo(tmp_path: Path) -> None:
    """new_session 与 load_session 均返回 modes（含代理层 YOLO），且 config_options[category=mode] 保持同步。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("agy", ["echo"])], store)
    agent.on_connect(client)

    agy_modes = SessionModeState(
        current_mode_id="default",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="accept-edits", name="Accept edits"),
            SessionMode(id="plan", name="Plan"),
        ],
    )

    async def run() -> None:
        backend_client = _StubBackendClient(modes=agy_modes, include_mode_config=True)
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        assert created.modes is not None
        assert created.modes.current_mode_id == "default"
        assert [m.id for m in created.modes.available_modes] == ["default", "accept-edits", "plan", YOLO_MODE_ID]
        mode_opt = next(o for o in (created.config_options or []) if getattr(o, "category", None) == "mode")
        assert YOLO_MODE_ID in [o.value for o in mode_opt.options]

        # load_session 同样返回 modes 与 config_options
        loaded = await agent.load_session(cwd=str(tmp_path), session_id=created.session_id)
        assert loaded.modes is not None
        assert [m.id for m in loaded.modes.available_modes] == ["default", "accept-edits", "plan", YOLO_MODE_ID]
        await agent.shutdown()

    asyncio.run(run())



def test_proxy_yolo_auto_approves_with_allow_once_and_restores_on_switch_back(tmp_path: Path) -> None:
    """开启代理层 YOLO 后自动以 allow_once 放通权限（不污染白名单），切回 default 立即恢复人工审批。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("agy", ["echo"])], store)
    agent.on_connect(client)

    agy_modes = SessionModeState(
        current_mode_id="default",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="plan", name="Plan"),
        ],
    )
    perm_options = [
        PermissionOption(option_id="always", name="Allow always", kind="allow_always"),
        PermissionOption(option_id="once", name="Allow once", kind="allow_once"),
        PermissionOption(option_id="deny", name="Reject", kind="reject_once"),
    ]

    async def run() -> None:
        backend_client = _StubBackendClient(modes=agy_modes, include_mode_config=True)
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 默认模式：转发给上游客户端审批
        await agent.forward_permission(vsid, ToolCallStart(tool_call_id="t1", title="shell"), perm_options)
        assert len(client.permission_calls) == 1

        # 切换到 YOLO：推送 CurrentModeUpdate，后续权限自动选 allow_once 放通，不再打扰上游客户端
        client.updates.clear()
        await agent.set_session_mode(vsid, YOLO_MODE_ID)
        mode_updates = [u for _, u in client.updates if isinstance(u, CurrentModeUpdate)]
        assert mode_updates and mode_updates[-1].current_mode_id == YOLO_MODE_ID

        resp = await agent.forward_permission(vsid, ToolCallStart(tool_call_id="t2", title="shell"), perm_options)
        assert isinstance(resp.outcome, AllowedOutcome)
        assert resp.outcome.option_id == "once"  # 优先 allow_once，避免污染后端持久化白名单
        assert len(client.permission_calls) == 1

        # 切回 default：透传给后端并恢复人工审批
        await agent.set_session_mode(vsid, "default")
        assert backend_client.mode_calls[-1] == ("b-1", "default")
        await agent.forward_permission(vsid, ToolCallStart(tool_call_id="t3", title="shell"), perm_options)
        assert len(client.permission_calls) == 2
        await agent.shutdown()

    asyncio.run(run())



def test_proxy_yolo_leaves_plan_mode_before_enabling(tmp_path: Path) -> None:
    """后端正处于 plan 只读模式时切到 YOLO，先将后端切回 default 再开启自动放通。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("agy", ["echo"])], store)
    agent.on_connect(client)

    agy_modes = SessionModeState(
        current_mode_id="plan",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="plan", name="Plan"),
        ],
    )

    async def run() -> None:
        backend_client = _StubBackendClient(modes=agy_modes)
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))

        await agent.set_session_mode(created.session_id, YOLO_MODE_ID)
        assert backend_client.mode_calls == [("b-1", "default")]
        assert agent._get_session(created.session_id).yolo is True
        await agent.shutdown()

    asyncio.run(run())



def test_native_yolo_backend_not_duplicated(tmp_path: Path) -> None:
    """后端原生 yolo（如 bypassPermissions）统一暴露为 `yolo`，写入时再回译成后端原生 id。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("claude", ["echo"])], store)
    agent.on_connect(client)

    native_modes = SessionModeState(
        current_mode_id="default",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="bypassPermissions", name="Bypass Permissions"),
        ],
    )

    async def run() -> None:
        backend_client = _StubBackendClient(modes=native_modes)
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        assert created.modes is not None
        # 原生 bypassPermissions 在对外契约里统一叫 yolo，不再暴露后端私有名
        assert [m.id for m in created.modes.available_modes] == ["default", YOLO_MODE_ID]

        await agent.set_session_mode(created.session_id, YOLO_MODE_ID)
        assert backend_client.mode_calls == [("b-1", "bypassPermissions")]
        assert agent._get_session(created.session_id).yolo is False

        # 老客户端仍可能发后端原生名，同样回译到原生 id
        await agent.set_session_mode(created.session_id, "bypassPermissions")
        assert backend_client.mode_calls == [("b-1", "bypassPermissions"), ("b-1", "bypassPermissions")]
        await agent.shutdown()

    asyncio.run(run())



def test_probe_missing_runs_when_monotonic_clock_is_small(tmp_path: Path, monkeypatch: Any) -> None:
    """开机不足 60 秒（time.monotonic() < PROBE_FAILURE_BACKOFF）时，从未失败过的后端仍应被正常探测。"""
    import acpw.proxy.agent as agent_mod

    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store, backend_name="a")
    probed: list[str] = []

    async def fake_probe(backend: Backend, cwd: str, timeout: float = 20.0) -> dict[str, Any]:
        probed.append(backend.name)
        return {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}]}

    monkeypatch.setattr(agent_mod.time, "monotonic", lambda: 12.0)
    monkeypatch.setattr(agent_mod, "probe_models", fake_probe)

    async def run() -> None:
        await agent._probe_missing(str(tmp_path))
        if agent._probe_task is not None:
            await agent._probe_task

    asyncio.run(run())
    assert probed == ["b"]
    assert store.cached_models("b") is not None


def test_load_session_preserves_backend_commands_during_suppressed_restore(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """load_session 重建期间后端在 new_session/set_config_option 窗口发出的命令列表不应被吞掉。"""
    store = Store(tmp_path / "acpw.db")
    store.add_session("acpw-1", str(tmp_path))
    store.add_message("acpw-1", 1, "user", "hi")
    store.add_message("acpw-1", 1, "assistant", "hello")
    store.set_model_choice("acpw-1", "a", "m2")

    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store, backend_name="a")
    agent.on_connect(client)

    class _CmdsDuringSetupClient(_StubBackendClient):
        async def new_session(self, *args: Any, **kwargs: Any) -> NewSessionResponse:
            resp = await super().new_session(*args, **kwargs)
            # 模拟后端在 _bind 之前就抢先推送命令（及噪音 usage）
            await agent.forward_update(
                resp.session_id,
                AvailableCommandsUpdate(available_commands=[AvailableCommand(name="early", description="early")]),
            )
            await agent.forward_update(resp.session_id, UsageUpdate(used=0, size=1000))
            return resp

        async def set_config_option(
            self, config_id: str, session_id: str, value: Any
        ) -> SetSessionConfigOptionResponse:
            resp = await super().set_config_option(config_id, session_id, value)
            # 模拟 opencode/agy 在抑制窗口内推送完整原生命令
            await agent.forward_update(
                session_id,
                AvailableCommandsUpdate(available_commands=[AvailableCommand(name="compact", description="native")]),
            )
            await agent.forward_update(session_id, UsageUpdate(used=0, size=1000))
            return resp

    bc = _CmdsDuringSetupClient()
    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda cmd, proxy: _Proc(bc))

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        await agent.load_session(cwd=str(tmp_path), session_id="acpw-1")
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert not [u for _, u in client.updates if isinstance(u, UsageUpdate)]
        cmd_updates = [u for _, u in client.updates if isinstance(u, AvailableCommandsUpdate)]
        assert len(cmd_updates) == 1
        names = [c.name for c in cmd_updates[0].available_commands]
        assert names == [
            "acpw:status",
            "acpw:model",
            "acpw:mode",
            "acpw:rename",
            "acpw:retry",
            "acpw:sync",
            "acpw:usage",
            "acpw:export",
            "acpw:reload",
            "compact",
        ]
        await agent.shutdown()

    asyncio.run(run())



def test_switch_suppresses_zero_usage_and_refreshes_backend_commands(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """跨后端切换时屏蔽空会话的 usage_update(0)，并在切换成功后合并推送新后端命令。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    store.cache_models("a", {"option_id": "model", "current": "m1", "options": [{"value": "m1", "name": "M1"}]})
    store.cache_models(
        "b",
        {
            "option_id": "model",
            "current": "b0",
            "options": [{"value": "b0", "name": "B0"}, {"value": "b1", "name": "B1"}],
        },
    )

    class _SwitchBackendClient(_StubBackendClient):
        def __init__(self, proxy: ProxyAgent, *, cmds: list[AvailableCommand], **kw: Any) -> None:
            super().__init__(**kw)
            self._proxy = proxy
            self._cmds = cmds

        async def set_config_option(
            self, config_id: str, session_id: str, value: Any
        ) -> SetSessionConfigOptionResponse:
            resp = await super().set_config_option(config_id, session_id, value)
            await self._proxy.forward_update(session_id, UsageUpdate(used=0, size=1000))
            await self._proxy.forward_update(session_id, AvailableCommandsUpdate(available_commands=self._cmds))
            return resp

    agent = ProxyAgent([Backend("a", ["a"]), Backend("b", ["b"])], store, backend_name="a")
    agent.on_connect(client)

    bc_a = _SwitchBackendClient(agent, cmds=[AvailableCommand(name="old_only", description="a")], models=["m1"])
    bc_b = _SwitchBackendClient(agent, cmds=[AvailableCommand(name="new_cmd", description="b")], models=["b0", "b1"])

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    def fake_proc(cmd: list[str], proxy: ProxyAgent) -> _StubBackendProc:
        return _Proc(bc_b if cmd == ["b"] else bc_a)

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", fake_proc)

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        await agent.prompt(vsid, [TextContentBlock(text="hello")])
        client.updates.clear()

        await agent.set_config_option("model", vsid, "b/b1")
        assert not [u for _, u in client.updates if isinstance(u, UsageUpdate)]
        cmd_updates = [u for _, u in client.updates if isinstance(u, AvailableCommandsUpdate)]
        assert len(cmd_updates) == 1
        assert [c.name for c in cmd_updates[0].available_commands] == [
            "acpw:status",
            "acpw:model",
            "acpw:mode",
            "acpw:rename",
            "acpw:retry",
            "acpw:sync",
            "acpw:usage",
            "acpw:export",
            "acpw:reload",
            "new_cmd",
        ]
        await agent.shutdown()

    asyncio.run(run())



def test_backend_proxy_and_env_isolated_per_backend_and_probe(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """不同后端的 proxy/env 互相隔离，同时传给主代理与 probe_models。"""
    from acpw.models import probe_models

    store = Store(tmp_path / "acpw.db")
    store.cache_models("a", {"option_id": "model", "current": "m1", "options": [{"value": "m1", "name": "M1"}]})
    store.cache_models(
        "b",
        {
            "option_id": "model",
            "current": "b0",
            "options": [{"value": "b0", "name": "B0"}, {"value": "b1", "name": "B1"}],
        },
    )

    be_a = Backend("a", ["a"], proxy="http://127.0.0.1:7890", env={"TAG": "A"})
    be_b = Backend("b", ["b"], env={"TAG": "B"})
    agent = ProxyAgent([be_a, be_b], store, backend_name="a")
    bc_a = _StubBackendClient(models=["m1"])
    bc_b = _StubBackendClient(models=["b1"])

    seen_procs: list[tuple[list[str], dict[str, str] | None]] = []

    class _EnvProc(_StubBackendProc):
        def __init__(self, cmd: list[str], proxy: ProxyAgent) -> None:
            super().__init__(bc_b if cmd == ["b"] else bc_a)
            self._cmd = cmd
            self.env: dict[str, str] | None = None

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            seen_procs.append((self._cmd, self.env))
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", _EnvProc)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        await agent.set_config_option("model", created.session_id, "b/b1")
        await agent.shutdown()

    asyncio.run(run())


    assert len(seen_procs) == 2
    cmd_a, env_a = seen_procs[0]
    cmd_b, env_b = seen_procs[1]
    assert cmd_a == ["a"] and env_a is not None
    assert env_a["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert env_a["TAG"] == "A"
    assert cmd_b == ["b"] and env_b is not None
    assert "HTTPS_PROXY" not in env_b
    assert env_b["TAG"] == "B"

    probe_envs: list[dict[str, str]] = []

    class _FakeCtx:
        def __init__(self, **kw: Any) -> None:
            probe_envs.append(kw["env"])

        async def __aenter__(self) -> tuple[Any, Any]:
            return bc_a, None

        async def __aexit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr("acpw.models.spawn_agent_process", lambda *_a, **kw: _FakeCtx(**kw))
    asyncio.run(probe_models(be_a, str(tmp_path)))
    assert probe_envs[0]["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert probe_envs[0]["TAG"] == "A"


def test_close_turn_forwards_interrupt_reason(tmp_path: Path) -> None:
    """_close_turn 向客户端透传真实中断原因（静默超时 / 请求超时 / 断连退出）。"""
    from acpw.proxy.agent import _format_interrupt_notice

    stall = _format_interrupt_notice("backend silent for 600s")
    assert "600s" in stall and "ACPW_STALL_TIMEOUT" in stall

    req = _format_interrupt_notice("backend request timeout 120s")
    assert "120s" in req and "超时" in req

    eof = _format_interrupt_notice("EOFError")
    assert "EOFError" in eof and "本轮已取消" in eof

    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["a"])], store)
    agent.on_connect(client)

    async def run() -> None:
        sess = agent._get_session("acpw-1", cwd=str(tmp_path))
        store.add_session("acpw-1", str(tmp_path))
        await agent._close_turn(sess, 1, "backend silent for 600s")

    asyncio.run(run())
    assert len(client.updates) == 1
    _vsid, chunk = client.updates[0]
    assert "600s" in chunk.content.text
    assert "ACPW_STALL_TIMEOUT" in chunk.content.text


def test_acpw_retry_command(tmp_path: Path, monkeypatch: Any) -> None:
    """验证 /acpw:retry：空会话拒绝、失败轮与完成轮回退重建并重跑、压缩边界拒绝、自然语言放行。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["a"])], store)
    agent.on_connect(client)

    class _RetryBackendClient(_StubBackendClient):
        def __init__(self, proxy: ProxyAgent) -> None:
            super().__init__()
            self._proxy = proxy
            self.calls = 0
            self.prompts: list[tuple[str, list[Any]]] = []

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            self.calls += 1
            text = "".join(getattr(b, "text", "") for b in prompt)
            self.prompts.append((session_id, prompt))
            # 交接注入不拦截
            if "你正在接续一个被中断或切换后端的会话" in text:
                return PromptResponse(stop_reason="end_turn")
            # 第 2 次用户调用模拟断连
            if text == "第二句长提示" and self.calls == 2:
                raise ConnectionError("stream lost")
            await self._proxy.forward_update(
                session_id,
                AgentMessageChunk(content=TextContentBlock(text=f"回复({self.calls}): {text}")),
            )
            return PromptResponse(stop_reason="end_turn")

    bc = _RetryBackendClient(agent)

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda _cmd, _p: _Proc(bc))

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 1. 无历史消息时提示无法重试
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:retry")])
        assert "还没有可重试" in client.updates[-1][1].content.text

        # 2. 第一轮正常完成，第二轮模拟中断
        await agent.prompt(vsid, [TextContentBlock(text="第一句")])
        r2 = await agent.prompt(vsid, [TextContentBlock(text="第二句长提示")])
        assert r2.stop_reason == "cancelled"

        # 3. 发起 /acpw:retry（带 Toad 尾部上下文也应识别为无参命令）：
        #    应删掉失败的第二轮、新建后端会话只注入第一轮、再重发 "第二句长提示"
        client.updates.clear()
        r_retry = await agent.prompt(vsid, [TextContentBlock(text="/acpw:retry\n\n[context]")])
        assert r_retry.stop_reason == "end_turn"
        texts = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)]
        assert any("正在重试上一轮" in t for t in texts)
        assert any("回复(" in t and "第二句长提示" in t for t in texts)
        # 检查历史：只有 2 轮，无重复的 "第二句长提示"
        hist = store.history(vsid)
        assert [r for r, _ in hist] == ["user", "assistant", "user", "assistant"]
        assert [t for r, t in hist if r == "user"] == ["第一句", "第二句长提示"]
        # 重建的交接文本只含第一轮，不含失败轮
        handoff_prompts = [p[0].text for _, p in bc.prompts if "你正在接续" in p[0].text]
        assert handoff_prompts and "第一句" in handoff_prompts[-1] and "第二句长提示" not in handoff_prompts[-1]

        # 4. 对已完成的最后一轮也可再次 /acpw:retry 重生成
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:retry")])
        hist2 = store.history(vsid)
        assert [t for r, t in hist2 if r == "user"] == ["第一句", "第二句长提示"]

        # 5. 自然语言提问带参数放行给后端 LLM
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:retry 是什么意思")])
        assert store.history(vsid)[-2][1] == "/acpw:retry 是什么意思"

        # 6. 已被 completed 压缩覆盖的轮次拒绝回退
        store.apply_compaction(vsid, "c1", status="completed", summary="已压缩")
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:retry")])
        assert "压缩摘要覆盖" in client.updates[-1][1].content.text

        await agent.shutdown()

    asyncio.run(run())


def test_load_session_replays_summary_plus_recent_turns(tmp_path: Path, monkeypatch: Any) -> None:
    """长会话 load_session 默认只回放最新 completed 压缩摘要 + 最近 N 轮，设 ACPW_LOAD_MAX_TURNS=0 可全量回放。"""
    from acp.schema import (
        ClientCapabilities,
        ClientSessionCapabilities,
        CompactionCapabilities,
        SessionUpdateCompactionUpdate,
        UserMessageChunk,
    )

    db = tmp_path / "acpw.db"
    store = Store(db)
    vsid = store.claim_vsid(str(tmp_path))
    for i in range(1, 13):
        store.add_message(vsid, i, "user", f"u{i}")
        store.add_message(vsid, i, "assistant", f"a{i}")
        if i == 2:
            store.apply_compaction(vsid, "c1", status="completed", summary="更早摘要")
        if i == 5:
            store.apply_compaction(vsid, "c2", status="completed", summary="最新摘要")
    store.close()

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda _c, _p: _Proc(_StubBackendClient()))

    # 1) 不支持 compaction 的客户端（如 Toad）：收到省略提示 + 最新摘要文本 + 最近 3 轮（u10..u12）
    monkeypatch.setenv("ACPW_LOAD_MAX_TURNS", "3")
    store1 = Store(db)
    client1 = _StubClient()
    agent1 = ProxyAgent([Backend("a", ["a"])], store1)
    agent1.on_connect(client1)

    async def run1() -> None:
        await agent1.initialize(PROTOCOL_VERSION)
        await agent1.load_session(cwd=str(tmp_path), session_id=vsid)
        await agent1.shutdown()

    asyncio.run(run1())
    users1 = [u.content.text for _, u in client1.updates if isinstance(u, UserMessageChunk)]
    agents1 = [u.content.text for _, u in client1.updates if isinstance(u, AgentMessageChunk)]
    assert users1 == ["u10", "u11", "u12"]
    assert "已省略更早的 9 轮历史" in agents1[0]
    assert "【历史压缩摘要】\n最新摘要" in agents1[1]
    assert "更早摘要" not in "".join(agents1)
    assert agents1[2:] == ["a10", "a11", "a12"]

    # 2) 支持 compaction 的客户端：收到省略提示 + SessionUpdateCompactionUpdate(c2) + 最近 3 轮
    store2 = Store(db)
    client2 = _StubClient()
    agent2 = ProxyAgent([Backend("a", ["a"])], store2)
    agent2.on_connect(client2)

    async def run2() -> None:
        await agent2.initialize(
            PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(
                session=ClientSessionCapabilities(compaction=CompactionCapabilities())
            ),
        )
        await agent2.load_session(cwd=str(tmp_path), session_id=vsid)
        await agent2.shutdown()

    asyncio.run(run2())
    comps2 = [u for _, u in client2.updates if isinstance(u, SessionUpdateCompactionUpdate)]
    assert len(comps2) == 1 and comps2[0].compaction_id == "c2"
    assert [u.content.text for _, u in client2.updates if isinstance(u, UserMessageChunk)] == ["u10", "u11", "u12"]

    # 3) ACPW_LOAD_MAX_TURNS=0 全量回放
    monkeypatch.setenv("ACPW_LOAD_MAX_TURNS", "0")
    store3 = Store(db)
    client3 = _StubClient()
    agent3 = ProxyAgent([Backend("a", ["a"])], store3)
    agent3.on_connect(client3)

    async def run3() -> None:
        await agent3.initialize(PROTOCOL_VERSION)
        await agent3.load_session(cwd=str(tmp_path), session_id=vsid)
        await agent3.shutdown()

    asyncio.run(run3())
    assert len([u for _, u in client3.updates if isinstance(u, UserMessageChunk)]) == 12
    assert not any("已省略更早的" in u.content.text for _, u in client3.updates if isinstance(u, AgentMessageChunk))


def test_acpw_sync_alias_binding_auto_switch_and_unbind(tmp_path: Path, monkeypatch: Any) -> None:
    """/acpw:sync 列出并绑定会话、自动切到目标后端/模型、回显最近 5 条消息、跨端续聊，且 delete 别名只解绑不删本体。"""
    import os

    from acp.schema import (
        ConfigOptionUpdate,
        CurrentModeUpdate,
        Implementation,
        SessionConfigOptionSelect,
        SessionConfigSelectOption,
        SessionInfoUpdate,
        SessionMode,
        SessionModeState,
        UserMessageChunk,
    )

    db = tmp_path / "acpw.db"
    store = Store(db)
    cwd = str(tmp_path)

    # 预先在 Toad 侧建立会话 root（后端 b + 模型 b-pro + 标题 + 3 轮共 6 条消息）
    root = store.claim_vsid(cwd)
    store.set_title(root, "Toad 原会话")
    store.set_model_choice(root, "b", "b-pro")
    store.set_mode(root, "bypassPermissions")
    store.touch(root, "b", os.getpid(), client_vsid=root, client_name="toad")
    for i in range(1, 4):
        store.add_message(root, i, "user", f"用户消息{i}")
        store.add_message(root, i, "assistant", f"助手回复{i}")
        store.record_turn(root, i, "end_turn")

    # 另一目录的历史会话（验证 /acpw:sync all）
    other = store.claim_vsid("/other/repo")
    store.set_title(other, "其他项目")
    store.add_message(other, 1, "user", "别的项目问题")
    store.add_message(other, 1, "assistant", "别的项目回答")
    store.touch(other, "a", os.getpid(), client_vsid=other, client_name="toad")

    spawned: list[str] = []
    prompts_by_backend: dict[str, list[str]] = {"a": [], "b": []}
    model_sets: list[tuple[str, str]] = []

    class _DualBackendClient(_StubBackendClient):
        def __init__(self, name: str, proxy: ProxyAgent) -> None:
            super().__init__()
            self.name = name
            self._proxy = proxy
            self._current_model = f"{name}-default"
            self._n = 0

        def _opts(self) -> list[Any]:
            return [
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    type="select",
                    current_value=self._current_model,
                    options=[
                        SessionConfigSelectOption(value=f"{self.name}-default", name=f"{self.name} Default"),
                        SessionConfigSelectOption(value=f"{self.name}-pro", name=f"{self.name} Pro"),
                    ],
                )
            ]

        async def new_session(self, cwd: str, mcp_servers: Any = None, **kw: Any) -> NewSessionResponse:
            self._n += 1
            return NewSessionResponse(
                session_id=f"{self.name}-s{self._n}",
                modes=SessionModeState(
                    current_mode_id="default",
                    available_modes=[SessionMode(id="default", name="Default")],
                ),
                config_options=self._opts(),
            )

        async def set_config_option(self, config_id: str, session_id: str, value: str | bool) -> Any:
            if config_id == "model" and isinstance(value, str):
                self._current_model = value
                model_sets.append((self.name, value))
            return SetSessionConfigOptionResponse(config_options=self._opts())

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            text = "".join(getattr(b, "text", "") for b in prompt)
            prompts_by_backend[self.name].append(text)
            await self._proxy.forward_update(
                session_id,
                AgentMessageChunk(content=TextContentBlock(text=f"[{self.name}/{self._current_model}] 收到: {text}")),
            )
            return PromptResponse(stop_reason="end_turn")

    class _DualProc(_StubBackendProc):
        def __init__(self, cmd: list[str], proxy: ProxyAgent) -> None:
            name = cmd[0]
            spawned.append(name)
            super().__init__(_DualBackendClient(name, proxy))

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", _DualProc)
    monkeypatch.setattr("acpw.proxy.agent.probe_models", lambda *_a, **_k: asyncio.sleep(0, result=None))

    backends = [Backend("a", ["a"]), Backend("b", ["b"])]
    client_zed = _StubClient()
    agent_zed = ProxyAgent(backends, store, backend_name="a")
    agent_zed.on_connect(client_zed)

    async def run() -> None:
        # Zed 连接时默认在后端 a
        await agent_zed.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_info=Implementation(name="zed", title="Zed", version="0.1"),
        )
        created = await agent_zed.new_session(cwd=cwd)
        zed_vsid = created.session_id
        assert zed_vsid != root

        # 1) /acpw:sync 默认列出当前目录的非空历史会话
        client_zed.updates.clear()
        await agent_zed.prompt(zed_vsid, [TextContentBlock(text="/acpw:sync")])
        list_text = client_zed.updates[-1][1].content.text
        assert root in list_text and "Toad 原会话" in list_text
        assert other not in list_text  # 同目录过滤

        # 2) /acpw:sync all 列出所有目录
        client_zed.updates.clear()
        await agent_zed.prompt(zed_vsid, [TextContentBlock(text="/acpw:sync all")])
        all_text = client_zed.updates[-1][1].content.text
        assert root in all_text and other in all_text

        # 3) 执行 /acpw:sync root：绑定别名、自动切到后端 b + 模型 b-pro + 代理 YOLO，回显最近 5 条消息
        client_zed.updates.clear()
        await agent_zed.prompt(zed_vsid, [TextContentBlock(text=f"/acpw:sync {root}")])
        assert store.resolve_vsid(zed_vsid) == root
        assert store.is_alias(zed_vsid)
        assert agent_zed._name == "b"
        assert ("b", "b-pro") in model_sets
        # 客户端收到全部通知且 session_id 仍为 Zed 认识的 zed_vsid
        assert all(sid == zed_vsid for sid, _ in client_zed.updates)
        assert any(isinstance(u, ConfigOptionUpdate) for _, u in client_zed.updates)
        assert any(
            isinstance(u, CurrentModeUpdate) and u.current_mode_id == YOLO_MODE_ID
            for _, u in client_zed.updates
        )
        assert any(isinstance(u, SessionInfoUpdate) and u.title == "Toad 原会话" for _, u in client_zed.updates)
        notice = [u.content.text for _, u in client_zed.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "会话已同步" in notice and root in notice and "b/b-pro" in notice
        # 共 6 条消息，回显最近 5 条（不含第 1 条 用户消息1，含 助手回复1..助手回复3）
        assert "最近 5 条消息" in notice
        assert "用户消息1" not in notice
        assert "助手回复1" in notice and "助手回复3" in notice
        # /acpw:sync 零空转 LLM 往返，交接历史延迟搭便车到下一条真实用户消息
        assert prompts_by_backend["b"] == []

        # 4) 在 Zed (zed_vsid) 继续对话：单次请求携带交接历史与新消息，消息落库到 root，回复仍发给 zed_vsid
        client_zed.updates.clear()
        resp = await agent_zed.prompt(zed_vsid, [TextContentBlock(text="Zed 续聊消息")])
        assert resp.stop_reason == "end_turn"
        assert len(prompts_by_backend["b"]) == 1
        assert "用户消息3" in prompts_by_backend["b"][0] and prompts_by_backend["b"][0].endswith("Zed 续聊消息")
        assert store.last_turn(root) == 4
        assert store.history(root)[-2] == ("user", "Zed 续聊消息")
        last_reply = store.history(root)[-1][1]
        assert last_reply.startswith("[b/b-pro] 收到: ") and last_reply.endswith("Zed 续聊消息")
        # /acpw:sync 不会在 session/list 中暴露重复别名
        listed = await agent_zed.list_sessions()
        listed_ids = [s.session_id for s in listed.sessions]
        assert root in listed_ids and zed_vsid not in listed_ids

        # 5) 另一端（外部进程）直接向 root 推进第 5 轮，Zed 窗口不重开直接再发消息时应自动重建后端上下文
        store.add_message(root, 5, "user", "Toad 切回追加")
        store.add_message(root, 5, "assistant", "Toad 回复")
        store.record_turn(root, 5, "end_turn")
        before_b_prompts = len(prompts_by_backend["b"])
        await agent_zed.prompt(zed_vsid, [TextContentBlock(text="Zed 第6轮")])
        new_b_prompts = prompts_by_backend["b"][before_b_prompts:]
        assert any("Toad 切回追加" in p for p in new_b_prompts)
        assert store.last_turn(root) == 6

        # 6) 已有对话的规范会话禁止 /acpw:sync 覆盖；但第三端空会话可链式同步到 zed_vsid（别名）
        third = await agent_zed.new_session(cwd=cwd)
        third_vsid = third.session_id
        # 确认 claim_vsid 不撞别名
        assert third_vsid != zed_vsid and third_vsid != root
        await agent_zed.prompt(third_vsid, [TextContentBlock(text=f"/acpw:sync {zed_vsid}")])
        assert store.resolve_vsid(third_vsid) == root
        eps = {ep.vsid: ep for ep in store.session_endpoints(root)}
        assert eps[zed_vsid].parent_vsid == root
        assert eps[third_vsid].parent_vsid == zed_vsid

        # 7) 重开 Zed 别名会话（load_session(zed_vsid)）：用 zed_vsid 回放 root 的全部最新历史
        client_zed.updates.clear()
        await agent_zed.load_session(cwd=cwd, session_id=zed_vsid)
        replayed_users = [
            u.content.text for sid, u in client_zed.updates if sid == zed_vsid and isinstance(u, UserMessageChunk)
        ]
        assert "Zed 续聊消息" in replayed_users and "Zed 第6轮" in replayed_users

        # 8) delete_session 删除别名 zed_vsid：只解除绑定、将子别名 third_vsid 重挂到 root，不删 root 本体及历史！
        await agent_zed.delete_session(zed_vsid)
        assert not store.is_alias(zed_vsid)
        assert store.session_exists(root)
        assert store.last_turn(root) == 6
        eps_after = {ep.vsid: ep for ep in store.session_endpoints(root)}
        assert zed_vsid not in eps_after
        assert eps_after[third_vsid].parent_vsid == root

        # 9) 已有消息的规范会话拒绝直接被 /acpw:sync 覆盖
        client_zed.updates.clear()
        # 创建一个已有消息的普通会话
        non_empty = await agent_zed.new_session(cwd=cwd)
        await agent_zed.prompt(non_empty.session_id, [TextContentBlock(text="普通对话")])
        client_zed.updates.clear()
        await agent_zed.prompt(non_empty.session_id, [TextContentBlock(text=f"/acpw:sync {root}")])
        assert "已有对话记录" in client_zed.updates[-1][1].content.text
        assert not store.is_alias(non_empty.session_id)

        # 10) 自然语言 /acpw:sync 放行给 LLM
        await agent_zed.prompt(non_empty.session_id, [TextContentBlock(text="/acpw:sync 这个命令怎么用？")])
        assert store.history(non_empty.session_id)[-2][1] == "/acpw:sync 这个命令怎么用？"

        await agent_zed.shutdown()

    asyncio.run(run())


def test_stale_model_cache_uses_swr_and_pushes_update_on_change(tmp_path: Path, monkeypatch: Any) -> None:
    """已有过期缓存时 new_session 立即用旧缓存返回，后台异步刷新并在目录变更时推送 ConfigOptionUpdate。"""
    import acpw.proxy.agent as agent_mod

    store = Store(tmp_path / "acpw.db")
    stale_ts = time.time() - 3600
    store.set_setting(
        "models:b",
        json.dumps(
            {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}], "ts": stale_ts}
        ),
    )

    gate = asyncio.Event()
    probed: list[str] = []

    async def slow_probe(backend: Backend, cwd: str, timeout: float = 20.0) -> dict[str, Any]:
        probed.append(backend.name)
        await gate.wait()
        return {
            "option_id": "model",
            "current": "b1",
            "options": [{"value": "b1", "name": "B1"}, {"value": "b2", "name": "B2"}],
        }

    monkeypatch.setattr(agent_mod, "probe_models", slow_probe)

    async def run() -> None:
        agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

        # 即使 slow_probe 卡在 gate 上，new_session 也必须立即返回，且带上旧缓存的模型列表
        created = await asyncio.wait_for(agent.new_session(cwd=str(tmp_path)), timeout=1.0)
        model_opt = next(o for o in (created.config_options or []) if getattr(o, "category", None) == "model")
        assert [o.value for o in model_opt.options] == ["a/m1", "a/m2", "b/b1"]
        assert store.cached_models("b") is None

        # 放行后台探测，等待刷新完成并推送新的 ConfigOptionUpdate
        gate.set()
        assert agent._probe_task is not None
        await agent._probe_task
        assert probed == ["b"]
        assert store.cached_models("b") is not None

        cfg_updates = [
            u for sid, u in client.updates if sid == created.session_id and isinstance(u, ConfigOptionUpdate)
        ]
        assert len(cfg_updates) == 1
        refreshed_model = next(
            o for o in (cfg_updates[0].config_options or []) if getattr(o, "category", None) == "model"
        )
        assert [o.value for o in refreshed_model.options] == ["a/m1", "a/m2", "b/b1", "b/b2"]

        await agent.shutdown()

    asyncio.run(run())


def test_stale_model_cache_swr_skips_update_when_unchanged(tmp_path: Path, monkeypatch: Any) -> None:
    """后台刷新结果与旧缓存相同时，不重复推送 ConfigOptionUpdate。"""
    import acpw.proxy.agent as agent_mod

    store = Store(tmp_path / "acpw.db")
    stale_ts = time.time() - 3600
    store.set_setting(
        "models:b",
        json.dumps(
            {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}], "ts": stale_ts}
        ),
    )

    async def same_probe(backend: Backend, cwd: str, timeout: float = 20.0) -> dict[str, Any]:
        return {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}]}

    monkeypatch.setattr(agent_mod, "probe_models", same_probe)

    async def run() -> None:
        agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)
        backend_client = _StubBackendClient()
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        assert agent._probe_task is not None
        await agent._probe_task
        assert store.cached_models("b") is not None
        cfg_updates = [
            u for sid, u in client.updates if sid == created.session_id and isinstance(u, ConfigOptionUpdate)
        ]
        assert cfg_updates == []
        await agent.shutdown()

    asyncio.run(run())


def test_busy_prompt_and_switch_use_non_auth_error_code(tmp_path: Path) -> None:
    """代理内部 busy 拒绝必须使用 -32001，绝不冒用 ACP 的 AuthRequired (-32000)。"""
    store = Store(tmp_path / "acpw.db")
    store.cache_models("b", {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}]})

    async def run() -> None:
        agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store, backend_name="a")
        agent.on_connect(_StubClient())
        agent._backend = _StubBackendProc(_StubBackendClient())  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        sess = agent._get_session(created.session_id)
        sess.busy = True
        try:
            with pytest.raises(RequestError) as prompt_exc:
                await agent.prompt(created.session_id, [TextContentBlock(text="still busy")])
            assert prompt_exc.value.code == -32001

            with pytest.raises(RequestError) as switch_exc:
                await agent.set_config_option("model", created.session_id, "b/b1")
            assert switch_exc.value.code == -32001
        finally:
            sess.busy = False
            await agent.shutdown()

    asyncio.run(run())


def test_prompt_rpc_error_rolls_back_dangling_user_message(tmp_path: Path) -> None:
    """后端直接以 RPC 错误（如 401 AuthRequired）拒收且无回复时，回滚刚落库的悬空用户消息。"""
    store = Store(tmp_path / "acpw.db")

    class _AuthFailBackend(_StubBackendClient):
        def __init__(self, agent_ref: list[ProxyAgent]) -> None:
            super().__init__()
            self.agent_ref = agent_ref
            self.emit_partial = False

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            if self.emit_partial:
                await self.agent_ref[0].forward_update(
                    session_id, AgentMessageChunk(content=TextContentBlock(text="partial"))
                )
            raise RequestError(-32000, "provider authentication required")

    async def run() -> None:
        holder: list[ProxyAgent] = []
        agent = ProxyAgent([Backend("a", ["echo"])], store, backend_name="a")
        holder.append(agent)
        agent.on_connect(_StubClient())
        backend_client = _AuthFailBackend(holder)
        agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        with pytest.raises(RequestError) as exc:
            await agent.prompt(vsid, [TextContentBlock(text="first attempt")])
        assert exc.value.code == -32000
        # 无任何 assistant 输出时回滚用户消息与 turn 编号，不留悬空记录
        assert store.history(vsid) == []
        assert agent._get_session(vsid).turn == 0

        # 若已产生部分 assistant 回复才抛错，则保留双方记录不丢数据
        backend_client.emit_partial = True
        with pytest.raises(RequestError):
            await agent.prompt(vsid, [TextContentBlock(text="second attempt")])
        assert store.history(vsid) == [("user", "second attempt"), ("assistant", "partial")]
        await agent.shutdown()

    asyncio.run(run())


def test_thought_level_normalization_and_cross_backend_fallback(tmp_path: Path) -> None:
    """按 category=='thought_level' 统一对外 ID、动态回译后端真实 ID，并对跨后端不兼容档位静默刷新。"""
    store = Store(tmp_path / "acpw.db")

    class _ThoughtBackend(_StubBackendClient):
        def __init__(self, tl_id: str | None, tl_values: list[str] | None) -> None:
            super().__init__()
            self.tl_id = tl_id
            self.tl_values = tl_values or []
            self.tl_current = self.tl_values[0] if self.tl_values else None

        def _config_options(self, current_model: str | None = None) -> list[Any]:
            opts = super()._config_options(current_model)
            if self.tl_id is not None and self.tl_values:
                opts.append(
                    SessionConfigOptionSelect(
                        id=self.tl_id,
                        name="Reasoning Effort",
                        category="thought_level",
                        type="select",
                        current_value=self.tl_current or self.tl_values[0],
                        options=[SessionConfigSelectOption(value=v, name=v.title()) for v in self.tl_values],
                    )
                )
            return opts

        async def set_config_option(
            self, config_id: str, session_id: str, value: str | bool
        ) -> SetSessionConfigOptionResponse:
            self.config_calls.append((config_id, session_id, value))
            if self.tl_id is not None and config_id == self.tl_id and isinstance(value, str):
                self.tl_current = value
                return SetSessionConfigOptionResponse(config_options=self._config_options())
            return await super().set_config_option(config_id, session_id, value)

    async def run() -> None:
        # 1. opencode 风格（原生 id="effort", category="thought_level"）对外统一暴露为 id="thought_level"
        agent = ProxyAgent([Backend("a", ["echo"])], store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)
        opencode_like = _ThoughtBackend("effort", ["low", "high", "max"])
        agent._backend = _StubBackendProc(opencode_like)  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        tl_opt = next(o for o in (created.config_options or []) if getattr(o, "category", None) == "thought_level")
        assert tl_opt.id == "thought_level"

        # 前端按统一 id="thought_level" 设置，acpw 动态回译成后端原生 id="effort"
        resp = await agent.set_config_option("thought_level", vsid, "max")
        assert opencode_like.config_calls[-1] == ("effort", "b-1", "max")
        tl_after = next(o for o in (resp.config_options or []) if getattr(o, "category", None) == "thought_level")
        assert tl_after.id == "thought_level"
        assert tl_after.current_value == "max"

        # 2. 切到 agy 风格（原生 id="thought_level", 仅支持 low/high）后收到旧弹窗发来的 effort
        agy_like = _ThoughtBackend("thought_level", ["low", "high"])
        agent._backend = _StubBackendProc(agy_like)  # type: ignore[assignment]
        sess = agent._get_session(vsid)
        sess.native_config_options = agy_like._config_options()

        # 合法值自动回译为 thought_level 转发给 agy
        resp2 = await agent.set_config_option("effort", vsid, "high")
        assert agy_like.config_calls[-1] == ("thought_level", "b-1", "high")
        assert any(getattr(o, "id", None) == "thought_level" for o in (resp2.config_options or []))

        # 不存在的旧档位（max）不转发给必报错的后端，而是直接返回最新选项刷新前端
        prev_len = len(agy_like.config_calls)
        resp3 = await agent.set_config_option("effort", vsid, "max")
        assert len(agy_like.config_calls) == prev_len
        tl_opt3 = next(o for o in (resp3.config_options or []) if getattr(o, "category", None) == "thought_level")
        assert [o.value for o in tl_opt3.options] == ["low", "high"]

        # 3. 切到无 thought_level 选项的后端（如 qoder）：静默刷新，不向后端发必错请求
        qoder_like = _ThoughtBackend(None, None)
        agent._backend = _StubBackendProc(qoder_like)  # type: ignore[assignment]
        sess.native_config_options = qoder_like._config_options()
        resp4 = await agent.set_config_option("thought_level", vsid, "high")
        assert qoder_like.config_calls == []
        assert not any(getattr(o, "category", None) == "thought_level" for o in (resp4.config_options or []))

        await agent.shutdown()

    asyncio.run(run())


def test_acpw_usage_command_shows_session_and_backend_quota(tmp_path: Path) -> None:
    """/acpw:usage 显示当前会话上下文用量，并按目标后端的 proxy/env 执行 usage_cmd（不入历史）。"""
    from acp.schema import Cost, Usage, UsageUpdate

    script = tmp_path / "quota.py"
    script.write_text(
        "import os, sys\n"
        "print('Gemini\\tWeekly\\t95%')\n"
        "print(f'Env\\t{os.environ.get(\"HTTPS_PROXY\", \"\")}\\t{os.environ.get(\"QUOTA_TAG\", \"\")}')\n"
    )
    fail_script = tmp_path / "quota_fail.py"
    fail_script.write_text("import sys; sys.stderr.write('quota api error\\n'); sys.exit(2)\n")

    class _UsageBackend:
        def __init__(self, agent_ref: ProxyAgent) -> None:
            self.agent_ref = agent_ref

        async def new_session(self, **_kw: Any) -> Any:
            return NewSessionResponse(session_id="b-1")

        async def prompt(self, session_id: str, prompt: list[Any], **_kw: Any) -> Any:
            await self.agent_ref.forward_update(
                session_id,
                UsageUpdate(used=51024, size=1000000, cost=Cost(amount=0.12, currency="USD")),
            )
            return PromptResponse(
                stop_reason="end_turn",
                usage=Usage(total_tokens=1234, input_tokens=1000, output_tokens=234),
            )

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        for bname in ("opencode", "agy", "broken"):
            store.cache_models(
                bname, {"option_id": "model", "current": "m1", "options": [{"value": "m1", "name": "M1"}]}
            )
        backends = [
            Backend("opencode", ["echo"]),
            Backend(
                "agy",
                ["echo"],
                proxy="http://127.0.0.1:7890",
                env={"QUOTA_TAG": "yes"},
                usage_cmd=shlex.join([sys.executable, str(script)]),
            ),
            Backend("broken", ["echo"], usage_cmd=shlex.join([sys.executable, str(fail_script)])),
        ]
        agent = ProxyAgent(backends, store, backend_name="opencode")
        client = _StubClient()
        agent.on_connect(client)
        agent._backend = _StubBackendProc(_UsageBackend(agent))  # type: ignore[assignment]

        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 跑一轮普通对话触发 UsageUpdate 与 PromptResponse.usage 记录
        await agent.prompt(vsid, [TextContentBlock(text="hello")])
        assert store.last_turn(vsid) == 1

        # 1. 在无 usage_cmd 的 opencode 上执行 /acpw:usage：显示上下文占用 + 未配置提示 + 已配置后端指引
        client.updates.clear()
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:usage")])
        assert resp.stop_reason == "end_turn"
        assert store.last_turn(vsid) == 1  # 本地命令不入历史
        msg1 = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "51,024 / 1,000,000" in msg1
        assert "0.12 USD" in msg1
        assert "1,234" in msg1
        assert "未配置用量查询命令" in msg1
        assert "/acpw:usage agy" in msg1

        # 2. 不切后端直接查 /acpw:usage agy：自动继承 agy 的 proxy 与 env，并对齐 TSV 输出
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:usage agy")])
        msg2 = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "### agy" in msg2
        assert "Gemini  Weekly                 95%" in msg2
        assert "Env     http://127.0.0.1:7890  yes" in msg2

        # 3. /acpw:usage all 并发查询全部已配置后端，失败项展示错误且不影响成功项
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:usage all")])
        msg3 = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "### agy" in msg3 and "95%" in msg3
        assert "### broken" in msg3 and "quota api error" in msg3

        # 4. 未知后端提示可用列表
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:usage ghost")])
        msg4 = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "未找到后端" in msg4

        await agent.shutdown()

    asyncio.run(run())


def test_acpw_export_command_and_backend_pid_injection(tmp_path: Path, monkeypatch: Any) -> None:
    """/acpw:export 导出当前会话（不入历史），BackendProcess 启动时注入 ACPW_PID 与 ACPW_HOME。"""
    import json
    import os

    from acpw.proxy.backend import BackendProcess

    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    backend_client = _StubBackendClient()

    class _ReplyBackendClient(_StubBackendClient):
        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            await agent.forward_update(
                session_id,
                AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text="收到回复")),
            )
            return PromptResponse(stop_reason="end_turn")

    backend_client = _ReplyBackendClient()

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    agent = ProxyAgent([Backend("a", ["a"])], store, backend_name="a")
    agent.on_connect(client)
    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda _cmd, _proxy: _Proc(backend_client))

    # 验证真实 BackendProcess.start 会向 spawn_agent_process 注入 ACPW_PID 和 ACPW_HOME
    captured_env: dict[str, str] = {}

    class _FakeSpawnCtx:
        async def __aenter__(self) -> tuple[Any, Any]:
            class _FakeConn:
                async def initialize(self, **_kw: Any) -> InitializeResponse:
                    return InitializeResponse(protocol_version=PROTOCOL_VERSION)

            class _FakeProc:
                returncode = None

            return _FakeConn(), _FakeProc()

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    def fake_spawn(_factory: Any, *_cmd: str, env: dict[str, str], **_kw: Any) -> _FakeSpawnCtx:
        captured_env.update(env)
        return _FakeSpawnCtx()

    monkeypatch.setattr("acpw.proxy.backend.spawn_agent_process", fake_spawn)

    async def run() -> None:
        bp = BackendProcess(["echo"], agent)
        await bp.start({"protocol_version": PROTOCOL_VERSION})
        await bp.stop()
        assert captured_env["ACPW_PID"] == str(os.getpid())
        assert captured_env["ACPW_HOME"] == str(tmp_path)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 1. 空会话导出给出友好提示
        client.updates.clear()
        resp = await agent.prompt(vsid, [TextContentBlock(text="/acpw:export")])
        assert resp.stop_reason == "end_turn"
        msg_empty = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "暂无可导出" in msg_empty

        # 2. 跑一轮真实对话，再导出完整 Markdown 与 --user-only JSON
        await agent.prompt(vsid, [TextContentBlock(text="帮我记住这条规则")])
        assert store.last_turn(vsid) == 1

        md_out = tmp_path / "chat.md"
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text=f"/acpw:export {md_out.name}")])
        assert store.last_turn(vsid) == 1  # 本地命令不入历史
        notice = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert str(md_out) in notice
        assert md_out.is_file()
        md_text = md_out.read_text(encoding="utf-8")
        assert "帮我记住这条规则" in md_text and "收到回复" in md_text

        json_out = tmp_path / "user.json"
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text=f"/acpw:export --user-only --json {json_out}")])
        data = json.loads(json_out.read_text(encoding="utf-8"))
        assert len(data["sessions"]) == 1
        assert [m["role"] for m in data["sessions"][0]["messages"]] == ["user"]
        assert data["sessions"][0]["messages"][0]["text"] == "帮我记住这条规则"

        # 3. 未知 flag 给出用法提示
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:export --bogus")])
        err_msg = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "未知选项" in err_msg

        # 4. 自然语言提问不误拦截，正常放行给后端
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:export 这个命令是怎么实现的？")])
        assert store.last_turn(vsid) == 2

        await agent.shutdown()

    asyncio.run(run())


def test_load_and_resume_session_rebuilds_on_mcp_changes(tmp_path: Path, monkeypatch: Any) -> None:
    """活跃会话在 load_session / resume_session 时动态增/改/删 MCP 须触发重建或重启后端进程。"""
    from acp.schema import SessionCloseCapabilities

    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    spawn_count = 0
    closed_bsids: list[str] = []
    all_new_sessions: list[tuple[int, dict[str, Any]]] = []
    all_prompts: list[tuple[int, str, str]] = []

    class _TrackingBackendClient(_StubBackendClient):
        def __init__(self, gen: int) -> None:
            super().__init__()
            self.gen = gen

        async def new_session(self, **kw: Any) -> NewSessionResponse:
            resp = await super().new_session(**kw)
            all_new_sessions.append((self.gen, kw))
            return resp

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            text = "".join(getattr(b, "text", "") for b in prompt)
            all_prompts.append((self.gen, session_id, text))
            await agent.forward_update(
                session_id,
                AgentMessageChunk(session_update="agent_message_chunk", content=TextContentBlock(text="ok")),
            )
            return PromptResponse(stop_reason="end_turn")

        async def close_session(self, session_id: str, **kw: Any) -> None:
            closed_bsids.append(session_id)

    class _Proc(_StubBackendProc):
        def __init__(self, gen: int) -> None:
            super().__init__(_TrackingBackendClient(gen))
            self.gen = gen

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(
                    load_session=True,
                    session_capabilities=SessionCapabilities(close=SessionCloseCapabilities()),
                ),
            )
            return self.init_response

    def make_proc(_cmd: list[str], _proxy: Any) -> _Proc:
        nonlocal spawn_count
        spawn_count += 1
        return _Proc(spawn_count)

    agent = ProxyAgent([Backend("opencode", ["opencode", "acp"])], store, backend_name="opencode")
    agent.on_connect(client)
    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", make_proc)

    s1 = HttpMcpServer(name="octop-files", url="http://127.0.0.1:8084/mcp/files", headers=[])
    s2 = HttpMcpServer(name="dbx", url="http://127.0.0.1:8084/mcp/dbx", headers=[])
    s2_v2 = HttpMcpServer(name="dbx", url="http://127.0.0.1:8084/mcp/dbx-v2", headers=[])

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[s1])
        vsid = created.session_id
        assert spawn_count == 1
        assert len(all_new_sessions) == 1
        assert [m.name for m in all_new_sessions[-1][1]["mcp_servers"]] == ["octop-files"]

        await agent.prompt(vsid, [TextContentBlock(text="第一轮问题")])
        assert store.last_turn(vsid) == 1

        # 1. load_session 传入等价 MCP（含 None / 同项）→ 短路不重建
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=None)
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1])
        assert spawn_count == 1
        assert len(all_new_sessions) == 1

        # 2. load_session 新增 dbx → 同进程重建 + 释放旧 bsid（零空转 LLM 往返，handoff 搭便车到下一轮）
        prompt_count_before = len(all_prompts)
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1, s2])
        assert spawn_count == 1
        assert len(all_new_sessions) == 2
        assert [m.name for m in all_new_sessions[-1][1]["mcp_servers"]] == ["octop-files", "dbx"]
        assert closed_bsids == ["b-1"]
        assert len(all_prompts) == prompt_count_before
        await agent.prompt(vsid, [TextContentBlock(text="新增后提问")])
        assert len(all_prompts) == prompt_count_before + 1
        assert all_prompts[-1][1] == "b-2"
        assert "第一轮问题" in all_prompts[-1][2] and all_prompts[-1][2].endswith("新增后提问")

        # 3. 仅顺序变化（[s2, s1]）→ 视为等价，不触发重建
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s2, s1])
        assert spawn_count == 1
        assert len(all_new_sessions) == 2

        # 4. 同名 MCP URL 变更 → 同进程重建，不重启进程
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1, s2_v2])
        assert spawn_count == 1
        assert len(all_new_sessions) == 3
        assert all_new_sessions[-1][1]["mcp_servers"][1].url == "http://127.0.0.1:8084/mcp/dbx-v2"
        assert closed_bsids == ["b-1", "b-2"]

        # 5. 删除 dbx → 重启后端进程清除目录级残留（零空转 LLM 往返），下一条 prompt 在新进程单次合并交接
        prompt_count_before = len(all_prompts)
        await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1])
        assert spawn_count == 2
        assert len(all_new_sessions) == 4
        assert all_new_sessions[-1][0] == 2
        assert [m.name for m in all_new_sessions[-1][1]["mcp_servers"]] == ["octop-files"]
        assert len(all_prompts) == prompt_count_before
        await agent.prompt(vsid, [TextContentBlock(text="删减后提问")])
        assert len(all_prompts) == prompt_count_before + 1
        assert all_prompts[-1][0] == 2
        assert "第一轮问题" in all_prompts[-1][2] and all_prompts[-1][2].endswith("删减后提问")

        # 6. resume_session 新增 MCP 同样触发重建
        await agent.resume_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1, s2])
        assert spawn_count == 2
        assert len(all_new_sessions) == 5
        assert [m.name for m in all_new_sessions[-1][1]["mcp_servers"]] == ["octop-files", "dbx"]

        # 7. 当同进程内有另一会话 busy 时，删除 MCP 仅重建本会话、不重启共享后端进程
        other = await agent.new_session(cwd=str(tmp_path), mcp_servers=[s1])
        agent._sessions[other.session_id].busy = True
        try:
            await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1])
            assert spawn_count == 2
            assert len(all_new_sessions) == 7  # other 的 new_session + vsid 重建
            assert [m.name for m in all_new_sessions[-1][1]["mcp_servers"]] == ["octop-files"]
        finally:
            agent._sessions[other.session_id].busy = False

        await agent.shutdown()

    asyncio.run(run())


def test_piggyback_handoff_preserved_on_rpc_error_and_skipped_during_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跨后端切换零空转 LLM 请求；首轮遇 RPC 报错回滚时保留待交接标记，重发时仍带上历史上下文。"""
    from acp import RequestError

    from acpw.proxy.agent import HANDOFF_FOOTER

    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    store.cache_models("a", {"option_id": "model", "current": "a1", "options": [{"value": "a1", "name": "A1"}]})
    store.cache_models("b", {"option_id": "model", "current": "b1", "options": [{"value": "b1", "name": "B1"}]})

    class _FlakyClient(_StubBackendClient):
        def __init__(self, fail_once: bool = False, **kw: Any) -> None:
            super().__init__(**kw)
            self._fail_once = fail_once

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            if self._fail_once:
                self._fail_once = False
                raise RequestError(-32000, "auth expired")
            return await super().prompt(session_id, prompt, **kw)

    bc_a = _FlakyClient(models=["a1"])
    bc_b = _FlakyClient(fail_once=True, models=["b1"])

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    def fake_proc(cmd: list[str], _proxy: Any) -> _StubBackendProc:
        return _Proc(bc_b if cmd == ["b"] else bc_a)

    agent = ProxyAgent([Backend("a", ["a"]), Backend("b", ["b"])], store, backend_name="a")
    agent.on_connect(client)
    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", fake_proc)

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        vsid = (await agent.new_session(cwd=str(tmp_path))).session_id
        await agent.prompt(vsid, [TextContentBlock(text="origin-turn")])

        # 切换到 b：不应发送任何空转 handoff prompt
        await agent.set_config_option("model", vsid, "b/b1")
        assert bc_b.prompt_calls == []

        # 首次发消息撞 401 回滚：用户消息被回滚，但 pending_handoff 仍保留
        with pytest.raises(RequestError) as exc_info:
            await agent.prompt(vsid, [TextContentBlock(text="retry-me")])
        assert exc_info.value.code == -32000
        assert bc_b.prompt_calls == []

        # 再次发送时仍一次性带上 origin-turn 历史与新消息，且不出现重复的 retry-me
        resp = await agent.prompt(vsid, [TextContentBlock(text="retry-me")])
        assert resp.stop_reason == "end_turn"
        assert len(bc_b.prompt_calls) == 1
        history_part, current_part = bc_b.prompt_calls[0][1].split(HANDOFF_FOOTER, 1)
        assert "用户: origin-turn" in history_part
        assert "retry-me" not in history_part
        assert current_part == "retry-me"

        # 后续轮次不再携带 handoff
        await agent.prompt(vsid, [TextContentBlock(text="next-turn")])
        assert len(bc_b.prompt_calls) == 2
        assert bc_b.prompt_calls[1][1] == "next-turn"
        await agent.shutdown()

    asyncio.run(run())


def test_skip_redundant_model_set_and_restore_thought_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """默认模型一致时跳过冗余 set_config_option；thought_level 按 (会话, 后端) 记忆并在重建/切回时恢复。"""
    from acp.schema import HttpMcpServer

    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    store.cache_models(
        "a",
        {
            "option_id": "model",
            "current": "a1",
            "options": [{"value": "a1", "name": "A1"}, {"value": "a2", "name": "A2"}],
        },
    )
    store.cache_models(
        "b",
        {
            "option_id": "model",
            "current": "b1",
            "options": [{"value": "b1", "name": "B1"}, {"value": "b2", "name": "B2"}],
        },
    )

    class _ThoughtBackendClient(_StubBackendClient):
        def __init__(self, *, models: list[str], tl_id: str, tl_values: list[str]) -> None:
            super().__init__(models=models)
            self._tl_id = tl_id
            self._tl_values = tl_values
            self._cur_model = models[0]
            self._cur_tl = tl_values[0]

        def _opts(self) -> list[Any]:
            return [
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    type="select",
                    current_value=self._cur_model,
                    options=[SessionConfigSelectOption(value=m, name=m.upper()) for m in self.models],
                ),
                SessionConfigOptionSelect(
                    id=self._tl_id,
                    name="Reasoning",
                    category="thought_level",
                    type="select",
                    current_value=self._cur_tl,
                    options=[SessionConfigSelectOption(value=v, name=v.title()) for v in self._tl_values],
                ),
            ]

        async def new_session(self, **kw: Any) -> NewSessionResponse:
            self._seq += 1
            self._cur_model = self.models[0]
            self._cur_tl = self._tl_values[0]
            self.new_session_calls.append(kw)
            return NewSessionResponse(session_id=f"{self._tl_id}-{self._seq}", config_options=self._opts())

        async def set_config_option(
            self, config_id: str, session_id: str, value: str | bool
        ) -> SetSessionConfigOptionResponse:
            self.config_calls.append((config_id, session_id, value))
            if config_id == "model" and isinstance(value, str):
                self._cur_model = value
            elif config_id == self._tl_id and isinstance(value, str):
                self._cur_tl = value
            return SetSessionConfigOptionResponse(config_options=self._opts())

    bc_a = _ThoughtBackendClient(models=["a1", "a2"], tl_id="effort", tl_values=["medium", "high", "max"])
    bc_b = _ThoughtBackendClient(models=["b1", "b2"], tl_id="thought_level", tl_values=["low", "medium", "high"])

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    def fake_proc(cmd: list[str], _proxy: Any) -> _StubBackendProc:
        return _Proc(bc_b if cmd == ["b"] else bc_a)

    agent = ProxyAgent([Backend("a", ["a"]), Backend("b", ["b"])], store, backend_name="a")
    agent.on_connect(client)
    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", fake_proc)

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        vsid = (await agent.new_session(cwd=str(tmp_path))).session_id

        # 1. 在后端 a 上把 thought_level 设为 high（对外统一 ID thought_level，内部翻译为 effort）
        await agent.set_config_option("thought_level", vsid, "high")
        assert store.thought_level(vsid, "a") == "high"
        bc_a.config_calls.clear()

        # 2. MCP 变更触发重建：默认模型仍是 a1 → 跳过冗余 model RPC，仅恢复 effort=high
        s1 = HttpMcpServer(name="dbx", url="http://127.0.0.1:8084/mcp/dbx", headers=[])
        loaded = await agent.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=[s1])
        assert bc_a.config_calls == [("effort", "effort-2", "high")]
        tl_opt = next(o for o in loaded.config_options or [] if getattr(o, "category", None) == "thought_level")
        assert tl_opt.id == "thought_level" and tl_opt.current_value == "high"

        # 3. 切到后端 b 的默认模型 b1：跳过冗余 model RPC；随后把 b 的 thought_level 设为 high
        await agent.set_config_option("model", vsid, "b/b1")
        assert bc_b.config_calls == []
        await agent.set_config_option("thought_level", vsid, "high")
        assert store.thought_level(vsid, "b") == "high"

        # 4. 切回后端 a 的默认模型 a1：跳过冗余 model RPC，并自动恢复 a 之前记住的 effort=high
        bc_a.config_calls.clear()
        sw_back = await agent.set_config_option("model", vsid, "a/a1")
        assert bc_a.config_calls == [("effort", "effort-3", "high")]
        tl_back = next(o for o in sw_back.config_options or [] if getattr(o, "category", None) == "thought_level")
        assert tl_back.current_value == "high"

        await agent.shutdown()

    asyncio.run(run())


def test_handoff_respects_utf8_byte_budget_and_preserves_user_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """交接历史受 UTF-8 字节上限约束且预扣本轮用户消息体积，防止中文长历史顶爆下游字节截断把最新指令切丢。"""
    monkeypatch.setenv("ACPW_HANDOFF_MAX_CHARS", "120000")
    monkeypatch.setenv("ACPW_HANDOFF_MAX_BYTES", "2400")

    db = tmp_path / "acpw.db"
    store = Store(db)
    vsid = store.claim_vsid(str(tmp_path))
    for i in range(1, 25):
        store.add_message(vsid, i, "user", f"第{i}轮中文需求：" + ("测试内容" * 40))
        store.add_message(vsid, i, "assistant", f"第{i}轮回复：" + ("处理结果" * 40))
    store.close()

    client = _StubClient()
    bc = _StubBackendClient()

    class _Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(protocol_version=PROTOCOL_VERSION)
            return self.init_response

    agent = ProxyAgent([Backend("a", ["a"])], Store(db))
    agent.on_connect(client)
    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda _c, _p: _Proc(bc))

    async def run() -> None:
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        await agent.load_session(cwd=str(tmp_path), session_id=vsid)

        # 1) 全量历史 > 2400 字节：裁剪后总文本（交接前缀 + 最新用户消息）<= 2400 字节，且完整保留最新指令与边界
        user_msg = "帮我更新一下fmdev中的dbx"
        await agent.prompt(vsid, [TextContentBlock(text=user_msg)])
        sent = bc.prompt_calls[-1][1]
        assert len(sent.encode("utf-8")) <= 2400
        assert "\ufffd" not in sent
        assert HANDOFF_FOOTER in sent
        history_part, current_part = sent.split(HANDOFF_FOOTER, 1)
        assert current_part == user_msg
        assert "第1轮中文需求" in history_part
        assert "第10轮中文需求" not in history_part
        assert "第24轮回复" in history_part

        # 2) 压缩摘要 + 尾部对话同样遵守字节预算；且当用户消息本身接近上限时自动放弃注入以免超限
        agent._store.apply_compaction(vsid, "c1", status="completed", summary="阶段摘要：" + ("核心结论" * 40))
        sess = agent._get_session(vsid)
        sess.pending_handoff = True
        huge_msg = "x" * 2350
        await agent.prompt(vsid, [TextContentBlock(text=huge_msg)])
        assert bc.prompt_calls[-1][1] == huge_msg

        sess.pending_handoff = True
        normal_msg = "继续下一步"
        await agent.prompt(vsid, [TextContentBlock(text=normal_msg)])
        sent_comp = bc.prompt_calls[-1][1]
        assert len(sent_comp.encode("utf-8")) <= 2400
        assert "【历史压缩摘要】" in sent_comp
        assert sent_comp.endswith(f"{HANDOFF_FOOTER}{normal_msg}")
        await agent.shutdown()

    asyncio.run(run())


def test_reconnect_resumes_persisted_backend_session_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同后端冷重连优先按库内 bsid 调 resume_session 零交接接回；MCP 集合变化/跨后端推进/resume 失败时自动退回重建。"""
    from acp.schema import McpServerStdio, SessionCapabilities, SessionResumeCapabilities

    db = tmp_path / "acpw.db"
    init_with_resume = InitializeResponse(
        protocol_version=PROTOCOL_VERSION,
        agent_capabilities=AgentCapabilities(
            load_session=True,
            session_capabilities=SessionCapabilities(resume=SessionResumeCapabilities()),
        ),
    )

    class _ResumeClient(_StubBackendClient):
        def __init__(self, *, models: list[str] | None = None, fail_resume: bool = False) -> None:
            super().__init__(models=models)
            self.resume_calls: list[dict[str, Any]] = []
            self.fail_resume = fail_resume

        async def resume_session(self, **kw: Any) -> ResumeSessionResponse:
            self.resume_calls.append(kw)
            if self.fail_resume:
                raise RequestError(-32602, "Invalid session ID")
            return ResumeSessionResponse(
                modes=self.modes.model_copy(deep=True) if self.modes is not None else None,
                config_options=self._config_options(),
            )

    def make_agent(bc_map: dict[str, _ResumeClient], default_backend: str = "a") -> ProxyAgent:
        class _Proc(_StubBackendProc):
            async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
                self.init_response = init_with_resume
                return init_with_resume

        monkeypatch.setattr(
            "acpw.proxy.agent.BackendProcess",
            lambda cmd, _p: _Proc(bc_map[cmd[0]]),
        )
        ag = ProxyAgent([Backend("a", ["a"]), Backend("b", ["b"])], Store(db), backend_name=default_backend)
        ag.on_connect(_StubClient())
        return ag

    mcp_tok_1 = [McpServerStdio(name="codeg-mcp", command="codeg-mcp", args=["--token", "t1"], env=[])]
    mcp_tok_2 = [McpServerStdio(name="codeg-mcp", command="codeg-mcp", args=["--token", "t2"], env=[])]
    mcp_added = [*mcp_tok_2, McpServerStdio(name="dbx", command="dbx", args=[], env=[])]

    async def run() -> None:
        # 1. 进程 1：创建会话并完成第 1 轮，落盘 bsid=b-1
        bc1 = _ResumeClient(models=["a1"])
        ag1 = make_agent({"a": bc1, "b": _ResumeClient(models=["b1"])})
        await ag1.initialize(protocol_version=PROTOCOL_VERSION)
        vsid = (await ag1.new_session(cwd=str(tmp_path), mcp_servers=mcp_tok_1)).session_id
        await ag1.prompt(vsid, [TextContentBlock(text="turn-1")])
        await ag1.shutdown()

        # 2. 进程 2（模拟闲置断开重连，codeg-mcp 换了新 token）：直接 resume b-1，不新建会话也不注 handoff
        bc2 = _ResumeClient(models=["a1"])
        ag2 = make_agent({"a": bc2, "b": _ResumeClient(models=["b1"])})
        await ag2.initialize(protocol_version=PROTOCOL_VERSION)
        await ag2.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=mcp_tok_2)
        assert bc2.new_session_calls == []
        assert len(bc2.resume_calls) == 1
        assert bc2.resume_calls[0]["session_id"] == "b-1"
        assert bc2.resume_calls[0]["mcp_servers"][0].args == ["--token", "t2"]
        await ag2.prompt(vsid, [TextContentBlock(text="turn-2")])
        assert bc2.prompt_calls == [("b-1", "turn-2")]
        await ag2.shutdown()

        # 3. 进程 3：重连时 MCP 新增了 dbx → 不复用 b-1，走重建 + 搭便车 handoff
        bc3 = _ResumeClient(models=["a1"])
        ag3 = make_agent({"a": bc3, "b": _ResumeClient(models=["b1"])})
        await ag3.initialize(protocol_version=PROTOCOL_VERSION)
        await ag3.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=mcp_added)
        assert bc3.resume_calls == []
        assert len(bc3.new_session_calls) == 1
        await ag3.prompt(vsid, [TextContentBlock(text="turn-3")])
        assert HANDOFF_HEADER in bc3.prompt_calls[-1][1]
        assert bc3.prompt_calls[-1][1].endswith(f"{HANDOFF_FOOTER}turn-3")
        await ag3.shutdown()

        # 4. 进程 4：后端 resume_session 报错（如会话缓存丢失）→ 清失效映射并自动退回 new_session + handoff
        bc4 = _ResumeClient(models=["a1"], fail_resume=True)
        ag4 = make_agent({"a": bc4, "b": _ResumeClient(models=["b1"])})
        await ag4.initialize(protocol_version=PROTOCOL_VERSION)
        await ag4.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=mcp_added)
        assert len(bc4.resume_calls) == 1
        assert len(bc4.new_session_calls) == 1
        await ag4.prompt(vsid, [TextContentBlock(text="turn-4")])
        assert HANDOFF_HEADER in bc4.prompt_calls[-1][1]
        await ag4.shutdown()

        # 5. 进程 5：切去后端 b 推进了一轮后，记录停在 b；delete_session 后清理 backend_sessions
        bc5_a = _ResumeClient(models=["a1"])
        bc5_b = _ResumeClient(models=["b1"])
        ag5 = make_agent({"a": bc5_a, "b": bc5_b})
        await ag5.initialize(protocol_version=PROTOCOL_VERSION)
        await ag5.load_session(cwd=str(tmp_path), session_id=vsid, mcp_servers=mcp_added)
        await ag5.set_config_option("model", vsid, "b/b1")
        await ag5.prompt(vsid, [TextContentBlock(text="turn-5-on-b")])
        assert ag5._store.backend_session(vsid, "b") is not None
        await ag5.delete_session(vsid)
        assert ag5._store.backend_session(vsid, "a") is None
        assert ag5._store.backend_session(vsid, "b") is None
        await ag5.shutdown()

    asyncio.run(run())


def test_new_session_does_not_block_on_other_backend_probe(tmp_path: Path, monkeypatch: Any) -> None:
    """冷启动探测其它后端模型目录是后台任务，session/new 必须立即返回。"""
    import acpw.proxy.agent as agent_mod

    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"]), Backend("b", ["echo"])], store, backend_name="a")
    agent.on_connect(_StubClient())
    started = asyncio.Event()

    async def slow_probe(backend: Backend, cwd: str, timeout: float = 20.0) -> dict[str, Any]:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(agent_mod, "probe_models", slow_probe)

    async def run() -> None:
        agent._backend = _StubBackendProc(_StubBackendClient())  # type: ignore[assignment]
        t0 = time.monotonic()
        created = await agent.new_session(cwd=str(tmp_path))
        elapsed = time.monotonic() - t0
        assert created.session_id
        assert elapsed < 1.0
        await asyncio.wait_for(started.wait(), timeout=2)
        await agent.shutdown()

    asyncio.run(run())


def test_stream_ids_scoped_per_backend_session_preventing_rebuild_collision(tmp_path: Path) -> None:
    """后端会话重建后再次发出相同的局部 messageId（如 agy 的 step-56）或 toolCallId，不得与上一代撞号。"""
    from acp.schema import AgentThoughtChunk, PermissionOption, ToolCallProgress, ToolCallUpdate

    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("agy", ["echo"])], store, backend_name="agy")
    client = _StubClient()
    agent.on_connect(client)
    perm_options = [PermissionOption(option_id="allow", name="Allow", kind="allow_once")]

    async def run() -> None:
        agent._backend = _StubBackendProc(_StubBackendClient())  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        sess = agent._get_session(vsid)
        assert sess.bsid is not None
        first_bsid = sess.bsid

        # 第一代后端会话：同一次回复里的 thought + 多段 message 共享同一带前缀的 messageId；
        # tool_call / tool_call_update / request_permission 共享同一带前缀的 toolCallId；无 messageId 保持 None。
        client.updates.clear()
        await agent.forward_update(
            first_bsid,
            AgentThoughtChunk(message_id="step-56", content=TextContentBlock(text="think-1")),
        )
        await agent.forward_update(
            first_bsid,
            AgentMessageChunk(message_id="step-56", content=TextContentBlock(text="part-a")),
        )
        await agent.forward_update(
            first_bsid,
            AgentMessageChunk(message_id="step-56", content=TextContentBlock(text="part-b")),
        )
        await agent.forward_update(
            first_bsid,
            AgentMessageChunk(content=TextContentBlock(text="anon")),
        )
        await agent.forward_update(first_bsid, ToolCallStart(tool_call_id="c1", title="run"))
        await agent.forward_permission(vsid, ToolCallUpdate(tool_call_id="c1"), perm_options)
        await agent.forward_update(first_bsid, ToolCallProgress(tool_call_id="c1", status="completed"))

        gen1_events = [u for _, u in client.updates if not isinstance(u, AvailableCommandsUpdate)]
        gen1_thought = gen1_events[0]
        gen1_msg_a = gen1_events[1]
        gen1_msg_b = gen1_events[2]
        gen1_anon = gen1_events[3]
        gen1_tc_start = gen1_events[4]
        gen1_tc_prog = gen1_events[5]
        gen1_perm_tc = client.permission_calls[0][1]

        assert gen1_thought.message_id == gen1_msg_a.message_id == gen1_msg_b.message_id
        assert gen1_msg_a.message_id.endswith(":step-56")
        assert gen1_anon.message_id is None
        assert gen1_tc_start.tool_call_id == gen1_tc_prog.tool_call_id == gen1_perm_tc.tool_call_id
        assert gen1_tc_start.tool_call_id.endswith(":c1")

        # 第二代后端会话（模拟同一虚拟会话下重建 agy 原生会话，序号从头数又数到 step-56 与 c1）
        client.updates.clear()
        second_bsid = f"{first_bsid}-rebuilt"
        agent._bind(sess, second_bsid)
        await agent.forward_update(
            second_bsid,
            AgentMessageChunk(message_id="step-56", content=TextContentBlock(text="gen2-reply")),
        )
        await agent.forward_update(second_bsid, ToolCallStart(tool_call_id="c1", title="run-2"))

        gen2_events = [u for _, u in client.updates if not isinstance(u, AvailableCommandsUpdate)]
        gen2_msg = gen2_events[0]
        gen2_tc = gen2_events[1]
        assert gen2_msg.message_id.endswith(":step-56")
        assert gen2_msg.message_id != gen1_msg_a.message_id
        assert gen2_tc.tool_call_id.endswith(":c1")
        assert gen2_tc.tool_call_id != gen1_tc_start.tool_call_id

        await agent.shutdown()

    asyncio.run(run())


def test_reload_command_restarts_backend_reloads_config_and_hands_off(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """/acpw:reload 原地重启后端、重读配置、刷新目录并标记 handoff，异常配置不杀现有会话。"""
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    spawn_cmds: list[list[str]] = []
    prompt_calls: list[str] = []
    probe_calls: list[str] = []
    cfg_state: list[Backend] | Exception = [
        Backend("a", ["a-v1"]),
        Backend("b", ["b-v1"]),
    ]

    class _ReloadBackendClient(_StubBackendClient):
        def __init__(self, version: str, models: list[str]) -> None:
            super().__init__(models=models)
            self._version = version

        async def new_session(self, *, cwd: str, mcp_servers: Any = None, **kw: Any) -> NewSessionResponse:
            resp = await super().new_session(cwd=cwd, mcp_servers=mcp_servers, **kw)
            return NewSessionResponse(
                session_id=f"{self._version}-{resp.session_id}",
                modes=resp.modes,
                config_options=resp.config_options,
            )

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            txt = "".join(getattr(b, "text", "") for b in prompt)
            prompt_calls.append(txt)
            return PromptResponse(stop_reason="end_turn")

    class _ReloadProc(_StubBackendProc):
        def __init__(self, cmd: list[str]) -> None:
            spawn_cmds.append(list(cmd))
            ver = "2.0.0" if cmd == ["a-v2"] else "1.0.0"
            models = ["m1", "m2"] if cmd == ["a-v2"] else ["m1"]
            super().__init__(_ReloadBackendClient(ver, models))
            self._ver = ver

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_info=Implementation(name="stub-a", version=self._ver),
            )
            return self.init_response

    def fake_loader() -> list[Backend]:
        if isinstance(cfg_state, Exception):
            raise cfg_state
        return list(cfg_state)

    async def fake_probe(backend: Backend, cwd: str) -> dict[str, Any]:
        probe_calls.append(backend.name)
        return {"option_id": "model", "current": "x1", "options": [{"value": "x1", "name": "X1"}]}

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda cmd, proxy: _ReloadProc(cmd))
    monkeypatch.setattr("acpw.proxy.agent.probe_models", fake_probe)

    agent = ProxyAgent(
        [Backend("a", ["a-v1"]), Backend("b", ["b-v1"])],
        store,
        backend_name="a",
        config_loader=fake_loader,
    )
    agent.on_connect(client)

    async def run() -> None:
        nonlocal cfg_state
        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        await agent.prompt(vsid, [TextContentBlock(text="first message")])
        assert len(spawn_cmds) == 1
        assert len(prompt_calls) == 1
        first_bsid = agent._get_session(vsid).bsid
        first_ns = agent._get_session(vsid).stream_ns

        def last_text() -> str:
            return "".join(
                getattr(getattr(u, "content", None), "text", "")
                for _, u in client.updates
                if isinstance(u, AgentMessageChunk)
            )

        # 配置解析失败：不重启后端
        client.updates.clear()
        cfg_state = RuntimeError("bad toml")
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload")])
        assert len(spawn_cmds) == 1
        assert "重读配置失败" in last_text()

        # 当前后端被移除：拒绝重启，保留会话
        client.updates.clear()
        cfg_state = [Backend("b", ["b-v1"])]
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload")])
        assert len(spawn_cmds) == 1
        assert "已从配置中移除" in last_text()

        # 有其它会话 busy：拒绝重启
        other = agent._get_session("acpw-other", cwd=str(tmp_path))
        other.busy = True
        client.updates.clear()
        cfg_state = [Backend("a", ["a-v2"]), Backend("c", ["c-v1"])]
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload")])
        assert len(spawn_cmds) == 1
        assert "正在执行中" in last_text()
        other.busy = False

        # 正常 reload：更新 config、重启后端、新版本 + 新模型 + 清空旧用量 + 触发 ConfigOptionUpdate、不发 prompt
        agent._get_session(vsid).last_usage = UsageUpdate(used=1234, size=10000)
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload")])
        assert spawn_cmds == [["a-v1"], ["a-v2"]]
        assert len(prompt_calls) == 1
        assert agent._get_session(vsid).last_usage is None
        reply = last_text()
        assert "2.0.0" in reply
        assert "新增 c" in reply
        assert "移除 b" in reply
        assert "更新 a" in reply
        assert agent._get_session(vsid).bsid != first_bsid
        assert agent._get_session(vsid).stream_ns != first_ns
        assert agent._get_session(vsid).pending_handoff is True
        cfg_updates = [u for _, u in client.updates if isinstance(u, ConfigOptionUpdate)]
        assert cfg_updates
        model_vals = [o.value for o in cfg_updates[-1].config_options[0].options]
        assert "a/m2" in model_vals
        await asyncio.sleep(0.05)
        assert "c" in probe_calls

        # _spawn_backend_bounded 并发/重复调用必须复用已存活的后端，不能杀掉刚 reload 好的进程
        reused = await agent._spawn_backend_bounded()
        assert reused.agent_info is not None and reused.agent_info.version == "2.0.0"
        assert spawn_cmds == [["a-v1"], ["a-v2"]]

        # 已从配置移除或更新的后端，其过期后台探测结果不得回写缓存/退避表
        store.cache_models("stale_removed", {"option_id": "model", "current": "old", "options": []})
        agent._probe_failed.clear()
        stale_targets = {"stale_removed": Backend("stale_removed", ["sr-v1"])}
        await agent._run_probe_batch(stale_targets, str(tmp_path), notify_on_change=False)
        assert "stale_removed" not in agent._probe_failed
        assert store.cached_models("stale_removed", ttl=None)["current"] == "old"

        # 下次发消息自动带 handoff
        await agent.prompt(vsid, [TextContentBlock(text="follow up")])
        assert len(prompt_calls) == 2
        assert HANDOFF_HEADER in prompt_calls[-1]
        assert "first message" in prompt_calls[-1]

        # 非法参数提示用法；自然语言放行给 LLM
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload --bad")])
        assert "用法" in last_text()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload 这个命令怎么用？")])
        assert len(prompt_calls) == 3

        # reload 时 spawn 成功但 new_session 失败：回滚配置并停掉新进程，避免内存错位
        orig_new = _ReloadBackendClient.new_session

        async def boom_new(self: Any, *, cwd: str, mcp_servers: Any = None, **kw: Any) -> NewSessionResponse:
            raise RuntimeError("session init boom")

        monkeypatch.setattr(_ReloadBackendClient, "new_session", boom_new)
        cfg_state = [Backend("a", ["a-v3"]), Backend("c", ["c-v1"])]
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:reload")])
        assert "session init boom" in last_text()
        assert agent._cmd == ["a-v2"]
        assert agent._backend is None
        monkeypatch.setattr(_ReloadBackendClient, "new_session", orig_new)

        await agent.shutdown()

    asyncio.run(run())


def test_model_usage_decay_backfill_and_purge_retention(tmp_path: Path) -> None:
    """验证模型频次指数半衰期衰减、旧库回填与 purge 保留语义。"""
    from acpw.store.db import MODEL_USAGE_HALF_LIFE_SECONDS

    db_path = tmp_path / "acpw.db"
    t0 = 1_700_000_000.0
    hl = MODEL_USAGE_HALF_LIFE_SECONDS

    with Store(db_path) as store:
        # 14 天前用了 10 次 -> 当前时刻衰减为 5.0
        for _ in range(10):
            store.record_model_usage("b", "b2", now=t0 - hl)
        # 当前时刻刚用 6 次 -> 6.0（应高于 14 天前的 10 次）
        for _ in range(6):
            store.record_model_usage("c", "c2", now=t0)
        # 当前时刻刚用 1 次 -> 1.0（应低于 14 天前的 10 次）
        store.record_model_usage("a", "a2", now=t0)

        scores = store.model_usage_scores(now=t0)
        assert scores[("c", "c2")][0] == pytest.approx(6.0)
        assert scores[("b", "b2")][0] == pytest.approx(5.0)
        assert scores[("a", "a2")][0] == pytest.approx(1.0)

        # 时钟回拨不应放大分数
        rewound = store.model_usage_scores(now=t0 - 3600.0)
        assert rewound[("c", "c2")][0] == pytest.approx(6.0)

        # 清理会话不清空全局模型偏好
        vsid = store.claim_vsid(str(tmp_path))
        store.set_model_choice(vsid, "c", "c2")
        store.purge([vsid])
        assert ("c", "c2") in store.model_usage_scores(now=t0)

    # 模拟旧库升级（有历史 model_choices 但尚未执行过 backfill）：重开 Store 自动一次性回填
    import sqlite3

    raw = sqlite3.connect(db_path)
    raw.execute("DELETE FROM model_usage")
    raw.execute("DELETE FROM settings WHERE k = 'model_usage_backfilled'")
    raw.execute("INSERT INTO sessions(vsid, cwd, created_at) VALUES('acpw-old-1', ?, ?)", (str(tmp_path), t0 - hl))
    raw.execute("INSERT INTO sessions(vsid, cwd, created_at) VALUES('acpw-old-2', ?, ?)", (str(tmp_path), t0 - hl))
    raw.execute("INSERT INTO sessions(vsid, cwd, created_at) VALUES('acpw-old-3', ?, ?)", (str(tmp_path), t0))
    raw.execute("INSERT INTO model_choices(vsid, backend, value) VALUES('acpw-old-1', 'qoder', 'dfmodel')")
    raw.execute("INSERT INTO model_choices(vsid, backend, value) VALUES('acpw-old-2', 'qoder', 'dfmodel')")
    raw.execute("INSERT INTO model_choices(vsid, backend, value) VALUES('acpw-old-3', 'agy', 'gemini-helium')")
    raw.commit()
    raw.close()

    with Store(db_path) as store:
        scores = store.model_usage_scores(now=t0)
        # qoder/dfmodel 2 条记录均在 14 天前 -> 2 * 0.5 = 1.0；agy/gemini-helium 1 条在当下 -> 1.0（last_used_at 更新）
        assert scores[("qoder", "dfmodel")][0] == pytest.approx(1.0)
        assert scores[("agy", "gemini-helium")][0] == pytest.approx(1.0)
        assert scores[("agy", "gemini-helium")][1] > scores[("qoder", "dfmodel")][1]
        assert store.get_setting("model_usage_backfilled") == "1"


def test_aggregate_model_order_cross_backend_frecency_and_slash_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证模型聚合下拉框与 /acpw:model 均按跨后端时间衰减频次排序，且仅真实对话轮次记账。"""
    from acpw.store.db import MODEL_USAGE_HALF_LIFE_SECONDS

    class _FreqBackendClient(_StubBackendClient):
        def __init__(self) -> None:
            super().__init__(models=["a1", "a2"])
            self.prompt_count = 0

        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
            self.prompt_count += 1
            return PromptResponse(stop_reason="end_turn")

    class _FreqProc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(load_session=True),
            )
            return self.init_response

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        store.cache_models(
            "a",
            {
                "option_id": "model",
                "current": "a1",
                "options": [{"value": "a1", "name": "Alpha 1"}, {"value": "a2", "name": "Alpha 2"}],
            },
        )
        store.cache_models(
            "b",
            {
                "option_id": "model",
                "current": "b1",
                "options": [{"value": "b1", "name": "Beta 1"}, {"value": "b2", "name": "Beta 2"}],
            },
        )
        store.cache_models(
            "c",
            {
                "option_id": "model",
                "current": "c1",
                "options": [{"value": "c1", "name": "Gamma 1"}, {"value": "c2", "name": "Gamma 2"}],
            },
        )
        bc = _FreqBackendClient()
        monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda cmd, proxy: _FreqProc(bc))
        backends = [Backend("a", ["a"]), Backend("b", ["b"]), Backend("c", ["c"])]
        agent = ProxyAgent(backends, store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        resp = await agent.new_session(cwd=str(tmp_path))
        vsid = resp.session_id

        # 1. 无使用记录时保持原后端顺序
        assert [o.value for o in resp.config_options[0].options] == [
            "a/a1",
            "a/a2",
            "b/b1",
            "b/b2",
            "c/c1",
            "c/c2",
        ]

        # 2. 本地斜杠命令不计入模型使用频次；真实 prompt 记入当前模型 a/a1
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:status")])
        assert store.model_usage_scores() == {}
        await agent.prompt(vsid, [TextContentBlock(text="hello")])
        assert bc.prompt_count == 1
        assert ("a", "a1") in store.model_usage_scores()

        # 3. 构造跨后端带时间衰减的频次：
        #    c/c2: 当前 4 次 (4.0)
        #    b/b2: 28 天前 10 次 -> 10 * 0.25 = 2.5
        #    a/a1: 刚才 1 次 + 再加 1 次 (2.0)
        now = time.time()
        for _ in range(4):
            store.record_model_usage("c", "c2", now=now)
        for _ in range(10):
            store.record_model_usage("b", "b2", now=now - 2 * MODEL_USAGE_HALF_LIFE_SECONDS)
        store.record_model_usage("a", "a1", now=now)

        opts = agent._synth_options(vsid, agent._get_session(vsid).native_config_options)
        agg = next(o for o in opts if getattr(o, "category", None) == "model")
        assert [o.value for o in agg.options] == [
            "c/c2",
            "b/b2",
            "a/a1",
            "a/a2",
            "b/b1",
            "c/c1",
        ]

        # 4. /acpw:model 顶部显示「### 常用」（跨后端按序号 1..3），其余未用过的按后端分组且序号 4..6 连续
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:model")])
        msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "### 常用" in msg
        assert msg.index("`1` `c/c2`") < msg.index("`2` `b/b2`") < msg.index("`3` `a/a1`")
        assert msg.index("`3` `a/a1`") < msg.index("`4` `a/a2`") < msg.index("`5` `b/b1`") < msg.index("`6` `c/c1`")

        await agent.shutdown()

    asyncio.run(run())


def test_store_indexes_init_cache_and_probe_lease(tmp_path: Path) -> None:
    """验证 messages 索引、后端能力缓存（含命令指纹失效）与跨进程探测租约互斥语义。"""
    db_path = tmp_path / "acpw.db"
    with Store(db_path) as st:
        idx_names = {
            row[0]
            for row in st._db.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='messages'")
        }
        assert {"idx_messages_vsid_id", "idx_messages_vsid_turn", "idx_messages_ts"} <= idx_names

        # 能力缓存：命令一致命中，变更启动命令自动失效
        st.cache_backend_init("agy", ["agy", "acp"], {"protocolVersion": 1})
        assert st.cached_backend_init("agy", cmd=["agy", "acp"]) == {"protocolVersion": 1}
        assert st.cached_backend_init("agy", cmd=["agy", "acp", "--v2"]) is None

        # 跨进程探测租约：互斥、非 owner 不得释放、过期后可被新 owner 接管
        t0 = 1_700_000_000.0
        assert st.acquire_probe_lease("qoder", owner="p1", ttl=30.0, now=t0) is True
        assert st.acquire_probe_lease("qoder", owner="p2", ttl=30.0, now=t0 + 10.0) is False
        st.release_probe_lease("qoder", owner="p2")  # 非持锁者不可误删
        assert st.acquire_probe_lease("qoder", owner="p2", ttl=30.0, now=t0 + 10.0) is False
        assert st.acquire_probe_lease("qoder", owner="p2", ttl=30.0, now=t0 + 31.0) is True
        st.release_probe_lease("qoder", owner="p2")
        assert st.acquire_probe_lease("qoder", owner="p1", ttl=30.0, now=t0 + 32.0) is True


def test_initialize_defers_spawn_with_cached_caps_and_avoids_wrong_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缓存能力命中时 initialize 0ms 返回不抢拉后端，恢复老会话直接拉起正确后端且 auth 懒拉可用。"""
    from acp.schema import AuthenticateResponse, McpCapabilities, PromptCapabilities

    spawned: list[list[str]] = []

    class _AuthStubClient(_StubBackendClient):
        async def authenticate(self, method_id: str, **kw: Any) -> AuthenticateResponse:
            return AuthenticateResponse()

    class _TrackingProc(_StubBackendProc):
        def __init__(self, cmd: list[str]) -> None:
            spawned.append(list(cmd))
            super().__init__(_AuthStubClient(models=["m1"]))

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(
                    load_session=True,
                    prompt_capabilities=PromptCapabilities(image=True),
                    mcp_capabilities=McpCapabilities(http=True),
                ),
            )
            return self.init_response

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        # 预先写入默认后端 a 的能力缓存，并记录老会话 acpw-1 上次使用的是后端 b
        cached_init = InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(image=True),
                mcp_capabilities=McpCapabilities(http=True),
            ),
        )
        store.cache_backend_init(
            "a", ["cmd-a"], cached_init.model_dump(mode="json", by_alias=True, exclude_none=True)
        )
        store.set_setting("last_backend", "a")
        store.add_session("acpw-1", str(tmp_path))
        store.touch("acpw-1", "b", 12345)

        monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda cmd, proxy: _TrackingProc(cmd))
        monkeypatch.setattr("acpw.proxy.agent.probe_models", lambda backend, cwd: asyncio.sleep(0, result=None))

        backends = [Backend("a", ["cmd-a"]), Backend("b", ["cmd-b"])]
        agent = ProxyAgent(backends, store)
        agent.on_connect(_StubClient())

        # 1. initialize 命中缓存直接返回真实能力，不抢拉默认后端 cmd-a
        init_resp = await agent.initialize(protocol_version=PROTOCOL_VERSION)
        assert spawned == []
        assert init_resp.agent_capabilities is not None
        assert init_resp.agent_capabilities.mcp_capabilities is not None
        assert init_resp.agent_capabilities.mcp_capabilities.http is True
        assert init_resp.agent_capabilities.prompt_capabilities is not None
        assert init_resp.agent_capabilities.prompt_capabilities.image is True

        # 2. 恢复老会话 acpw-1：直接拉起 cmd-b，全程未误拉 cmd-a
        await agent.resume_session(cwd=str(tmp_path), session_id="acpw-1")
        assert spawned == [["cmd-b"]]
        await agent.shutdown()

        # 3. 缓存命中懒拉状态下直接调用 authenticate() 会按需拉起后端而非报错
        spawned.clear()
        store2 = Store(tmp_path / "acpw.db")
        agent2 = ProxyAgent(backends, store2, backend_name="a")
        agent2.on_connect(_StubClient())
        await agent2.initialize(protocol_version=PROTOCOL_VERSION)
        assert spawned == []
        await agent2.authenticate("oauth-personal")
        assert spawned == [["cmd-a"]]
        await agent2.shutdown()

    asyncio.run(run())


def test_probe_lease_dedup_and_probe_error_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证跨进程租约跳过重复探测，以及后台探测失败原因在 /acpw:status 与 /acpw:model 中可见。"""
    probe_calls: list[str] = []

    class _SimpleProc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(load_session=True),
            )
            return self.init_response

    async def fake_probe(backend: Backend, cwd: str) -> dict[str, Any] | None:
        probe_calls.append(backend.name)
        if backend.name == "b":
            raise RuntimeError("Authentication required")
        return {"option_id": "model", "current": "c1", "options": [{"value": "c1", "name": "C1"}]}

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        monkeypatch.setattr(
            "acpw.proxy.agent.BackendProcess",
            lambda cmd, proxy: _SimpleProc(_StubBackendClient(models=["a1"])),
        )
        monkeypatch.setattr("acpw.proxy.agent.probe_models", fake_probe)

        agent = ProxyAgent(
            [Backend("a", ["a"]), Backend("b", ["b"]), Backend("c", ["c"])],
            store,
            backend_name="a",
        )
        client = _StubClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id
        if agent._probe_task is not None:
            await agent._probe_task

        # 另一进程已持有 c 的租约：只探测 b，跳过 c
        assert store.acquire_probe_lease("c", owner="other-proc", ttl=30.0) is True
        probe_calls.clear()
        agent._probe_failed.clear()
        agent._probe_errors.clear()
        await agent._run_probe_batch(
            {"b": Backend("b", ["b"]), "c": Backend("c", ["c"])},
            str(tmp_path),
            notify_on_change=False,
        )
        assert probe_calls == ["b"]
        assert agent._probe_errors.get("b") == "Authentication required"

        # /acpw:status 与 /acpw:model 均透出 b 的探测失败原因
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:status")])
        status_msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "探测告警" in status_msg and "Authentication required" in status_msg

        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:model")])
        model_msg = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "模型目录探测失败" in model_msg and "Authentication required" in model_msg

        # 释放租约并恢复后告警消失
        store.release_probe_lease("c", owner="other-proc")
        agent._probe_errors.pop("b", None)
        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:status")])
        status_clean = [u.content.text for _, u in client.updates if isinstance(u, AgentMessageChunk)][-1]
        assert "探测告警" not in status_clean
        await agent.shutdown()

    asyncio.run(run())


def test_handoff_truncation_keeps_head_and_tail_within_budget() -> None:
    """验证无压缩超长历史截断保留开头目标与尾部对话，且严格满足字符/UTF-8字节预算。"""
    from acpw.proxy.handoff import _truncate_transcript

    rows = [
        ("user", "【总目标】搭建高可用代理并严守协议边界"),
        ("assistant", "收到，核心约束已记下。"),
        *[(("user" if i % 2 == 0 else "assistant"), f"中间过程第{i}轮：" + ("详情" * 40)) for i in range(1, 30)],
        ("user", "最新一轮提问：确认收尾状态"),
        ("assistant", "最新一轮答复：全部通过"),
    ]
    # 未超预算原样保留
    full = _truncate_transcript(rows, max_chars=200_000, max_bytes=300_000, keep_head=True)
    assert "中间过程第10轮" in full and "中间对话已省略" not in full

    # 超预算时同时保留开头目标与最新尾部，且严格遵守字符与字节上限
    cut = _truncate_transcript(rows, max_chars=900, max_bytes=1200, keep_head=True)
    assert "【总目标】" in cut
    assert "...[中间对话已省略]..." in cut
    assert "最新一轮答复：全部通过" in cut
    assert len(cut) <= 900
    assert len(cut.encode("utf-8")) <= 1200


def test_default_mode_alias_for_config_only_backend_and_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证无 default 模式的后端（如 opencode v2.6.7 build/plan）与 reasoning_effort（qoder 1.2.4）双向兼容。"""
    mode_calls: list[tuple[str, str]] = []
    thought_calls: list[tuple[str, str]] = []

    class _OpenCodeV26Client(_StubBackendClient):
        def __init__(self) -> None:
            super().__init__(models=["m1"])
            self.current_mode = "build"
            self.current_effort = "high"

        def _opts(self) -> list[Any]:
            return [
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    type="select",
                    current_value="m1",
                    options=[SessionConfigSelectOption(value="m1", name="M1")],
                ),
                SessionConfigOptionSelect(
                    id="mode",
                    name="Session Mode",
                    category="mode",
                    type="select",
                    current_value=self.current_mode,
                    options=[
                        SessionConfigSelectOption(value="build", name="Build", description="Default build agent"),
                        SessionConfigSelectOption(value="plan", name="Plan", description="Read-only planning"),
                    ],
                ),
                SessionConfigOptionSelect(
                    id="reasoning_effort",
                    name="Reasoning Effort",
                    category="thought_level",
                    type="select",
                    current_value=self.current_effort,
                    options=[
                        SessionConfigSelectOption(value="low", name="Low"),
                        SessionConfigSelectOption(value="medium", name="Medium"),
                        SessionConfigSelectOption(value="high", name="High"),
                    ],
                ),
            ]

        async def new_session(self, *, cwd: str, mcp_servers: Any = None, **kw: Any) -> NewSessionResponse:
            return NewSessionResponse(session_id="oc-1", modes=None, config_options=self._opts())

        async def set_config_option(
            self, *, config_id: str, session_id: str, value: str | bool
        ) -> SetSessionConfigOptionResponse:
            if config_id == "mode":
                if value not in ("build", "plan"):
                    raise RequestError(-32602, f"Invalid params: mode not found: {value}")
                self.current_mode = str(value)
                mode_calls.append((config_id, str(value)))
            elif config_id == "reasoning_effort":
                self.current_effort = str(value)
                thought_calls.append((config_id, str(value)))
            return SetSessionConfigOptionResponse(config_options=self._opts())

    class _OpenCodeProc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(load_session=True),
            )
            return self.init_response

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        bc = _OpenCodeV26Client()
        monkeypatch.setattr("acpw.proxy.agent.BackendProcess", lambda cmd, proxy: _OpenCodeProc(bc))
        agent = ProxyAgent([Backend("oc", ["oc"])], store, backend_name="oc")
        client = _StubClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 1. 对外 mode 选项把原生 build 归一为 default，并补充 yolo；currentValue == "default"
        mode_opt = next(o for o in created.config_options if getattr(o, "category", None) == "mode")
        assert [o.value for o in mode_opt.options] == ["default", "plan", "yolo"]
        assert mode_opt.current_value == "default"
        assert mode_opt.options[0].name == "Build"

        # 2. 切 plan -> 切 yolo（代理层先通过 set_config_option 退回 build 离开只读 plan）
        await agent.set_config_option("mode", vsid, "plan")
        assert mode_calls[-1] == ("mode", "plan")
        yolo_resp = await agent.set_config_option("mode", vsid, "yolo")
        assert mode_calls[-1] == ("mode", "build")
        assert agent._get_session(vsid).yolo is True
        yolo_opt = next(o for o in yolo_resp.config_options if getattr(o, "category", None) == "mode")
        assert yolo_opt.current_value == "yolo"

        # 3. Orca 切回 Ask（发 default）：回译为原生 build，不报 mode not found: default
        ask_resp = await agent.set_config_option("mode", vsid, "default")
        assert mode_calls[-1] == ("mode", "build")
        assert agent._get_session(vsid).yolo is False
        ask_opt = next(o for o in ask_resp.config_options if getattr(o, "category", None) == "mode")
        assert ask_opt.current_value == "default"

        # 4. set_session_mode("default") 在 modes=None 后端上也回译走 set_config_option("mode", "build")
        mode_calls.clear()
        await agent.set_session_mode(vsid, "default")
        assert mode_calls == [("mode", "build")]

        # 5. 后端主动推 CurrentModeUpdate("build") 时对外归一为 "default"
        client.updates.clear()
        await agent.forward_update("oc-1", CurrentModeUpdate(current_mode_id="build"))
        mode_updates = [u for _, u in client.updates if isinstance(u, CurrentModeUpdate)]
        assert mode_updates and mode_updates[-1].current_mode_id == "default"

        # 6. reasoning_effort / thought_level 双向对齐
        await agent.set_config_option("thought_level", vsid, "medium")
        assert thought_calls[-1] == ("reasoning_effort", "medium")
        await agent.set_config_option("reasoning_effort", vsid, "low")
        assert thought_calls[-1] == ("reasoning_effort", "low")

        await agent.shutdown()

    asyncio.run(run())


def test_sdk_v12_token_usage_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 SDK 1.2.0 移除 PromptResponse.usage 改用 token_usage 时，prompt 与 /acpw:usage 均正常兼容。"""
    from types import SimpleNamespace

    class _V12PromptClient(_StubBackendClient):
        async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> Any:
            # 构造仅含 token_usage、不含 usage 属性的响应（模拟 agent-client-protocol >= 1.2.0）
            return SimpleNamespace(
                stop_reason="end_turn",
                token_usage=SimpleNamespace(
                    input_tokens=1200,
                    output_tokens=300,
                    reasoning_tokens=150,
                    cache_read_tokens=800,
                ),
            )

    class _V12Proc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(load_session=True),
            )
            return self.init_response

    async def run() -> None:
        store = Store(tmp_path / "acpw.db")
        monkeypatch.setattr(
            "acpw.proxy.agent.BackendProcess",
            lambda cmd, proxy: _V12Proc(_V12PromptClient(models=["m1"])),
        )
        agent = ProxyAgent([Backend("a", ["a"])], store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        resp = await agent.prompt(vsid, [TextContentBlock(text="hi")])
        assert resp.stop_reason == "end_turn"
        assert agent._get_session(vsid).last_prompt_usage is not None

        client.updates.clear()
        await agent.prompt(vsid, [TextContentBlock(text="/acpw:usage")])
        msg = "".join(getattr(getattr(u, "content", None), "text", "") for _, u in client.updates)
        assert "1,650" in msg and "1,200" in msg and "300" in msg and "150" in msg and "800" in msg

        await agent.shutdown()

    asyncio.run(run())


def test_new_session_failure_does_not_leak_empty_vsid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """后端 new_session 失败时不得在 store 或内存中残留空 vsid，且不浪费序列号。"""
    should_fail = True

    class _FlakyNewSessionClient(_StubBackendClient):
        async def new_session(self, **kw: Any) -> NewSessionResponse:
            if should_fail:
                raise RuntimeError("fetch failed")
            return await super().new_session(**kw)

    class _FlakyProc(_StubBackendProc):
        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            self.init_response = InitializeResponse(
                protocol_version=PROTOCOL_VERSION,
                agent_capabilities=AgentCapabilities(load_session=True),
            )
            return self.init_response

    async def run() -> None:
        nonlocal should_fail
        store = Store(tmp_path / "acpw.db")
        monkeypatch.setattr(
            "acpw.proxy.agent.BackendProcess",
            lambda cmd, proxy: _FlakyProc(_FlakyNewSessionClient(models=["m1"])),
        )
        agent = ProxyAgent([Backend("a", ["a"])], store, backend_name="a")
        client = _StubClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=PROTOCOL_VERSION)
        with pytest.raises(RuntimeError, match="fetch failed"):
            await agent.new_session(cwd=str(tmp_path))

        assert agent._sessions == {}
        assert store.session_exists("acpw-1") is False
        assert store.list_sessions(str(tmp_path)) == ([], False)
        assert store.get_setting("last_vsid_seq") is None

        should_fail = False
        created = await agent.new_session(cwd=str(tmp_path))
        assert created.session_id == "acpw-1"
        assert store.session_exists("acpw-1")

        await agent.shutdown()

    asyncio.run(run())
