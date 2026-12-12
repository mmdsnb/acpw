from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.exceptions import RequestError
from acp.schema import (
    AcceptElicitationResponse,
    AgentAuthCapabilities,
    AgentCapabilities,
    AgentMessageChunk,
    AllowedOutcome,
    AuthCapabilities,
    AuthMethodAgent,
    AuthStatusCapabilities,
    AuthStatusResponse,
    ClientCapabilities,
    CloseSessionResponse,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    DeleteSessionResponse,
    DeniedOutcome,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    ElicitationFormSessionMode,
    ElicitationSchema,
    Implementation,
    InitializeResponse,
    InitialSessionConfigOption2,
    LogoutCapabilities,
    LogoutResponse,
    McpResultResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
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
    UserMessageChunk,
)

from acpw.config import Backend, save_backends
from acpw.proxy.agent import YOLO_MODE_ID, ProxyAgent
from acpw.proxy.backend import BackendClient
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


class _StubClient:
    def __init__(self, *, block_permission: asyncio.Event | None = None) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.permission_calls: list[tuple[str, Any, Any]] = []
        self.block_permission = block_permission
        self.elicitations: list[tuple[str, Any]] = []
        self.completed_elicitations: list[str] = []
        self.auth_updates: list[tuple[str, Any]] = []
        self.mcp_messages: list[dict[str, Any]] = []
        self.ext_calls: list[tuple[str, dict[str, Any]]] = []
        self.ext_notifs: list[tuple[str, dict[str, Any]]] = []

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: Any, **kw: Any
    ) -> RequestPermissionResponse:
        self.permission_calls.append((session_id, tool_call, options))
        if self.block_permission is not None:
            await self.block_permission.wait()
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))

    async def create_elicitation(self, message: str, mode: Any, **kw: Any) -> AcceptElicitationResponse:
        self.elicitations.append((message, mode))
        return AcceptElicitationResponse(content={"ok": True})

    async def complete_elicitation(self, elicitation_id: str, **kw: Any) -> None:
        self.completed_elicitations.append(elicitation_id)

    async def auth_status_update(self, state: str, accounts: Any = None, **kw: Any) -> None:
        self.auth_updates.append((state, accounts))

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **kw: Any,
    ) -> McpResultResponse:
        self.mcp_messages.append(
            {
                "server_id": server_id,
                "request_id": request_id,
                "method": method,
                "params": params,
                "session_id": session_id,
                "tool_call_id": tool_call_id,
            }
        )
        return McpResultResponse(result={"ok": True})

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.ext_calls.append((method, params))
        return {"echo": method, "params": params}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        self.ext_notifs.append((method, params))


class _StubBackendClient:
    def __init__(
        self,
        *,
        modes: SessionModeState | None = None,
        config_options: list[Any] | None = None,
        delete_supported: bool = True,
    ) -> None:
        self._modes = modes
        self._config_options = list(config_options or [])
        self._delete_supported = delete_supported
        self._counter = 0
        self.new_calls: list[dict[str, Any]] = []
        self.mode_calls: list[tuple[str, str]] = []
        self.config_calls: list[tuple[str, str, Any]] = []
        self.cancel_calls: list[str] = []
        self.close_calls: list[str] = []
        self.delete_calls: list[str] = []
        self.logout_called = False
        self.auth_status_called = False
        self.mcp_notifs: list[tuple[str, str, str, Any]] = []
        self.ext_calls: list[tuple[str, dict[str, Any]]] = []
        self.ext_notifs: list[tuple[str, dict[str, Any]]] = []

    async def new_session(self, **kw: Any) -> NewSessionResponse:
        self._counter += 1
        self.new_calls.append(kw)
        return NewSessionResponse(
            session_id=f"b-{self._counter}",
            modes=self._modes.model_copy(deep=True) if self._modes is not None else None,
            config_options=[o.model_copy(deep=True) for o in self._config_options] if self._config_options else None,
        )

    async def set_session_mode(self, session_id: str, mode_id: str, **kw: Any) -> SetSessionModeResponse:
        self.mode_calls.append((session_id, mode_id))
        return SetSessionModeResponse()

    async def set_config_option(self, config_id: str, session_id: str, value: Any) -> SetSessionConfigOptionResponse:
        self.config_calls.append((session_id, config_id, value))
        updated = []
        for opt in self._config_options:
            if getattr(opt, "id", None) == config_id:
                updated.append(opt.model_copy(update={"current_value": value}))
            else:
                updated.append(opt.model_copy(deep=True))
        self._config_options = updated
        return SetSessionConfigOptionResponse(config_options=list(updated))

    async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str) -> None:
        self.cancel_calls.append(session_id)

    async def close_session(self, session_id: str) -> CloseSessionResponse:
        self.close_calls.append(session_id)
        return CloseSessionResponse()

    async def delete_session(self, session_id: str) -> DeleteSessionResponse:
        if not self._delete_supported:
            raise RequestError.method_not_found("session/delete")
        self.delete_calls.append(session_id)
        return DeleteSessionResponse()

    async def logout(self, **kw: Any) -> LogoutResponse:
        self.logout_called = True
        return LogoutResponse()

    async def auth_status(self, **kw: Any) -> AuthStatusResponse:
        self.auth_status_called = True
        return AuthStatusResponse(state="authenticated")

    async def notify_mcp(
        self, server_id: str, request_id: str, method: str, params: dict[str, Any] | None = None, **kw: Any
    ) -> None:
        self.mcp_notifs.append((server_id, request_id, method, params))

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.ext_calls.append((method, params))
        return {"ok": True, "method": method}

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        self.ext_notifs.append((method, params))


class _StubBackendProc:
    def __init__(self, client: _StubBackendClient, init_response: InitializeResponse | None = None) -> None:
        self.client = client
        self.alive = True
        self.last_activity = time.monotonic()
        self.init_response = init_response or InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
        )

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
        self.init_kwargs = init_kwargs
        return self.init_response

    async def stop(self) -> None:
        self.alive = False


def test_initialize_declares_stable_caps_auth_methods_and_strips_unstable_client_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "acpw.db")
    backend_init = InitializeResponse(
        protocol_version=PROTOCOL_VERSION,
        agent_capabilities=AgentCapabilities(
            auth=AgentAuthCapabilities(logout=LogoutCapabilities(), status=AuthStatusCapabilities()),
        ),
        auth_methods=[AuthMethodAgent(id="oauth", name="OAuth")],
    )
    seen_init_kwargs: list[dict[str, Any]] = []

    class _FakeProc(_StubBackendProc):
        def __init__(self, cmd: list[str], proxy: ProxyAgent) -> None:
            super().__init__(_StubBackendClient(), init_response=backend_init)

        async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
            seen_init_kwargs.append(init_kwargs)
            return await super().start(init_kwargs)

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", _FakeProc)

    rich_caps = ClientCapabilities(
        elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities()),
        auth=AuthCapabilities(terminal=True),
    )

    async def run() -> None:
        # unstable=False（HTTP 模式）：剥离未路由的 unstable 客户端能力与 auth.status
        agent_http = ProxyAgent([Backend("a", ["echo"])], store, unstable=False)
        resp_http = await agent_http.initialize(PROTOCOL_VERSION, client_capabilities=rich_caps)
        caps = resp_http.agent_capabilities
        assert caps is not None
        assert caps.load_session is True
        assert caps.session_capabilities is not None
        assert caps.session_capabilities.list is not None
        assert caps.session_capabilities.close is not None
        assert caps.session_capabilities.delete is not None
        assert caps.session_capabilities.resume is not None
        assert caps.session_capabilities.additional_directories is not None
        assert caps.session_capabilities.system_prompt is not None
        assert caps.session_capabilities.title is None
        assert caps.auth is not None
        assert caps.auth.logout is not None
        assert caps.auth.status is None
        assert resp_http.auth_methods == [AuthMethodAgent(id="oauth", name="OAuth")]
        forwarded_http = seen_init_kwargs[-1]["client_capabilities"]
        assert forwarded_http.elicitation is None
        assert forwarded_http.auth is None
        await agent_http.shutdown()

        # unstable=True（stdio 模式）：保留 elicitation / auth 与 title / auth.status
        store2 = Store(tmp_path / "acpw2.db")
        agent_stdio = ProxyAgent([Backend("a", ["echo"])], store2, unstable=True)
        resp_stdio = await agent_stdio.initialize(PROTOCOL_VERSION, client_capabilities=rich_caps)
        caps2 = resp_stdio.agent_capabilities
        assert caps2 is not None and caps2.session_capabilities is not None
        assert caps2.session_capabilities.title is not None
        assert caps2.auth is not None and caps2.auth.status is not None
        forwarded_stdio = seen_init_kwargs[-1]["client_capabilities"]
        assert forwarded_stdio.elicitation is not None
        assert forwarded_stdio.auth is not None
        await agent_stdio.shutdown()

    asyncio.run(run())


def test_list_sessions_filtering_and_pagination(tmp_path: Path) -> None:
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"])], store)

    for i in range(52):
        cwd = "/repo/alpha" if i < 50 else "/repo/beta"
        vsid = store.claim_vsid(cwd)
        if i == 51:
            store.set_title(vsid, "Beta Session")
        store.touch(vsid, "a", 1234)

    async def run() -> None:
        page1 = await agent.list_sessions()
        assert len(page1.sessions) == 50
        assert page1.next_cursor == "50"
        assert page1.sessions[0].title == "Beta Session"
        assert page1.sessions[0].updated_at is not None and page1.sessions[0].updated_at.endswith("Z")

        page2 = await agent.list_sessions(cursor=page1.next_cursor)
        assert len(page2.sessions) == 2
        assert page2.next_cursor is None

        beta_only = await agent.list_sessions(cwd="/repo/beta")
        assert len(beta_only.sessions) == 2
        assert all(s.cwd == "/repo/beta" for s in beta_only.sessions)

        with pytest.raises(RequestError) as exc:
            await agent.list_sessions(cursor="not-a-number")
        assert exc.value.code == -32602
        await agent.shutdown()

    asyncio.run(run())


def test_resume_session_no_replay_and_load_session_replays_title_and_restores_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "acpw.db"
    store1 = Store(db_path)
    vsid = store1.claim_vsid(str(tmp_path))
    store1.add_message(vsid, 1, "user", "hello")
    store1.add_message(vsid, 1, "assistant", "world")
    store1.set_title(vsid, "Persisted Title")
    store1.set_mode(vsid, YOLO_MODE_ID)
    store1.close()

    agy_modes = SessionModeState(
        current_mode_id="plan",
        available_modes=[SessionMode(id="default", name="Default"), SessionMode(id="plan", name="Plan")],
    )

    async def run() -> None:
        # resume_session：不回放历史消息，但恢复 YOLO（且主动离开 plan 模式）并透传 additional_directories
        store2 = Store(db_path)
        client2 = _StubClient()
        backend_client2 = _StubBackendClient(modes=agy_modes)
        agent2 = ProxyAgent([Backend("agy", ["echo"])], store2)
        agent2.on_connect(client2)
        agent2._backend = _StubBackendProc(backend_client2)  # type: ignore[assignment]

        resumed = await agent2.resume_session(session_id=vsid, cwd=str(tmp_path), additional_directories=["/extra/dir"])
        assert not [u for _, u in client2.updates if isinstance(u, (UserMessageChunk, AgentMessageChunk))]
        assert resumed.modes is not None and resumed.modes.current_mode_id == YOLO_MODE_ID
        assert backend_client2.mode_calls == [("b-1", "default")]  # 从 plan 切回 default 再开启代理 YOLO
        assert backend_client2.new_calls[-1]["additional_directories"] == ["/extra/dir"]
        await agent2.shutdown()

        # load_session：回放历史消息 + SessionInfoUpdate(title) + 恢复 YOLO
        store3 = Store(db_path)
        client3 = _StubClient()
        backend_client3 = _StubBackendClient(modes=agy_modes)
        agent3 = ProxyAgent([Backend("agy", ["echo"])], store3)
        agent3.on_connect(client3)
        agent3._backend = _StubBackendProc(backend_client3)  # type: ignore[assignment]

        loaded = await agent3.load_session(cwd=str(tmp_path), session_id=vsid)
        assert loaded.modes is not None and loaded.modes.current_mode_id == YOLO_MODE_ID
        user_chunks = [u for _, u in client3.updates if isinstance(u, UserMessageChunk)]
        agent_chunks = [u for _, u in client3.updates if isinstance(u, AgentMessageChunk)]
        info_updates = [u for _, u in client3.updates if isinstance(u, SessionInfoUpdate)]
        assert len(user_chunks) == 1 and len(agent_chunks) == 1
        assert info_updates and info_updates[-1].title == "Persisted Title"
        await agent3.shutdown()

    asyncio.run(run())


def test_close_session_delete_session_and_cancel_permission_cleanup(tmp_path: Path) -> None:
    store = Store(tmp_path / "acpw.db")
    gate = asyncio.Event()
    client = _StubClient(block_permission=gate)
    backend_client = _StubBackendClient(delete_supported=False)
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(client)
    agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

    perm_options = [PermissionOption(option_id="once", name="Allow once", kind="allow_once")]

    async def run() -> None:
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 1. cancel() 显式收尾挂起的权限请求为 cancelled，并转发 cancel 给后端
        perm_task = asyncio.create_task(
            agent.forward_permission(vsid, ToolCallStart(tool_call_id="t1", title="shell"), perm_options)
        )
        await asyncio.sleep(0.02)
        await agent.cancel(vsid)
        perm_resp = await asyncio.wait_for(perm_task, timeout=2)
        assert isinstance(perm_resp.outcome, DeniedOutcome)
        assert perm_resp.outcome.outcome == "cancelled"
        assert backend_client.cancel_calls == ["b-1"]

        # 2. close_session() 释放内存与远端会话，但保留 DB 历史，且幂等
        store.add_message(vsid, 1, "user", "keep me")
        await agent.close_session(vsid)
        assert vsid not in agent._sessions
        assert "b-1" not in agent._b2v
        assert backend_client.close_calls == ["b-1"]
        await agent.close_session(vsid)  # 幂等
        listed = await agent.list_sessions()
        assert [s.session_id for s in listed.sessions] == [vsid]

        # 3. delete_session() 释放远端（delete 失败时退化 close）并彻底清理 DB
        await agent.resume_session(session_id=vsid, cwd=str(tmp_path))
        await agent.delete_session(vsid)
        assert vsid not in agent._sessions
        assert len(backend_client.close_calls) == 2
        listed_after = await agent.list_sessions()
        assert listed_after.sessions == []
        await agent.shutdown()

    asyncio.run(run())


def test_backend_client_safe_b2v_and_reverse_forwarding(tmp_path: Path) -> None:
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    agent = ProxyAgent([Backend("a", ["echo"])], store, unstable=True)
    agent.on_connect(client)
    agent._b2v["b-1"] = "acpw-1"
    owner = _StubBackendProc(_StubBackendClient())
    bc = BackendClient(agent, owner=owner)

    async def run() -> None:
        # 未知 bsid 不抛 KeyError：permission 返回 cancelled，fs 返回 RequestError(-32001)
        resp = await bc.request_permission("b-gone", ToolCallStart(tool_call_id="t1", title="x"), [])
        assert isinstance(resp.outcome, DeniedOutcome)
        with pytest.raises(RequestError) as exc:
            await bc.read_text_file("b-gone", "/tmp/a")
        assert exc.value.code == -32001

        # create_elicitation / mcp_message 自动把 bsid 映射成 vsid
        mode = ElicitationFormSessionMode(
            session_id="b-1",
            requested_schema=ElicitationSchema(properties={}),
        )
        elicit_resp = await bc.create_elicitation("Need input", mode)
        assert isinstance(elicit_resp, AcceptElicitationResponse)
        assert client.elicitations[0][1].session_id == "acpw-1"

        await bc.complete_elicitation("e-1")
        assert client.completed_elicitations == ["e-1"]

        await bc.auth_status_update("authenticated")
        assert client.auth_updates == [("authenticated", None)]

        mcp_resp = await bc.mcp_message("srv", "r-1", "tools/list", session_id="b-1")
        assert isinstance(mcp_resp, McpResultResponse)
        assert client.mcp_messages[0]["session_id"] == "acpw-1"

        ext_resp = await bc.ext_method("_vendor/ping", {"x": 1})
        assert ext_resp["echo"] == "_vendor/ping"
        await bc.ext_notification("_vendor/notify", {"y": 2})
        assert client.ext_notifs == [("_vendor/notify", {"y": 2})]
        await agent.shutdown()

    asyncio.run(run())


def test_yolo_reconcile_on_backend_switch_and_mode_option_symmetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()

    agy_modes = SessionModeState(
        current_mode_id="default",
        available_modes=[SessionMode(id="default", name="Default"), SessionMode(id="plan", name="Plan")],
    )
    agy_opts = [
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
            name="Mode",
            category="mode",
            type="select",
            current_value="default",
            options=[
                SessionConfigSelectOption(value="default", name="Default"),
                SessionConfigSelectOption(value="plan", name="Plan"),
            ],
        ),
    ]
    claude_modes = SessionModeState(
        current_mode_id="default",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="bypassPermissions", name="Bypass Permissions"),
        ],
    )
    claude_opts = [
        SessionConfigOptionSelect(
            id="model",
            name="Model",
            category="model",
            type="select",
            current_value="c1",
            options=[SessionConfigSelectOption(value="c1", name="C1")],
        ),
        SessionConfigOptionSelect(
            id="mode",
            name="Mode",
            category="mode",
            type="select",
            current_value="default",
            options=[
                SessionConfigSelectOption(value="default", name="Default"),
                SessionConfigSelectOption(value="bypassPermissions", name="Bypass Permissions"),
            ],
        ),
    ]

    agy_bc = _StubBackendClient(modes=agy_modes, config_options=agy_opts)
    claude_bc = _StubBackendClient(modes=claude_modes, config_options=claude_opts)

    def fake_backend_proc(cmd: list[str], proxy: ProxyAgent) -> _StubBackendProc:
        return _StubBackendProc(claude_bc if cmd == ["claude"] else agy_bc)

    monkeypatch.setattr("acpw.proxy.agent.BackendProcess", fake_backend_proc)
    store.cache_models("agy", {"option_id": "model", "current": "m1", "options": [{"value": "m1", "name": "M1"}]})
    store.cache_models("claude", {"option_id": "model", "current": "c1", "options": [{"value": "c1", "name": "C1"}]})

    perm_options = [PermissionOption(option_id="once", name="Allow once", kind="allow_once")]

    async def run() -> None:
        agent = ProxyAgent([Backend("agy", ["agy"]), Backend("claude", ["claude"])], store)
        agent.on_connect(client)
        agent._backend = _StubBackendProc(agy_bc)  # type: ignore[assignment]
        created = await agent.new_session(cwd=str(tmp_path))
        vsid = created.session_id

        # 在 agy 切到代理 YOLO：同时推送 CurrentModeUpdate 和 ConfigOptionUpdate
        client.updates.clear()
        await agent.set_session_mode(vsid, YOLO_MODE_ID)
        assert any(isinstance(u, CurrentModeUpdate) and u.current_mode_id == YOLO_MODE_ID for _, u in client.updates)
        cfg_updates = [u for _, u in client.updates if isinstance(u, ConfigOptionUpdate)]
        assert cfg_updates
        mode_cfg = next(o for o in cfg_updates[-1].config_options if getattr(o, "category", None) == "mode")
        assert mode_cfg.current_value == YOLO_MODE_ID

        # 切换到原生支持 bypassPermissions 的 claude：自动移交原生 YOLO，关闭代理放通，并推送 CurrentModeUpdate
        client.updates.clear()
        await agent.set_config_option("model", vsid, "claude/c1")
        sess = agent._get_session(vsid)
        assert sess.yolo is False
        assert claude_bc.mode_calls[-1] == ("b-1", "bypassPermissions")
        assert any(
            isinstance(u, CurrentModeUpdate) and u.current_mode_id == YOLO_MODE_ID for _, u in client.updates
        )

        # 在 claude 切回 default（经 set_config_option）：同步推 CurrentModeUpdate，权限走人工审批
        client.updates.clear()
        await agent.set_config_option("mode", vsid, "default")
        assert any(isinstance(u, CurrentModeUpdate) and u.current_mode_id == "default" for _, u in client.updates)
        await agent.forward_permission(vsid, ToolCallStart(tool_call_id="t1", title="shell"), perm_options)
        assert len(client.permission_calls) == 1
        await agent.shutdown()

    asyncio.run(run())


def test_new_session_initial_config_options_and_logout_and_ext(tmp_path: Path) -> None:
    store = Store(tmp_path / "acpw.db")
    client = _StubClient()
    mode_only_opts = [
        SessionConfigOptionSelect(
            id="mode",
            name="Mode",
            category="mode",
            type="select",
            current_value="default",
            options=[
                SessionConfigSelectOption(value="default", name="Default"),
                SessionConfigSelectOption(value="bypassPermissions", name="Bypass"),
            ],
        )
    ]
    bc = _StubBackendClient(modes=None, config_options=mode_only_opts)
    agent = ProxyAgent([Backend("a", ["echo"])], store, unstable=True)
    agent.on_connect(client)
    agent._backend = _StubBackendProc(bc)  # type: ignore[assignment]

    async def run() -> None:
        # 仅通过 config_options 声明原生 YOLO 的后端：建会话时透传初始 config_options，不误开代理 YOLO
        created = await agent.new_session(
            cwd=str(tmp_path),
            config_options=[InitialSessionConfigOption2(config_id="mode", value="bypassPermissions")],
        )
        assert bc.config_calls == [("b-1", "mode", "bypassPermissions")]
        assert agent._get_session(created.session_id).yolo is False

        await agent.logout()
        assert bc.logout_called is True
        status = await agent.auth_status()
        assert status.state == "authenticated"
        await agent.notify_mcp("srv", "r1", "notifications/initialized", {"a": 1})
        assert bc.mcp_notifs == [("srv", "r1", "notifications/initialized", {"a": 1})]
        ext_res = await agent.ext_method("_custom/op", {"k": "v"})
        assert ext_res["ok"] is True
        await agent.ext_notification("_custom/ev", {"n": 1})
        assert bc.ext_notifs == [("_custom/ev", {"n": 1})]
        await agent.shutdown()

    asyncio.run(run())


def test_e2e_acp_lifecycle_over_stdio(tmp_path: Path) -> None:
    """真实 stdio JSON-RPC 帧往返：验证 list/resume/close/delete 经 ACP SDK router 序列化无误。"""
    home = tmp_path / "home"
    cfg = tmp_path / "config.toml"
    save_backends(cfg, [Backend("echo", [sys.executable, str(FIXTURES / "echo_agent.py")])])

    updates: list[Any] = []

    class _Client:
        def on_connect(self, conn: Any) -> None:
            self.conn = conn

        async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
            updates.append(update)

        async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kw: Any) -> Any:
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))

    async def run() -> None:
        env = {"ACPW_HOME": str(home), "ACPW_CONFIG": str(cfg)}
        async with spawn_agent_process(
            lambda _c: _Client(),
            sys.executable,
            "-m",
            "acpw",
            "acp",
            env=env,
            transport_kwargs={"stderr": None},
            use_unstable_protocol=True,
        ) as (conn, _proc):
            init = await conn.initialize(
                PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="e2e", version="0")
            )
            sc = init.agent_capabilities.session_capabilities
            assert sc is not None
            assert sc.list is not None and sc.close is not None and sc.delete is not None and sc.resume is not None

            created = await conn.new_session(cwd=str(tmp_path))
            vsid = created.session_id
            await conn.set_session_title(vsid, "E2E Session")
            await conn.prompt(vsid, [TextContentBlock(text="ping")])

            listed = await conn.list_sessions(cwd=str(tmp_path))
            assert len(listed.sessions) == 1
            assert listed.sessions[0].session_id == vsid
            assert listed.sessions[0].title == "E2E Session"

            await conn.close_session(vsid)

            updates.clear()
            resumed = await conn.resume_session(session_id=vsid, cwd=str(tmp_path))
            assert resumed.modes is not None
            assert not [u for u in updates if isinstance(u, (UserMessageChunk, AgentMessageChunk))]

            await conn.delete_session(vsid)
            listed_after = await conn.list_sessions(cwd=str(tmp_path))
            assert listed_after.sessions == []

    asyncio.run(run())


def test_load_session_restores_session_backend_independent_of_global_last_backend(tmp_path: Path) -> None:
    """在会话 A 跨后端切换修改全局 last_backend 后，重开会话 B 应恢复 B 自己的后端与模型，除非显式传 --backend。"""
    home = tmp_path / "home"
    cfg = tmp_path / "config.toml"
    save_backends(
        cfg,
        [
            Backend("alpha", [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2", "--current", "a1"]),
            Backend("beta", [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "b1,b2", "--current", "b1"]),
        ],
    )

    class _Client:
        async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
            pass

        async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kw: Any) -> Any:
            return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))

    def model_value(resp: Any) -> str | None:
        for opt in resp.config_options or []:
            if getattr(opt, "category", None) == "model":
                return str(opt.current_value)
        return None

    async def run() -> None:
        env = {"ACPW_HOME": str(home), "ACPW_CONFIG": str(cfg)}

        # 1. 在默认后端 alpha 上建两个会话 s_stay (选 alpha/a2) 和 s_switch
        async with spawn_agent_process(
            lambda _c: _Client(),
            sys.executable,
            "-m",
            "acpw",
            "acp",
            env=env,
            transport_kwargs={"stderr": None},
            use_unstable_protocol=True,
        ) as (conn, _proc):
            await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="e2e", version="0"))
            s_stay = (await conn.new_session(cwd=str(tmp_path))).session_id
            await conn.set_config_option(config_id="model", session_id=s_stay, value="alpha/a2")
            s_switch = (await conn.new_session(cwd=str(tmp_path))).session_id

        # 2. 在 s_switch 中跨后端切换到 beta/b2（会更新全局 last_backend=beta）
        async with spawn_agent_process(
            lambda _c: _Client(),
            sys.executable,
            "-m",
            "acpw",
            "acp",
            env=env,
            transport_kwargs={"stderr": None},
            use_unstable_protocol=True,
        ) as (conn, _proc):
            await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="e2e", version="0"))
            await conn.load_session(cwd=str(tmp_path), session_id=s_switch)
            switched = await conn.set_config_option(config_id="model", session_id=s_switch, value="beta/b2")
            assert model_value(switched) == "beta/b2"

        # 3. 模拟 Toad 重开 s_stay（不传 --backend）：即使全局 last_backend=beta，也必须恢复 s_stay 自己的 alpha/a2
        async with spawn_agent_process(
            lambda _c: _Client(),
            sys.executable,
            "-m",
            "acpw",
            "acp",
            env=env,
            transport_kwargs={"stderr": None},
            use_unstable_protocol=True,
        ) as (conn, _proc):
            await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="e2e", version="0"))
            loaded = await conn.load_session(cwd=str(tmp_path), session_id=s_stay)
            assert model_value(loaded) == "alpha/a2"

        # 4. 数据库校验：s_stay 仍归属 alpha，全局 last_backend 保持 beta
        with Store(home / "acpw.db") as store:
            assert store.session_backend(s_stay) == "alpha"
            assert store.session_backend(s_switch) == "beta"
            assert store.get_setting("last_backend") == "beta"

        # 5. 若显式传 --backend beta，则尊重显式指定，不退回 alpha
        async with spawn_agent_process(
            lambda _c: _Client(),
            sys.executable,
            "-m",
            "acpw",
            "acp",
            "--backend",
            "beta",
            env=env,
            transport_kwargs={"stderr": None},
            use_unstable_protocol=True,
        ) as (conn, _proc):
            await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="e2e", version="0"))
            loaded_explicit = await conn.load_session(cwd=str(tmp_path), session_id=s_stay)
            assert model_value(loaded_explicit) == "beta/b1"

    asyncio.run(run())


def test_unknown_session_load_and_resume_return_resource_not_found(tmp_path: Path) -> None:
    """客户端引用不存在的会话时必须回 -32002，而不是静默新建一个空会话。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("a", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        with pytest.raises(RequestError) as load_exc:
            await agent.load_session(cwd=str(tmp_path), session_id="acpw-999")
        assert load_exc.value.code == -32002
        with pytest.raises(RequestError) as resume_exc:
            await agent.resume_session(session_id="acpw-999", cwd=str(tmp_path))
        assert resume_exc.value.code == -32002
        assert "acpw-999" in str(resume_exc.value)
        assert not store.list_sessions()[0]
        await agent.shutdown()

    asyncio.run(run())


def test_append_system_prompt_from_cli_precedes_client_system_prompt(tmp_path: Path) -> None:
    """Orca 的 --append-system-prompt-file 内容排在客户端（如 Octop）system_prompt 之前。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent(
        [Backend("a", ["echo"])],
        store,
        append_system_prompt="ORCA-RULES",
    )
    agent.on_connect(_StubClient())
    backend_client = _StubBackendClient()
    init_response = InitializeResponse(
        protocol_version=PROTOCOL_VERSION,
        agent_capabilities=AgentCapabilities(
            session_capabilities=SessionCapabilities(system_prompt=SessionSystemPromptCapabilities()),
        ),
    )
    agent._backend = _StubBackendProc(backend_client, init_response)  # type: ignore[assignment]

    async def run() -> None:
        await agent.new_session(
            cwd=str(tmp_path),
            system_prompt=SystemPrompt(mode="append", content=[TextContentBlock(text="OCTOP-RULES")]),
        )
        passed = backend_client.new_calls[0]["system_prompt"]
        texts = [block.text for block in passed.content]
        assert texts == ["ORCA-RULES", "OCTOP-RULES"]
        await agent.shutdown()

    asyncio.run(run())


def test_initialize_replies_optimistically_when_backend_is_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """后端拉起超过预算时 initialize 也要先回能力，不能把客户端握手卡死。"""
    monkeypatch.setenv("ACPW_INIT_BACKEND_BUDGET", "0.05")
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("slow", ["echo"])], store)
    agent.on_connect(_StubClient())

    async def hang() -> InitializeResponse:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    monkeypatch.setattr(agent, "_spawn_backend_bounded", hang)

    async def run() -> None:
        started = time.monotonic()
        resp = await agent.initialize(protocol_version=PROTOCOL_VERSION)
        assert time.monotonic() - started < 1.0
        assert resp.protocol_version == PROTOCOL_VERSION
        assert resp.agent_info is not None and resp.agent_info.name == "acpw"
        assert resp.agent_capabilities is not None and resp.agent_capabilities.load_session is True
        await agent.shutdown()

    asyncio.run(run())


def test_backend_spawn_failure_returns_readable_acp_error(tmp_path: Path) -> None:
    """后端起不来时，客户端在 session/new 收到带 code 与命令的可读错误，而不是 Internal error。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("broken", [str(tmp_path / "no-such-backend")])], store)
    agent.on_connect(_StubClient())

    async def run() -> None:
        init = await agent.initialize(protocol_version=PROTOCOL_VERSION)
        assert init.agent_info is not None and init.agent_info.name == "acpw"
        with pytest.raises(RequestError) as exc:
            await agent.new_session(cwd=str(tmp_path))
        assert exc.value.code == -32001
        assert "broken" in str(exc.value)
        assert "启动失败" in str(exc.value)
        await agent.shutdown()

    asyncio.run(run())


def test_mode_config_option_exposes_stable_yolo_alias_and_translates_to_native(tmp_path: Path) -> None:
    """对外只暴露 default/yolo；写回时按后端原生 yolo id（如 bypassPermissions）转换。"""
    store = Store(tmp_path / "acpw.db")
    agent = ProxyAgent([Backend("claude", ["echo"])], store)
    agent.on_connect(_StubClient())
    modes = SessionModeState(
        current_mode_id="default",
        available_modes=[
            SessionMode(id="default", name="Default"),
            SessionMode(id="bypassPermissions", name="Bypass Permissions"),
        ],
    )
    mode_option = SessionConfigOptionSelect(
        id="mode",
        name="Mode",
        category="mode",
        type="select",
        current_value="default",
        options=[
            SessionConfigSelectOption(value="default", name="Default"),
            SessionConfigSelectOption(value="bypassPermissions", name="Bypass Permissions"),
        ],
    )
    backend_client = _StubBackendClient(modes=modes, config_options=[mode_option])
    agent._backend = _StubBackendProc(backend_client)  # type: ignore[assignment]

    async def run() -> None:
        created = await agent.new_session(cwd=str(tmp_path))
        opt = next(o for o in created.config_options or [] if getattr(o, "category", None) == "mode")
        assert [o.value for o in opt.options] == ["default", YOLO_MODE_ID]
        assert opt.current_value == "default"

        await agent.set_config_option("mode", created.session_id, YOLO_MODE_ID)
        assert backend_client.config_calls[-1][2] == "bypassPermissions"

        updated = await agent.set_config_option("mode", created.session_id, "default")
        opt = next(o for o in updated.config_options if getattr(o, "category", None) == "mode")
        assert backend_client.config_calls[-1][2] == "default"
        assert opt.current_value == "default"
        await agent.shutdown()

    asyncio.run(run())
