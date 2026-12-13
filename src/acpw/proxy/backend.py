from __future__ import annotations

import os
import time
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any, cast

from acp import spawn_agent_process
from acp.exceptions import RequestError
from acp.interfaces import Client
from acp.schema import (
    CreateElicitationResponse,
    CreateTerminalResponse,
    DeniedOutcome,
    InitializeResponse,
    KillTerminalResponse,
    MessageMcpResponse,
    ReadTextFileResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
    WriteTextFileResponse,
)

if TYPE_CHECKING:
    from acpw.proxy.agent import ProxyAgent


class BackendProcess:
    """一个后端 ACP agent 子进程及其连接。"""

    def __init__(self, cmd: list[str], proxy: ProxyAgent) -> None:
        self._cmd = cmd
        self._proxy = proxy
        self._stack: AsyncExitStack | None = None
        self.conn: Any = None
        self.proc: Any = None
        self.init_response: InitializeResponse | None = None
        self.last_activity = time.monotonic()
        self.env: dict[str, str] | None = None

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    @property
    def client(self) -> Any:
        assert self.conn is not None, "backend not started"
        return self.conn

    async def start(self, init_kwargs: dict[str, Any]) -> InitializeResponse:
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        env = dict(self.env if self.env is not None else os.environ)
        env["ACPW_PID"] = str(os.getpid())
        env["ACPW_HOME"] = str(self._proxy._store.path.parent)
        self.conn, self.proc = await self._stack.enter_async_context(
            # SDK 默认只继承裁剪过的环境变量，后端需要完整环境（PATH、API key 等）
            spawn_agent_process(
                lambda _c: cast(Client, BackendClient(self._proxy, self)),
                *self._cmd,
                env=env,
                use_unstable_protocol=self._proxy._unstable,
            )
        )
        self.init_response = await self.conn.initialize(**init_kwargs)
        self.touch()
        return self.init_response

    async def stop(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
        self.conn = None
        self.proc = None


class BackendClient:
    """Client 侧：面向后端 agent，把反向请求转给真实客户端。"""

    def __init__(self, proxy: ProxyAgent, owner: BackendProcess | None = None) -> None:
        self.p = proxy
        self.owner = owner
        self.conn = None

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    def _v(self, bsid: str) -> str:
        vsid = self.p._b2v.get(bsid)
        if vsid is None:
            # ACP 规范将 -32000 保留给 AuthRequired，代理内部错误一律使用 -32001 避免客户端误判为鉴权过期
            raise RequestError(-32001, f"unknown or closed session: {bsid}")
        return vsid

    def _client(self) -> Any:
        if self.p._client is None:
            raise RequestError(-32001, "client not connected")
        return self.p._client

    def _touch(self) -> None:
        if self.owner is not None:
            self.owner.touch()

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self._touch()
        await self.p.forward_update(session_id, update)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: Any, **kw: Any
    ) -> RequestPermissionResponse:
        self._touch()
        vsid = self.p._b2v.get(session_id)
        if vsid is None:
            return RequestPermissionResponse(outcome=DeniedOutcome())
        return await self.p.forward_permission(vsid, tool_call, options)

    async def read_text_file(
        self, session_id: str, path: str, line: int | None = None, limit: int | None = None, **kw: Any
    ) -> ReadTextFileResponse:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().read_text_file(vsid, path, line=line, limit=limit, **kw)

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kw: Any
    ) -> WriteTextFileResponse | None:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().write_text_file(vsid, path, content, **kw)

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: Any = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kw: Any,
    ) -> CreateTerminalResponse:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().create_terminal(
            vsid, command, args=args, env=env, cwd=cwd, output_byte_limit=output_byte_limit, **kw
        )

    async def terminal_output(self, session_id: str, terminal_id: str, **kw: Any) -> TerminalOutputResponse:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().terminal_output(vsid, terminal_id, **kw)

    async def wait_for_terminal_exit(self, session_id: str, terminal_id: str, **kw: Any) -> WaitForTerminalExitResponse:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().wait_for_terminal_exit(vsid, terminal_id, **kw)

    async def kill_terminal(self, session_id: str, terminal_id: str, **kw: Any) -> KillTerminalResponse | None:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().kill_terminal(vsid, terminal_id, **kw)

    async def release_terminal(self, session_id: str, terminal_id: str, **kw: Any) -> ReleaseTerminalResponse | None:
        self._touch()
        vsid = self._v(session_id)
        return await self._client().release_terminal(vsid, terminal_id, **kw)

    async def create_elicitation(self, message: str, mode: Any, **kw: Any) -> CreateElicitationResponse:
        self._touch()
        bsid = getattr(mode, "session_id", None)
        if bsid is not None:
            mode = mode.model_copy(update={"session_id": self._v(bsid)})
        return cast(CreateElicitationResponse, await self._client().create_elicitation(message, mode, **kw))

    async def complete_elicitation(self, elicitation_id: str, **kw: Any) -> None:
        self._touch()
        if self.p._client is not None:
            await self.p._client.complete_elicitation(elicitation_id, **kw)

    async def auth_status_update(self, state: str, accounts: Any = None, **kw: Any) -> None:
        self._touch()
        if self.p._client is not None:
            await self.p._client.auth_status_update(state, accounts=accounts, **kw)

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **kw: Any,
    ) -> MessageMcpResponse:
        self._touch()
        vsid = self._v(session_id) if session_id is not None else None
        scoped_tcid = (
            self.p.scope_tool_call_id(vsid, tool_call_id)
            if vsid is not None and tool_call_id is not None
            else tool_call_id
        )
        return cast(
            MessageMcpResponse,
            await self._client().mcp_message(
                server_id=server_id,
                request_id=request_id,
                method=method,
                params=params,
                session_id=vsid,
                tool_call_id=scoped_tcid,
                **kw,
            ),
        )

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._touch()
        return cast(dict[str, Any], await self._client().ext_method(method, params))

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        self._touch()
        if self.p._client is not None:
            await self.p._client.ext_notification(method, params)
