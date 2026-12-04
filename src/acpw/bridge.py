"""进程内 MCP 桥：通过反向 SSH 隧道向远程后端暴露本机 fs/shell，并优先翻译为上游 ACP 调用。

设计要点：
- 生命周期跟随宿主进程（acpw），端口与随机 token 仅存在于内存中，不落状态文件。
- 每个会话分配独立随机路径 token（/mcp/<token>），同时完成鉴权与 session_id 路由。
- 上游 ACP 客户端声明了 fs/terminal 能力时，优先翻译为上游的 read_text_file / write_text_file /
  create_terminal 等反向调用；未声明或协议无对应方法（如 fs_list、二进制图片读取）时降级为本机执行。
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import itertools
import json
import os
import re
import secrets
import signal
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import uvicorn
from acp.schema import HttpMcpServer
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from acpw import __version__
from acpw.config import Backend, BridgeConfig
from acpw.log import log

MAX_OUTPUT = 60000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = 10 * 1024 * 1024
_IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
ALLOCATED = re.compile(r"Allocated port (\d+) for remote forward")
START_TIMEOUT = 20.0
DEFAULT_APPROVAL_TIMEOUT = 25.0
ACTIVITY_HEARTBEAT_INTERVAL = 2.0
HTTP_KEEP_ALIVE_TIMEOUT = 120

BRIDGE_INSTRUCTIONS = (
    "你正运行在与用户隔离的远端环境中，用户的真实项目文件和终端位于用户本机。"
    "本 MCP 服务是代理到用户本机环境的工具桥（写文件或执行命令可能会由上游客户端弹窗等待用户确认）。"
    "读写用户工作区文件或执行用户环境命令时，必须优先使用本服务的 fs_read / fs_write / fs_list / shell，"
    "不要误用你自身所在远端机器的本地文件或终端工具。"
    "若工具返回等待用户确认超时或被拒绝，请直接告知用户，不要盲目重试。"
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fs_read",
        "description": (
            "读取用户本机上的文本或图片文件（支持 png/jpg/jpeg/gif/webp/bmp，图片以 MCP ImageContent 返回）。"
            "用户的真实工作区文件位于用户本机，请优先使用本工具而不是你所在远端机器的本地读文件工具。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "用户本机上的绝对路径"},
                "line": {"type": "integer", "description": "可选起始行号（从 1 开始）"},
                "limit": {"type": "integer", "description": "可选最多读取行数"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "fs_write",
        "description": (
            "把文本写入用户本机上的文件（可能触发客户端人工确认审批）。用户要求修改其工作区文件时必须使用本工具。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "fs_list",
        "description": "列出用户本机上的目录内容。",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "用户本机上的绝对路径"}},
            "required": ["path"],
        },
    },
    {
        "name": "shell",
        "description": (
            "在用户本机上执行 shell 命令并返回退出码与输出（可能触发客户端人工确认审批）。"
            "用户要求在其项目或本机环境执行命令时，必须优先使用本工具而不是你所在远端机器的终端工具。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string", "description": "可选工作目录（用户本机路径）"},
                "timeout": {"type": "integer", "description": "秒，默认 30"},
            },
            "required": ["command"],
        },
    },
]


@dataclass(frozen=True)
class AcpBridgeDelegate:
    """把远端 MCP 工具调用翻译给上游 ACP 客户端所需的最小能力视图。"""

    client: Any
    can_read: bool = False
    can_write: bool = False
    can_terminal: bool = False
    on_activity: Callable[[], None] | None = None
    approval_timeout: float | None = None


def _approval_timeout(delegate: AcpBridgeDelegate | None) -> float:
    if delegate is not None and delegate.approval_timeout is not None:
        return delegate.approval_timeout
    return float(os.environ.get("ACPW_BRIDGE_RPC_TIMEOUT", str(DEFAULT_APPROVAL_TIMEOUT)))


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + f"\n...[truncated {len(text) - MAX_OUTPUT} chars]"


def _max_image_bytes() -> int:
    raw = os.environ.get("ACPW_BRIDGE_MAX_IMAGE_BYTES")
    if not raw:
        return MAX_IMAGE_BYTES
    try:
        return max(1, int(raw))
    except ValueError:
        return MAX_IMAGE_BYTES


def _image_mime_type(path: str) -> str | None:
    _, ext = os.path.splitext(path)
    return _IMAGE_MIME_TYPES.get(ext.lower())


def _read_local_image(path: str, mime_type: str) -> list[dict[str, Any]]:
    limit = _max_image_bytes()
    size = os.path.getsize(path)
    if size > limit:
        raise ValueError(f"image too large ({size} bytes > {limit} bytes): {path}")
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"image too large (> {limit} bytes): {path}")
    encoded = base64.b64encode(data).decode("ascii")
    return [
        {"type": "image", "data": encoded, "mimeType": mime_type},
        {"type": "text", "text": f"image: {path} ({mime_type}, {len(data)} bytes)"},
    ]


def _text_content(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}]


def _read_local_file(path: str, line: int | None, limit: int | None) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        if line is None and limit is None:
            return _clip(f.read(MAX_OUTPUT + 1))
        start = max(0, (line or 1) - 1)
        stop = start + limit if limit is not None else None
        selected = "".join(itertools.islice(f, start, stop))
        return _clip(selected)


def _write_local_file(path: str, content: str) -> str:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"wrote {len(content)} chars to {path}"


def _list_local_dir(path: str) -> str:
    rows = []
    for entry in sorted(os.scandir(path), key=lambda e: e.name):
        kind = "dir" if entry.is_dir() else "file"
        size = "" if entry.is_dir() else f" {entry.stat().st_size}"
        rows.append(f"{kind}\t{entry.name}{size}")
    return _clip("\n".join(rows) or "(empty)")


def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
            return
    with contextlib.suppress(ProcessLookupError):
        proc.kill()


async def _run_local_shell(cmd: str, cwd: str | None, timeout: int) -> str:
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(sys.platform != "win32"),
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        _kill_process_tree(proc)
        with contextlib.suppress(Exception):
            await proc.wait()
        raise TimeoutError(f"command timed out after {timeout}s") from None
    except asyncio.CancelledError:
        _kill_process_tree(proc)
        with contextlib.suppress(Exception):
            await proc.wait()
        raise
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    return _clip(f"exit={proc.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")


async def _await_upstream_rpc(coro: Any, timeout: float, action: str) -> Any:
    """等待上游 ACP 客户端响应（可能含人工审批）；超时给出明确可理解的未确认提示。"""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except TimeoutError:
        raise TimeoutError(
            f"等待上游客户端确认或响应超时（{timeout:.0f}s，操作：{action}；用户可能尚未确认），"
            "请直接告知用户需要确认，不要自动重复重试"
        ) from None


async def _run_acp_shell(delegate: AcpBridgeDelegate, session_id: str, cmd: str, cwd: str | None, timeout: int) -> str:
    exe, flag = ("cmd", "/c") if sys.platform == "win32" else ("sh", "-c")
    rpc_timeout = _approval_timeout(delegate)
    term = await _await_upstream_rpc(
        delegate.client.create_terminal(session_id, exe, args=[flag, cmd], cwd=cwd, output_byte_limit=MAX_OUTPUT),
        rpc_timeout,
        "shell",
    )
    try:
        timed_out = False
        exit_res = None
        try:
            exit_res = await asyncio.wait_for(
                delegate.client.wait_for_terminal_exit(session_id, term.terminal_id), timeout=timeout
            )
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(Exception):
                await delegate.client.kill_terminal(session_id, term.terminal_id)
        out = await _await_upstream_rpc(
            delegate.client.terminal_output(session_id, term.terminal_id), rpc_timeout, "shell output"
        )
        if timed_out:
            return _clip(f"timeout after {timeout}s\noutput:\n{out.output}")
        code = (
            exit_res.exit_code
            if exit_res is not None and exit_res.exit_code is not None
            else (out.exit_status.exit_code if out.exit_status is not None else None)
        )
        return _clip(f"exit={code}\noutput:\n{out.output}")
    finally:
        with contextlib.suppress(Exception):
            await delegate.client.release_terminal(session_id, term.terminal_id)


async def _heartbeat(cb: Callable[[], None], interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        cb()


async def _call_tool(
    name: str,
    args: dict[str, Any],
    *,
    session_id: str | None = None,
    delegate: AcpBridgeDelegate | None = None,
) -> list[dict[str, Any]]:
    if name == "fs_read":
        path = str(args.get("path", ""))
        mime = _image_mime_type(path)
        if mime is not None:
            # ACP fs/read_text_file 仅支持 UTF-8 文本；图片直接本机按二进制读并以 MCP ImageContent 返回
            return await asyncio.to_thread(_read_local_image, path, mime)
        line = int(args["line"]) if args.get("line") is not None else None
        limit = int(args["limit"]) if args.get("limit") is not None else None
        if delegate is not None and session_id is not None and delegate.can_read:
            resp = await _await_upstream_rpc(
                delegate.client.read_text_file(session_id, path, line=line, limit=limit),
                _approval_timeout(delegate),
                "fs_read",
            )
            return _text_content(_clip(resp.content))
        return _text_content(await asyncio.to_thread(_read_local_file, path, line, limit))

    if name == "fs_write":
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        if delegate is not None and session_id is not None and delegate.can_write:
            await _await_upstream_rpc(
                delegate.client.write_text_file(session_id, path, content),
                _approval_timeout(delegate),
                "fs_write",
            )
            return _text_content(f"wrote {len(content)} chars to {path}")
        return _text_content(await asyncio.to_thread(_write_local_file, path, content))

    if name == "fs_list":
        path = str(args.get("path", ""))
        return _text_content(await asyncio.to_thread(_list_local_dir, path))

    if name == "shell":
        cmd = str(args.get("command", ""))
        cwd = str(args["cwd"]) if args.get("cwd") else None
        timeout = max(1, int(args.get("timeout") or 30))
        if delegate is not None and session_id is not None and delegate.can_terminal:
            return _text_content(await _run_acp_shell(delegate, session_id, cmd, cwd, timeout))
        return _text_content(await _run_local_shell(cmd, cwd, timeout))

    raise ValueError(f"unknown tool {name}")


async def _call_tool_with_activity(
    name: str,
    args: dict[str, Any],
    *,
    session_id: str | None = None,
    delegate: AcpBridgeDelegate | None = None,
    heartbeat_interval: float = ACTIVITY_HEARTBEAT_INTERVAL,
) -> list[dict[str, Any]]:
    cb = delegate.on_activity if delegate is not None else None
    if cb is not None:
        cb()
    hb = asyncio.create_task(_heartbeat(cb, heartbeat_interval)) if cb is not None else None
    try:
        return await _call_tool(name, args, session_id=session_id, delegate=delegate)
    finally:
        if hb is not None:
            hb.cancel()
            with contextlib.suppress(BaseException):
                await hb
        if cb is not None:
            cb()


async def _handle(
    msg: dict[str, Any],
    server_name: str,
    *,
    session_id: str | None = None,
    delegate: AcpBridgeDelegate | None = None,
) -> dict[str, Any] | None:
    method = msg.get("method")
    msg_id = msg.get("id")
    if msg_id is None:
        return None
    if method == "initialize":
        proto = (msg.get("params") or {}).get("protocolVersion") or "2025-03-26"
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": server_name, "version": __version__},
                "instructions": BRIDGE_INSTRUCTIONS,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            content = await _call_tool_with_activity(
                str(params.get("name", "")),
                params.get("arguments") or {},
                session_id=session_id,
                delegate=delegate,
            )
            result: dict[str, Any] = {"content": content, "isError": False}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"method not found: {method}"}}


def _make_asgi_app(
    server_name: str,
    tokens: dict[str, str | None],
    get_delegate: Any,
) -> Starlette:
    async def _handle_request(request: Request) -> Response:
        token = request.path_params.get("token", "")
        if token not in tokens:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if request.method == "GET":
            return JSONResponse({"error": "GET not supported"}, status_code=405)
        if request.method == "DELETE":
            return Response(status_code=200)

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_BODY_BYTES:
                    return JSONResponse({"error": "payload too large"}, status_code=413)
            except ValueError:
                return JSONResponse({"error": "invalid content-length"}, status_code=400)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return JSONResponse({"error": "payload too large"}, status_code=413)

        mcp_session = request.headers.get("Mcp-Session-Id") or f"acpw-{server_name}"
        try:
            msg = json.loads(raw)
        except ValueError:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}},
                status_code=400,
            )

        session_id = tokens[token]
        delegate = get_delegate()
        messages = msg if isinstance(msg, list) else [msg]
        responses: list[dict[str, Any]] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            resp = await _handle(item, server_name, session_id=session_id, delegate=delegate)
            if resp is not None:
                responses.append(resp)

        if not responses:
            return Response(status_code=202, headers={"Mcp-Session-Id": mcp_session})
        payload: Any = responses if isinstance(msg, list) else responses[0]
        return JSONResponse(payload, status_code=200, headers={"Mcp-Session-Id": mcp_session})

    async def mcp_endpoint(request: Request) -> Response:
        resp = await _handle_request(request)
        # 经 SSH -R 反向隧道时禁用 HTTP/1.1 Keep-Alive：避免客户端（如 Go net/http）复用已被服务端
        # 空闲回收的半开连接发 POST（不会自动重试）而触发 "server closed idle connection" / EOF。
        resp.headers["Connection"] = "close"
        return resp

    return Starlette(routes=[Route("/mcp/{token:str}", mcp_endpoint, methods=["POST", "GET", "DELETE"])])


_LIBC: Any = None
try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:  # 非 Linux 或受限环境：不做 pdeathsig，仅靠正常 shutdown
    pass


def _die_with_parent() -> None:
    if _LIBC is not None:
        _LIBC.prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG


_PREEXEC = _die_with_parent if _LIBC is not None and sys.platform.startswith("linux") else None


async def _drain_stderr(proc: asyncio.subprocess.Process) -> None:
    stderr = proc.stderr
    assert stderr is not None
    while True:
        line = await stderr.readline()
        if not line:
            return
        text = line.decode(errors="replace").rstrip()
        if text:
            log(f"bridge ssh: {text}")


class _EmbeddedHttpServer:
    """运行在宿主同一 asyncio 事件循环内的轻量 ASGI HTTP server（零额外线程，无阻塞关闭）。"""

    def __init__(self, app: Starlette) -> None:
        self._app = app
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None
        self.port: int = 0

    async def start(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        self.port = int(sock.getsockname()[1])

        class _NoSignalServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                return

        cfg = uvicorn.Config(
            self._app,
            lifespan="off",
            access_log=False,
            log_level="critical",
            timeout_keep_alive=HTTP_KEEP_ALIVE_TIMEOUT,
        )
        server = _NoSignalServer(cfg)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if task.done():
                with contextlib.suppress(OSError):
                    sock.close()
                task.result()  # 向上抛出启动异常
                raise RuntimeError("bridge http server exited before starting")
            await asyncio.sleep(0.005)
        self._server = server
        self._task = task
        return self.port

    async def stop(self) -> None:
        server, task = self._server, self._task
        self._server = None
        self._task = None
        if server is not None:
            server.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task


class Bridge:
    """一个后端对应的桥：本机异步 MCP HTTP server（:0）+ 反向 ssh 隧道（-R 0:...）。

    URL 与随机 token 仅在内存中维护；宿主退出时随 shutdown / pdeathsig 一并结束。
    """

    def __init__(self, spec: BridgeConfig, delegate: AcpBridgeDelegate | None = None) -> None:
        self._spec = spec
        self._delegate = delegate
        self._http: _EmbeddedHttpServer | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self._remote_port: int | None = None
        self._tokens: dict[str, str | None] = {}
        self._session_tokens: dict[str | None, str] = {}
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def public_url(self) -> str | None:
        """用于日志与诊断展示的脱敏地址（不含 token）。"""
        if self._remote_port is None:
            return None
        return f"http://127.0.0.1:{self._remote_port}/mcp"

    def set_delegate(self, delegate: AcpBridgeDelegate | None) -> None:
        self._delegate = delegate

    def _token_for(self, session_id: str | None) -> str:
        existing = self._session_tokens.get(session_id)
        if existing is not None:
            return existing
        token = secrets.token_urlsafe(24)
        self._session_tokens[session_id] = token
        self._tokens[token] = session_id
        return token

    def revoke_session(self, session_id: str) -> None:
        token = self._session_tokens.pop(session_id, None)
        if token is not None:
            self._tokens.pop(token, None)

    async def start_local_only(self) -> int:
        """仅启动本地异步 MCP HTTP 服务（无 SSH 隧道），便于测试与内网直连扩展。"""
        async with self._lock:
            if self._http is not None:
                return self._http.port
            app = _make_asgi_app(f"acpw-{self._spec.name}", self._tokens, lambda: self._delegate)
            http = _EmbeddedHttpServer(app)
            port = await http.start()
            self._http = http
            return port

    async def local_url(self, session_id: str | None = None) -> str:
        port = await self.start_local_only()
        token = self._token_for(session_id)
        return f"http://127.0.0.1:{port}/mcp/{token}"

    async def mcp_server(self, session_id: str | None = None) -> HttpMcpServer | None:
        remote = await self._ensure()
        if remote is None:
            return None
        token = self._token_for(session_id)
        return HttpMcpServer(name=self._spec.name, url=f"http://127.0.0.1:{remote}/mcp/{token}", headers=[])

    async def close(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _ensure(self) -> int | None:
        async with self._lock:
            if self._remote_port is not None and self._proc is not None and self._proc.returncode is None:
                return self._remote_port
            await self._stop_locked()
            return await self._start_locked()

    async def _start_locked(self) -> int | None:
        app = _make_asgi_app(f"acpw-{self._spec.name}", self._tokens, lambda: self._delegate)
        http = _EmbeddedHttpServer(app)
        try:
            port = await http.start()
        except Exception as exc:
            log(f"bridge {self._spec.name}: cannot start local http server: {exc!r}")
            return None

        args = [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "LogLevel=INFO",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-R",
            f"0:127.0.0.1:{port}",
            *self._spec.options,
            self._spec.host,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "LC_ALL": "C"},
                preexec_fn=_PREEXEC,
            )
        except OSError as exc:
            log(f"bridge {self._spec.name}: cannot launch ssh: {exc}")
            await http.stop()
            return None
        remote = await self._read_allocated(proc)
        if remote is None:
            await http.stop()
            return None
        self._http, self._proc = http, proc
        self._drain = asyncio.create_task(_drain_stderr(proc))
        self._remote_port = remote
        log(f"bridge {self._spec.name}: {self.public_url}/*** -> {self._spec.host} (local :{port})")
        return remote

    async def _read_allocated(self, proc: asyncio.subprocess.Process) -> int | None:
        stderr = proc.stderr
        assert stderr is not None

        async def read() -> int | None:
            while True:
                line = await stderr.readline()
                if not line:
                    return None
                text = line.decode(errors="replace").rstrip()
                match = ALLOCATED.search(text)
                if match:
                    return int(match.group(1))
                if text:
                    log(f"bridge ssh: {text}")

        try:
            remote = await asyncio.wait_for(read(), timeout=START_TIMEOUT)
        except TimeoutError:
            log(f"bridge {self._spec.name}: ssh reported no forwarded port within {START_TIMEOUT:.0f}s")
            remote = None
        if remote is None:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        return remote

    async def _stop_locked(self) -> None:
        proc, self._proc = self._proc, None
        self._remote_port = None
        if self._drain is not None:
            self._drain.cancel()
            with contextlib.suppress(BaseException):
                await self._drain
            self._drain = None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        http, self._http = self._http, None
        if http is not None:
            await http.stop()
        self._tokens.clear()
        self._session_tokens.clear()


class BridgePool:
    """管理多个后端的桥实例，使 ProxyAgent 不必直接持有隧道细节。"""

    def __init__(self) -> None:
        self._bridges: dict[str, Bridge] = {}
        self._delegate: AcpBridgeDelegate | None = None

    def set_delegate(self, delegate: AcpBridgeDelegate | None) -> None:
        self._delegate = delegate
        for bridge in self._bridges.values():
            bridge.set_delegate(delegate)

    async def mcp_server(self, backend: Backend, session_id: str) -> HttpMcpServer | None:
        if backend.bridge is None:
            return None
        bridge = self._bridges.get(backend.name)
        if bridge is None:
            bridge = Bridge(backend.bridge, delegate=self._delegate)
            self._bridges[backend.name] = bridge
        entry = await bridge.mcp_server(session_id)
        if entry is None:
            log(f"bridge {bridge.name} for backend {backend.name} unavailable; continuing without it")
        return entry

    def revoke_session(self, session_id: str) -> None:
        for bridge in self._bridges.values():
            bridge.revoke_session(session_id)

    async def close(self, name: str) -> None:
        bridge = self._bridges.pop(name, None)
        if bridge is not None:
            try:
                await bridge.close()
            except Exception as exc:  # 清理阶段尽力而为
                log(f"bridge {name} close failed: {exc!r}")

    async def close_all(self) -> None:
        for name in list(self._bridges):
            await self.close(name)
