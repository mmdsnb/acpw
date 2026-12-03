"""进程内 MCP 桥：把本机 fs/shell 通过反向 SSH 隧道暴露给远程后端。

生命周期跟随宿主进程（acpw）：端口与 URL 只在内存中，凭 process 内的
HTTP server + `ssh -R 0:...` 子进程持有，不做状态文件。
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from acp.schema import HttpMcpServer

from acpw import __version__
from acpw.config import BridgeConfig
from acpw.log import log

MAX_OUTPUT = 60000
ALLOCATED = re.compile(r"Allocated port (\d+) for remote forward")
START_TIMEOUT = 20.0

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fs_read",
        "description": (
            "读取用户本机（remote host）上的文本文件，返回文件内容。"
            "这是用户真实的本地文件系统，用户提到的文件都在这台机器上，"
            "请优先使用本工具而不是你自己机器上的 read/shell 工具。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "绝对路径"},
                "limit": {"type": "integer", "description": "最多读取字节数，默认 200000"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "fs_write",
        "description": "把文本写入用户本机（remote host）上的文件。用户要求修改本地文件时必须使用本工具。",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "fs_list",
        "description": "列出用户本机（remote host）目录内容。",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "绝对路径"}},
            "required": ["path"],
        },
    },
    {
        "name": "shell",
        "description": (
            "在用户本机（remote host）上执行 shell 命令并返回 stdout/stderr/退出码。"
            "这是用户真实机器的终端，用户要求执行的命令应优先使用本工具，而不是你自己机器上的命令工具。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string", "description": "可选工作目录"},
                "timeout": {"type": "integer", "description": "秒，默认 30"},
            },
            "required": ["command"],
        },
    },
]


def _clip(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + f"\n...[truncated {len(text) - MAX_OUTPUT} chars]"


def _call_tool(name: str, args: dict[str, Any]) -> str:
    if name == "fs_read":
        path = str(args.get("path", ""))
        limit = int(args.get("limit") or 200000)
        with open(path, encoding="utf-8", errors="replace") as f:
            return _clip(f.read(limit))
    if name == "fs_write":
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"wrote {len(content)} chars to {path}"
    if name == "fs_list":
        path = str(args.get("path", ""))
        rows = []
        for entry in sorted(os.scandir(path), key=lambda e: e.name):
            kind = "dir" if entry.is_dir() else "file"
            size = "" if entry.is_dir() else f" {entry.stat().st_size}"
            rows.append(f"{kind}\t{entry.name}{size}")
        return _clip("\n".join(rows) or "(empty)")
    if name == "shell":
        cmd = str(args.get("command", ""))
        cwd = args.get("cwd") or None
        timeout = int(args.get("timeout") or 30)
        proc = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return _clip(f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    raise ValueError(f"unknown tool {name}")


def _handle(msg: dict[str, Any], server_name: str) -> dict[str, Any] | None:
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
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            text = _call_tool(str(params.get("name", "")), params.get("arguments") or {})
            result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"method not found: {method}"}}


def _make_http_server(server_name: str) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict[str, Any] | list[Any] | None, session: str | None = None) -> None:
            body = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if session:
                self.send_header("Mcp-Session-Id", session)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/mcp":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            session = self.headers.get("Mcp-Session-Id") or f"acpw-{server_name}"
            try:
                msg = json.loads(raw)
            except ValueError:
                self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                return
            messages = msg if isinstance(msg, list) else [msg]
            responses = [r for r in (_handle(m, server_name) for m in messages if isinstance(m, dict)) if r is not None]
            if not responses:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.send_header("Mcp-Session-Id", session)
                self.end_headers()
                return
            self._send(200, responses[0] if not isinstance(msg, list) else responses, session)

        def do_GET(self) -> None:
            # 无服务器主动消息；拒绝 SSE 长连接
            self._send(405, {"error": "GET not supported"})

        def do_DELETE(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.environ.get("ACPW_DEBUG"):
                log(f"[bridge] {fmt % args}")

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


_LIBC: Any = None
try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:  # 非 Linux 或受限环境：不做 pdeathsig，仅靠正常 shutdown
    pass


def _die_with_parent() -> None:
    if _LIBC is not None:
        _LIBC.prctl(1, int(signal.SIGTERM))  # PR_SET_PDEATHSIG


_PREEXEC = _die_with_parent if _LIBC is not None and sys.platform.startswith("linux") else None


def _stop_server(server: ThreadingHTTPServer, thread: threading.Thread | None) -> None:
    server.shutdown()
    server.server_close()
    if thread is not None:
        thread.join(timeout=2)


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


class Bridge:
    """一个后端对应的桥：本地 MCP HTTP server（:0）+ 反向 ssh 隧道（-R 0:...）。

    URL 仅在内存中维护；隧道进程按需启动，宿主退出时随进程组/pdeathsig 一并结束。
    """

    def __init__(self, spec: BridgeConfig) -> None:
        self._spec = spec
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self._url: str | None = None
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return self._spec.name

    async def mcp_server(self) -> HttpMcpServer | None:
        url = await self._ensure()
        if url is None:
            return None
        return HttpMcpServer(name=self._spec.name, url=url, headers=[])

    async def close(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _ensure(self) -> str | None:
        async with self._lock:
            if self._url is not None and self._proc is not None and self._proc.returncode is None:
                return self._url
            await self._stop_locked()
            return await self._start_locked()

    async def _start_locked(self) -> str | None:
        server = _make_http_server(f"acpw-{self._spec.name}")
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, name=f"acpw-bridge-{self._spec.name}", daemon=True)
        thread.start()
        args = [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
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
                preexec_fn=_PREEXEC,
            )
        except OSError as exc:
            log(f"bridge {self._spec.name}: cannot launch ssh: {exc}")
            _stop_server(server, thread)
            return None
        remote = await self._read_allocated(proc)
        if remote is None:
            _stop_server(server, thread)
            return None
        self._server, self._thread, self._proc = server, thread, proc
        self._drain = asyncio.create_task(_drain_stderr(proc))
        self._url = f"http://127.0.0.1:{remote}/mcp"
        log(f"bridge {self._spec.name}: {self._url} -> {self._spec.host} (local :{port})")
        return self._url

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
            proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        return remote

    async def _stop_locked(self) -> None:
        proc, self._proc = self._proc, None
        self._url = None
        if self._drain is not None:
            self._drain.cancel()
            with contextlib.suppress(BaseException):
                await self._drain
            self._drain = None
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        server, thread = self._server, self._thread
        self._server, self._thread = None, None
        if server is not None:
            _stop_server(server, thread)
