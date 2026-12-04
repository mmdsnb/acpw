from __future__ import annotations

import asyncio
import base64
import http.client
import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from acp.schema import (
    CreateTerminalResponse,
    ReadTextFileResponse,
    TerminalExitStatus,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
)

from acpw.bridge import AcpBridgeDelegate, Bridge
from acpw.config import BridgeConfig


def _post(url: str, payload: dict[str, Any] | list[Any]) -> tuple[int, bytes]:
    req = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except HTTPError as err:
        return err.code, err.read()


class _FakeAcpClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def read_text_file(
        self, session_id: str, path: str, line: int | None = None, limit: int | None = None, **kw: Any
    ) -> ReadTextFileResponse:
        self.calls.append(("read_text_file", (session_id, path, line, limit)))
        return ReadTextFileResponse(content=f"acp-read:{session_id}:{path}:{line}:{limit}")

    async def write_text_file(self, session_id: str, path: str, content: str, **kw: Any) -> None:
        self.calls.append(("write_text_file", (session_id, path, content)))

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kw: Any,
    ) -> CreateTerminalResponse:
        self.calls.append(("create_terminal", (session_id, command, args, cwd)))
        return CreateTerminalResponse(terminal_id="term-1")

    async def wait_for_terminal_exit(self, session_id: str, terminal_id: str, **kw: Any) -> WaitForTerminalExitResponse:
        self.calls.append(("wait_for_terminal_exit", (session_id, terminal_id)))
        return WaitForTerminalExitResponse(exit_code=0)

    async def terminal_output(self, session_id: str, terminal_id: str, **kw: Any) -> TerminalOutputResponse:
        self.calls.append(("terminal_output", (session_id, terminal_id)))
        return TerminalOutputResponse(
            output="hello from acp terminal",
            truncated=False,
            exit_status=TerminalExitStatus(exit_code=0),
        )

    async def release_terminal(self, session_id: str, terminal_id: str, **kw: Any) -> None:
        self.calls.append(("release_terminal", (session_id, terminal_id)))


def test_bridge_requires_valid_token() -> None:
    async def run() -> None:
        bridge = Bridge(BridgeConfig(name="front", host="dummy"))
        try:
            url = await bridge.local_url("acpw-1")
            base = url.rsplit("/", 1)[0]

            # 错误 token 拒绝访问
            code, _ = await asyncio.to_thread(
                _post, f"{base}/wrong-token", {"jsonrpc": "2.0", "id": 1, "method": "ping"}
            )
            assert code == 401

            # 正确 token 放行
            code, body = await asyncio.to_thread(_post, url, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
            assert code == 200
            assert json.loads(body)["result"] == {}

            # 通知返回 202
            code, _ = await asyncio.to_thread(_post, url, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            assert code == 202
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_delegates_to_upstream_acp_when_capable() -> None:
    async def run() -> None:
        fake = _FakeAcpClient()
        delegate = AcpBridgeDelegate(client=fake, can_read=True, can_write=True, can_terminal=True)
        bridge = Bridge(BridgeConfig(name="front", host="dummy"), delegate=delegate)
        try:
            url_1 = await bridge.local_url("acpw-1")
            url_2 = await bridge.local_url("acpw-2")
            assert url_1 != url_2

            # fs_read -> ACP read_text_file，并正确路由到 acpw-1
            code, body = await asyncio.to_thread(
                _post,
                url_1,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "fs_read", "arguments": {"path": "/tmp/a.txt", "line": 3, "limit": 10}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is False
            assert res["content"][0]["text"] == "acp-read:acpw-1:/tmp/a.txt:3:10"

            # fs_write -> ACP write_text_file，路由到 acpw-2
            code, body = await asyncio.to_thread(
                _post,
                url_2,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "fs_write", "arguments": {"path": "/tmp/b.txt", "content": "hi"}},
                },
            )
            assert code == 200
            assert json.loads(body)["result"]["isError"] is False

            # shell -> ACP create_terminal / wait / output / release
            code, body = await asyncio.to_thread(
                _post,
                url_1,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "shell", "arguments": {"command": "echo hi", "cwd": "/tmp"}},
                },
            )
            assert code == 200
            text = json.loads(body)["result"]["content"][0]["text"]
            assert "exit=0" in text
            assert "hello from acp terminal" in text

            assert [name for name, _ in fake.calls] == [
                "read_text_file",
                "write_text_file",
                "create_terminal",
                "wait_for_terminal_exit",
                "terminal_output",
                "release_terminal",
            ]
            assert fake.calls[1][1] == ("acpw-2", "/tmp/b.txt", "hi")
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_local_fallback_and_shell_timeout(tmp_path: Path) -> None:
    async def run() -> None:
        # 上游未声明任何能力，全部降级为本机执行
        delegate = AcpBridgeDelegate(client=None, can_read=False, can_write=False, can_terminal=False)
        bridge = Bridge(BridgeConfig(name="front", host="dummy"), delegate=delegate)
        try:
            url = await bridge.local_url("acpw-1")
            target = tmp_path / "demo.txt"

            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "fs_write", "arguments": {"path": str(target), "content": "l1\nl2\nl3\nl4\n"}},
                },
            )
            assert code == 200
            assert json.loads(body)["result"]["isError"] is False

            # 按行分段读取
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "fs_read", "arguments": {"path": str(target), "line": 2, "limit": 2}},
                },
            )
            assert code == 200
            assert json.loads(body)["result"]["content"][0]["text"] == "l2\nl3\n"

            # fs_list
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "fs_list", "arguments": {"path": str(tmp_path)}},
                },
            )
            assert code == 200
            assert "file\tdemo.txt" in json.loads(body)["result"]["content"][0]["text"]

            # shell 超时能干净终止并返回 isError=True
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "shell", "arguments": {"command": "sleep 5", "timeout": 1}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is True
            assert "timed out" in res["content"][0]["text"]
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_initialize_exposes_instructions() -> None:
    async def run() -> None:
        bridge = Bridge(BridgeConfig(name="front", host="dummy"))
        try:
            url = await bridge.local_url("acpw-1")
            code, body = await asyncio.to_thread(
                _post,
                url,
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            )
            assert code == 200
            result = json.loads(body)["result"]
            assert "用户本机" in result["instructions"]
            assert "确认" in result["instructions"]
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_upstream_approval_timeout_returns_clear_message() -> None:
    class _SlowAcpClient:
        async def write_text_file(self, session_id: str, path: str, content: str, **kw: Any) -> None:
            await asyncio.sleep(5)

    async def run() -> None:
        delegate = AcpBridgeDelegate(client=_SlowAcpClient(), can_write=True, approval_timeout=0.1)
        bridge = Bridge(BridgeConfig(name="front", host="dummy"), delegate=delegate)
        try:
            url = await bridge.local_url("acpw-1")
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "fs_write", "arguments": {"path": "/tmp/x", "content": "hi"}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is True
            assert "尚未确认" in res["content"][0]["text"]
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_feeds_watchdog_on_activity() -> None:
    ticks = 0

    def on_activity() -> None:
        nonlocal ticks
        ticks += 1

    async def run() -> None:
        delegate = AcpBridgeDelegate(client=None, on_activity=on_activity)
        bridge = Bridge(BridgeConfig(name="front", host="dummy"), delegate=delegate)
        try:
            url = await bridge.local_url("acpw-1")
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "shell", "arguments": {"command": "echo ok"}},
                },
            )
            assert code == 200
            assert json.loads(body)["result"]["isError"] is False
            assert ticks >= 2
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_read_allocated_handles_early_process_exit() -> None:
    """ssh 提前退出（如 DNS 失败）时 _read_allocated 应返回 None，不能抛 ProcessLookupError。"""

    async def run() -> None:
        bridge = Bridge(BridgeConfig(name="front", host="dummy"))
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; print('ssh: failed', file=sys.stderr); sys.exit(255)",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        remote = await bridge._read_allocated(proc)
        assert remote is None
        assert proc.returncode == 255

    asyncio.run(run())


def test_bridge_fs_read_returns_image_content_for_images(tmp_path: Path, monkeypatch: Any) -> None:
    """图片文件走本机二进制读取并返回 MCP ImageContent，不经上游 read_text_file；超限报错；SVG 仍走文本。"""
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc``\xf8"
        b"\xff\xff?\x00\x05\xfe\x02\xfe\xa7\x35\x81\x84\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    img_path = tmp_path / "shot.PNG"
    img_path.write_bytes(png_bytes)
    svg_path = tmp_path / "icon.svg"
    svg_path.write_text("<svg/>", encoding="utf-8")

    async def run() -> None:
        fake = _FakeAcpClient()
        delegate = AcpBridgeDelegate(client=fake, can_read=True)
        bridge = Bridge(BridgeConfig(name="front", host="dummy"), delegate=delegate)
        try:
            url = await bridge.local_url("acpw-1")

            # 图片文件返回 MCP ImageContent，且不调用上游 read_text_file
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "fs_read", "arguments": {"path": str(img_path)}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is False
            assert res["content"][0]["type"] == "image"
            assert res["content"][0]["mimeType"] == "image/png"
            assert base64.b64decode(res["content"][0]["data"]) == png_bytes
            assert res["content"][1]["type"] == "text"
            assert "image/png" in res["content"][1]["text"]
            assert fake.calls == []

            # 超出大小上限返回 isError=True
            monkeypatch.setenv("ACPW_BRIDGE_MAX_IMAGE_BYTES", "16")
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "fs_read", "arguments": {"path": str(img_path)}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is True
            assert "image too large" in res["content"][0]["text"]

            # SVG 仍是文本，照常委派给上游 read_text_file
            code, body = await asyncio.to_thread(
                _post,
                url,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "fs_read", "arguments": {"path": str(svg_path)}},
                },
            )
            assert code == 200
            res = json.loads(body)["result"]
            assert res["isError"] is False
            assert res["content"][0]["type"] == "text"
            assert fake.calls == [("read_text_file", ("acpw-1", str(svg_path), None, None))]
        finally:
            await bridge.close()

    asyncio.run(run())


def test_bridge_responses_close_http_connection() -> None:
    """MCP 桥响应显式返回 Connection: close，避免客户端经 SSH 隧道复用服务端已回收的空闲连接。"""

    def send_keep_alive_requests(url: str) -> list[tuple[int, str | None, bool]]:
        parsed = urlparse(url)
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port, timeout=5)
        results: list[tuple[int, str | None, bool]] = []
        try:
            for req_id in (1, 2):
                payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "ping"}).encode()
                conn.request(
                    "POST",
                    parsed.path,
                    body=payload,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                body = resp.read()
                assert json.loads(body)["result"] == {}
                results.append((resp.status, resp.getheader("connection"), resp.will_close))
        finally:
            conn.close()
        return results

    async def run() -> None:
        bridge = Bridge(BridgeConfig(name="front", host="dummy"))
        try:
            url = await bridge.local_url("acpw-1")
            results = await asyncio.to_thread(send_keep_alive_requests, url)
            assert len(results) == 2
            for status, conn_hdr, will_close in results:
                assert status == 200
                assert (conn_hdr or "").lower() == "close"
                assert will_close is True
        finally:
            await bridge.close()

    asyncio.run(run())
