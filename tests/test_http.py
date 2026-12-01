from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, connect_to_agent
from acp.http.client import create_http_stream
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    Implementation,
    RequestPermissionResponse,
    TextContentBlock,
)

from acpw.config import Backend, save_backends

FIXTURES = Path(__file__).parent / "fixtures"


class ProbeClient:
    def __init__(self) -> None:
        self.updates: list[Any] = []

    def on_connect(self, conn: Any) -> None:
        pass

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self.updates.append(update)

    async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kw: Any):
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise AssertionError("http server did not start")


def test_http_end_to_end(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    save_backends(cfg, [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])])
    port = _free_port()
    env = {**os.environ, "ACPW_HOME": str(tmp_path), "ACPW_CONFIG": str(cfg)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "acpw", "http", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_port(port)
        client = ProbeClient()

        async def run() -> tuple[str, Any, list[Any]]:
            stream = create_http_stream(f"http://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="probe", version="0"))
                session = await conn.new_session(cwd=str(tmp_path))
                resp = await conn.prompt(session.session_id, [TextContentBlock(text="hi")])
                return session.session_id, resp, list(client.updates)
            finally:
                await stream.close()

        sid, resp, updates = asyncio.run(run())

        assert sid.startswith("acpw-")
        assert resp.stop_reason == "end_turn"
        texts = [u.content.text for u in updates if getattr(u, "content", None) is not None]
        assert "echo: hi" in texts
        assert any(getattr(u, "session_update", "") == "tool_call" for u in updates)
    finally:
        proc.terminate()
        proc.wait(10)
