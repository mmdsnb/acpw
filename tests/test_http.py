from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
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
from acp.ws.client import create_websocket_stream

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

    def texts(self) -> list[str]:
        return [u.content.text for u in self.updates if getattr(u, "content", None) is not None]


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


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        parts = stat_path.read_text().split()
        if len(parts) > 2 and parts[2] == "Z":
            return False
    return True


def _wait_pid_gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


@contextlib.contextmanager
def _http_server(tmp_path: Path, backends: list[Backend], *, backend: str | None = None) -> Iterator[int]:
    cfg = tmp_path / "config.toml"
    save_backends(cfg, backends)
    port = _free_port()
    env = {**os.environ, "ACPW_HOME": str(tmp_path), "ACPW_CONFIG": str(cfg)}
    cmd = [sys.executable, "-m", "acpw", "http", "--port", str(port)]
    if backend is not None:
        cmd.extend(["--backend", backend])
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_port(port)
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_http_end_to_end(tmp_path: Path) -> None:
    backends = [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])]
    with _http_server(tmp_path, backends) as port:
        client = ProbeClient()

        async def run() -> tuple[str, Any, list[str], list[Any]]:
            stream = create_http_stream(f"http://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="probe", version="0"))
                session = await conn.new_session(cwd=str(tmp_path))
                resp = await conn.prompt(session.session_id, [TextContentBlock(text="hi")])
                return session.session_id, resp, client.texts(), list(client.updates)
            finally:
                await stream.close()

        sid, resp, texts, updates = asyncio.run(run())

        assert sid.startswith("acpw-")
        assert resp.stop_reason == "end_turn"
        assert "echo: hi" in texts
        assert any(getattr(u, "session_update", "") == "tool_call" for u in updates)


def test_http_websocket_end_to_end(tmp_path: Path) -> None:
    backends = [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])]
    with _http_server(tmp_path, backends) as port:
        client = ProbeClient()

        async def run() -> tuple[str, Any, list[str], list[Any]]:
            stream = await create_websocket_stream(f"ws://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(
                    PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="ws-probe", version="0")
                )
                session = await conn.new_session(cwd=str(tmp_path))
                resp = await conn.prompt(session.session_id, [TextContentBlock(text="ws-hi")])
                return session.session_id, resp, client.texts(), list(client.updates)
            finally:
                await stream.close()

        sid, resp, texts, updates = asyncio.run(run())

        assert sid.startswith("acpw-")
        assert resp.stop_reason == "end_turn"
        assert "echo: ws-hi" in texts
        assert any(getattr(u, "session_update", "") == "tool_call" for u in updates)


def test_http_concurrent_connections_isolated(tmp_path: Path) -> None:
    backends = [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])]
    with _http_server(tmp_path, backends) as port:
        async def one_client(tag: str) -> tuple[str, list[str]]:
            client = ProbeClient()
            stream = create_http_stream(f"http://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name=tag, version="0"))
                session = await conn.new_session(cwd=str(tmp_path))
                resp = await conn.prompt(session.session_id, [TextContentBlock(text=f"msg-{tag}")])
                assert resp.stop_reason == "end_turn"
                return session.session_id, client.texts()
            finally:
                await stream.close()

        async def run() -> tuple[tuple[str, list[str]], tuple[str, list[str]]]:
            return await asyncio.gather(one_client("alpha"), one_client("beta"))

        (sid_a, texts_a), (sid_b, texts_b) = asyncio.run(run())
        assert sid_a != sid_b
        assert "echo: msg-alpha" in texts_a
        assert not any("msg-beta" in t for t in texts_a)
        assert "echo: msg-beta" in texts_b
        assert not any("msg-alpha" in t for t in texts_b)


def test_http_cross_backend_switch(tmp_path: Path) -> None:
    echo = str(FIXTURES / "echo_agent.py")
    backends = [
        Backend("a", [sys.executable, echo, "--models", "a1,a2"]),
        Backend("b", [sys.executable, echo, "--models", "b1,b2"]),
    ]
    with _http_server(tmp_path, backends, backend="a") as port:
        client = ProbeClient()

        async def run() -> tuple[list[str], list[str]]:
            stream = create_http_stream(f"http://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="sw", version="0"))
                session = await conn.new_session(cwd=str(tmp_path))
                sid = session.session_id
                await conn.prompt(sid, [TextContentBlock(text="from-a")])
                first = client.texts()
                client.updates.clear()
                await conn.set_config_option("model", sid, "b/b2")
                resp = await conn.prompt(sid, [TextContentBlock(text="to-b")])
                assert resp.stop_reason == "end_turn"
                return first, client.texts()
            finally:
                await stream.close()

        first, second = asyncio.run(run())
        assert "echo: from-a" in first
        joined = "\n".join(second)
        assert "from-a" in joined
        assert "to-b" in joined


def test_http_cancel_and_disconnect_cleanup(tmp_path: Path) -> None:
    pid_file = tmp_path / "backend.pid"
    wrapper = tmp_path / "cancel_agent.py"
    wrapper.write_text(
        f"""from __future__ import annotations
import asyncio, os, sys
from pathlib import Path
from acp import PROTOCOL_VERSION, run_agent
from acp.schema import AgentCapabilities, Implementation, InitializeResponse, NewSessionResponse, PromptResponse

Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")

class CancelAgent:
    def __init__(self) -> None:
        self._ev: dict[str, asyncio.Event] = {{}}

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
            agent_info=Implementation(name="cancel-agent", version="0.1.0"),
        )

    async def new_session(self, cwd, **kw):
        return NewSessionResponse(session_id="c-1")

    async def prompt(self, session_id, prompt, **kw):
        ev = asyncio.Event()
        self._ev[session_id] = ev
        try:
            await asyncio.wait_for(ev.wait(), timeout=30.0)
            return PromptResponse(stop_reason="cancelled")
        finally:
            self._ev.pop(session_id, None)

    async def cancel(self, session_id, **kw):
        ev = self._ev.get(session_id)
        if ev is not None:
            ev.set()

if __name__ == "__main__":
    asyncio.run(run_agent(CancelAgent()))
    sys.exit(0)
""",
        encoding="utf-8",
    )
    backends = [Backend("cancel", [sys.executable, str(wrapper)])]
    with _http_server(tmp_path, backends) as port:
        client = ProbeClient()

        async def run() -> Any:
            stream = create_http_stream(f"http://127.0.0.1:{port}/acp")
            conn = connect_to_agent(client, stream)
            try:
                await conn.initialize(
                    PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="cancel", version="0")
                )
                session = await conn.new_session(cwd=str(tmp_path))
                sid = session.session_id
                task = asyncio.create_task(conn.prompt(sid, [TextContentBlock(text="hang")]))
                await asyncio.sleep(0.25)
                await conn.cancel(sid)
                return await asyncio.wait_for(task, timeout=10.0)
            finally:
                await stream.close()

        resp = asyncio.run(run())
        assert resp.stop_reason == "cancelled"
        assert pid_file.exists()
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _wait_pid_gone(child_pid, timeout=5.0), f"backend pid {child_pid} leaked after HTTP close"
