from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, cast

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.interfaces import Client
from acp.schema import ClientCapabilities, Implementation

from acpw import __version__
from acpw.bridge import Bridge
from acpw.models import SilentClient, dump_model, model_option, release_session

CHECK_TIMEOUT = 30.0


@dataclass
class CheckReport:
    cmd: list[str]
    ok: bool = False
    agent: str | None = None
    protocol_version: int | None = None
    session_id: str | None = None
    has_model_option: bool = False
    model_count: int = 0
    can_delete: bool = False
    can_close: bool = False
    bridge: str | None = None  # None = 未请求；否则 "up (<url>)" / 失败说明
    error: str | None = None
    kind: str = "ok"  # ok | not_found | timeout | protocol | other


async def check_command(
    cmd: list[str], cwd: str = ".", bridge: Bridge | None = None, *, env: dict[str, str] | None = None
) -> CheckReport:
    """握手 + 新建会话 + 模型目录探测，不发 prompt，不耗后端额度。

    传入 bridge 时同时把本机 fs/shell 的 MCP 条目放进 session/new，验证桥端到端可用。
    """
    report = CheckReport(cmd=cmd)
    client = SilentClient()
    cwd = os.path.abspath(cwd)

    async def run() -> None:
        mcp_servers: Any = None
        if bridge is not None:
            entry = await bridge.mcp_server()
            if entry is None:
                report.bridge = "tunnel failed to start"
            else:
                mcp_servers = [entry]
                report.bridge = f"up ({bridge.public_url or entry.url})"
        async with spawn_agent_process(
            lambda _c: cast(Client, client),
            *cmd,
            env=env if env is not None else dict(os.environ),
            transport_kwargs={"stderr": None},
        ) as (conn, _proc):
            init = await conn.initialize(
                PROTOCOL_VERSION,
                ClientCapabilities(),
                Implementation(name="acpw-check", version=__version__),
            )
            report.protocol_version = init.protocol_version
            info = init.agent_info
            report.agent = f"{info.name} {info.version}".strip() if info else None
            session = await conn.new_session(cwd=cwd, mcp_servers=mcp_servers)
            report.session_id = session.session_id
            data = dump_model(model_option(session.config_options))
            report.has_model_option = data is not None
            report.model_count = len(data["options"]) if data else 0
            report.can_delete, report.can_close = await release_session(conn, session.session_id)

    timeout = CHECK_TIMEOUT + 20 if bridge is not None else CHECK_TIMEOUT
    try:
        await asyncio.wait_for(run(), timeout=timeout)
        report.ok = report.session_id is not None
    except FileNotFoundError:
        report.kind = "not_found"
        report.error = f"command not found: {cmd[0]!r}"
    except TimeoutError:
        report.kind = "timeout"
        report.error = f"timed out after {timeout:.0f}s waiting for the ACP handshake"
    except (ConnectionError, EOFError, BrokenPipeError):
        report.kind = "protocol"
        report.error = "process exited or closed its stdio before completing the ACP handshake"
    except Exception as exc:
        report.kind = "other"
        report.error = str(exc) or exc.__class__.__name__
    finally:
        if bridge is not None:
            await bridge.close()
    return report
