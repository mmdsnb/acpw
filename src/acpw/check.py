from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import cast

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.interfaces import Client
from acp.schema import ClientCapabilities, Implementation

from acpw.models import SilentClient, dump_model, model_option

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
    error: str | None = None
    kind: str = "ok"  # ok | not_found | timeout | protocol | other


async def check_command(cmd: list[str], cwd: str = ".") -> CheckReport:
    """握手 + 新建会话 + 模型目录探测，不发 prompt，不耗后端额度。"""
    report = CheckReport(cmd=cmd)
    client = SilentClient()
    cwd = os.path.abspath(cwd)

    async def run() -> None:
        async with spawn_agent_process(
            lambda _c: cast(Client, client),
            *cmd,
            env=dict(os.environ),
            transport_kwargs={"stderr": None},
        ) as (conn, _proc):
            init = await conn.initialize(
                PROTOCOL_VERSION,
                ClientCapabilities(),
                Implementation(name="acpw-check", version="0.0.3"),
            )
            report.protocol_version = init.protocol_version
            info = init.agent_info
            report.agent = f"{info.name} {info.version}".strip() if info else None
            session = await conn.new_session(cwd=cwd)
            report.session_id = session.session_id
            data = dump_model(model_option(session.config_options))
            report.has_model_option = data is not None
            report.model_count = len(data["options"]) if data else 0
            try:
                await conn.delete_session(session.session_id)
                report.can_delete = True
            except Exception:
                report.can_delete = False

    try:
        await asyncio.wait_for(run(), timeout=CHECK_TIMEOUT)
        report.ok = report.session_id is not None
    except FileNotFoundError:
        report.kind = "not_found"
        report.error = f"command not found: {cmd[0]!r}"
    except TimeoutError:
        report.kind = "timeout"
        report.error = f"timed out after {CHECK_TIMEOUT:.0f}s waiting for the ACP handshake"
    except (ConnectionError, EOFError, BrokenPipeError):
        report.kind = "protocol"
        report.error = "process exited or closed its stdio before completing the ACP handshake"
    except Exception as exc:
        report.kind = "other"
        report.error = str(exc) or exc.__class__.__name__
    return report
