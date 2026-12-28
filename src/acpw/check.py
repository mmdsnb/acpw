from __future__ import annotations

import asyncio
import os
import subprocess
from dataclasses import dataclass
from typing import Any, cast

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.interfaces import Client
from acp.schema import ClientCapabilities, Implementation

from acpw import __version__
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
    error: str | None = None
    kind: str = "ok"  # ok | not_found | timeout | protocol | other
    model_catalog: dict[str, Any] | None = None
    init_data: dict[str, Any] | None = None


async def check_command(
    cmd: list[str],
    cwd: str = ".",
    *,
    env: dict[str, str] | None = None,
    quiet_stderr: bool = False,
) -> CheckReport:
    """握手 + 新建会话 + 模型目录探测，不发 prompt，不耗后端额度。"""
    report = CheckReport(cmd=cmd)
    client = SilentClient()
    cwd = os.path.abspath(cwd)
    stage = "the ACP handshake"

    async def run() -> None:
        nonlocal stage
        async with spawn_agent_process(
            lambda _c: cast(Client, client),
            *cmd,
            env=env if env is not None else dict(os.environ),
            transport_kwargs={"stderr": subprocess.DEVNULL if quiet_stderr else None},
        ) as (conn, _proc):
            init = await conn.initialize(
                PROTOCOL_VERSION,
                ClientCapabilities(),
                Implementation(name="acpw-check", version=__version__),
            )
            report.protocol_version = init.protocol_version
            report.init_data = init.model_dump(mode="json", by_alias=True, exclude_none=True)
            info = init.agent_info
            report.agent = f"{info.name} {info.version}".strip() if info else None
            stage = "session/new"
            session = await conn.new_session(cwd=cwd)
            report.session_id = session.session_id
            data = dump_model(model_option(session.config_options))
            report.model_catalog = data
            report.has_model_option = data is not None
            report.model_count = len(data["options"]) if data else 0
            stage = "session cleanup"
            report.can_delete, report.can_close = await release_session(conn, session.session_id)

    timeout = CHECK_TIMEOUT
    try:
        await asyncio.wait_for(run(), timeout=timeout)
        report.ok = report.session_id is not None
    except FileNotFoundError:
        report.kind = "not_found"
        report.error = f"command not found: {cmd[0]!r}"
    except TimeoutError:
        report.kind = "timeout"
        report.error = f"timed out after {timeout:.0f}s waiting for {stage}"
    except (ConnectionError, EOFError, BrokenPipeError):
        report.kind = "protocol"
        report.error = f"process exited or closed its stdio before completing {stage}"
    except Exception as exc:
        report.kind = "other"
        report.error = str(exc) or exc.__class__.__name__
    return report
