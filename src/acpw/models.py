from __future__ import annotations

import asyncio
from typing import Any, cast

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.interfaces import Client
from acp.schema import ClientCapabilities, Implementation

from acpw import __version__
from acpw.config import Backend, build_backend_env
from acpw.log import log

MODEL_SEP = "/"


def join_model(backend: str, value: str) -> str:
    return f"{backend}{MODEL_SEP}{value}"


def split_model(value: str) -> tuple[str | None, str]:
    # 模型 value 自身也含 /（如 provider/model），只按第一个 / 切出后端前缀
    name, sep, raw = value.partition(MODEL_SEP)
    return (name, raw) if sep else (None, value)


def model_option(options: list[Any] | None) -> Any | None:
    for option in options or []:
        if getattr(option, "category", None) == "model":
            return option
    return None


def dump_model(option: Any) -> dict[str, Any] | None:
    """把后端的 model 配置项转成可缓存的纯数据（版本间 id/configId 字段差异无感）。"""
    if option is None:
        return None
    data = option.model_dump(by_alias=True, exclude_none=True)
    items: list[dict[str, Any]] = []
    for item in data.get("options") or []:
        items.extend(item.get("options") or [] if "groupId" in item else [item])
    return {
        "option_id": data.get("id") or data.get("configId") or "model",
        "current": data.get("currentValue"),
        "options": [{"value": i["value"], "name": i.get("name") or i["value"]} for i in items],
    }


class SilentClient:
    """探测用的最小 client：吞掉后端主动推送，不碰真实客户端。"""

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        return None


async def release_session(conn: Any, session_id: str) -> tuple[bool, bool]:
    """探测会话尽力释放：delete 优先，退化为 close（如 agy 仅支持 close）。返回 (deleted, closed)。"""
    try:
        await conn.delete_session(session_id)
        return True, True
    except Exception:
        pass
    try:
        await conn.close_session(session_id)
        return False, True
    except Exception:
        return False, False


async def probe_models(backend: Backend, cwd: str, timeout: float = 20.0) -> dict[str, Any] | None:
    """临时建一个会话拿 model 列表，随后释放（delete → close，均不支持时容忍残留）。"""

    async def run() -> dict[str, Any] | None:
        async with spawn_agent_process(
            lambda _c: cast(Client, SilentClient()),
            *backend.cmd,
            env=build_backend_env(backend),
            transport_kwargs={"stderr": None},
        ) as (conn, _proc):
            await conn.initialize(
                PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="acpw-probe", version=__version__)
            )
            session = await conn.new_session(cwd=cwd)
            data = dump_model(model_option(session.config_options))
            await release_session(conn, session.session_id)
            return data

    try:
        return await asyncio.wait_for(run(), timeout=timeout)
    except Exception as exc:
        log(f"probe models failed for {backend.name}: {exc!r}")
        return None
