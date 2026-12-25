from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any

from acp.schema import SessionMode, UsageUpdate

HANDOFF_HEADER = (
    "你正在接续一个被中断、重建或切换后端的会话。下面是此前的对话上下文，"
    "请记住这些背景，并直接回答或执行紧随其后的用户最新消息。\n\n"
)
HANDOFF_FOOTER = "\n\n---\n【以上为此前对话上下文，以下是用户最新消息】\n\n"
PROBE_FAILURE_BACKOFF = 60.0
# /acpw:model 等用户主动动作愿意等一次后台模型探测（建会话路径不等）
MODEL_PROBE_WAIT = 10.0
# ACP 规范将 -32000 保留给 AuthRequired，代理自身状态/业务拒绝一律使用 -32001 避免客户端误判为鉴权过期
PROXY_ERROR_CODE = -32001
THOUGHT_LEVEL_ID = "thought_level"
_THOUGHT_LEVEL_COMPAT_IDS = frozenset({THOUGHT_LEVEL_ID, "effort", "reasoning_effort"})
_DEFAULT_MODE_PREFERRED = ("build", "code", "agent", "ask", "normal", "accept-edits", "acceptedits")

# 对外稳定契约：无论后端原生 yolo 叫什么（bypassPermissions/yolo/…），客户端只看到 "yolo"
YOLO_MODE_ID = "yolo"
YOLO_MODE = SessionMode(
    id=YOLO_MODE_ID,
    name="YOLO",
    description="自动批准本次会话的工具权限请求（由 ACPW 代理放通，切回其他模式即恢复审批）",
)
DEFAULT_FALLBACK_MODE = SessionMode(
    id="default",
    name="Default",
    description="正常模式，按需请求权限确认",
)
_NATIVE_YOLO_IDS = {
    "yolo",
    "bypasspermissions",
    "bypass-permissions",
    "bypass_permissions",
    "auto-approve",
    "auto_approve",
}


@dataclass(frozen=True)
class _ModelEntry:
    index: int
    backend: str
    raw_model: str
    full_value: str
    label: str
    frequent: bool = False


@dataclass(frozen=True)
class _ModeEntry:
    index: int
    mode_id: str
    name: str
    description: str | None = None


@dataclass
class _Session:
    """单个虚拟会话的内存状态，收拢所有映射与参数，避免散落字段失同步。"""

    vsid: str
    cwd: str
    canonical_vsid: str = ""
    bsid: str | None = None
    stream_ns: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    turn: int = 0
    needs_rebuild: bool = False
    busy: bool = False
    commands_sent: bool = False
    yolo: bool = False
    native_modes: Any = None
    native_config_options: list[Any] | None = None
    default_native_mode_id: str | None = None
    additional_directories: list[str] | None = None
    mcp_servers: Any = None
    system_prompt: Any = None
    pending_system_prompt: str | None = None
    pending_handoff: bool = False
    perm_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    assistant_buf: list[str] = field(default_factory=list)
    pending_break: bool = False
    last_sync_list: list[str] = field(default_factory=list)
    last_usage: UsageUpdate | None = None
    last_prompt_usage: Any = None

    def __post_init__(self) -> None:
        if not self.canonical_vsid:
            self.canonical_vsid = self.vsid
