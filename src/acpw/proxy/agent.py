from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from acp.exceptions import RequestError
from acp.schema import (
    AgentAuthCapabilities,
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    AllowedOutcome,
    AuthenticateResponse,
    AuthStatusResponse,
    AvailableCommand,
    AvailableCommandInput,
    AvailableCommandsUpdate,
    ClientCapabilities,
    ClientSessionCapabilities,
    CloseSessionResponse,
    CompactionCapabilities,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    DeleteSessionResponse,
    DeniedOutcome,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    LogoutResponse,
    NewSessionResponse,
    PromptResponse,
    RequestPermissionResponse,
    ResumeSessionResponse,
    SessionAdditionalDirectoriesCapabilities,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionInfoUpdate,
    SessionListCapabilities,
    SessionMode,
    SessionModeState,
    SessionResumeCapabilities,
    SessionSystemPromptCapabilities,
    SessionTitleCapabilities,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SetSessionTitleResponse,
    SystemPrompt,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UnstructuredCommandInput,
    Usage,
    UsageUpdate,
    UserMessageChunk,
)

from acpw import __version__
from acpw.config import Backend, build_backend_env
from acpw.errors import BackendGone
from acpw.export import format_export
from acpw.log import log
from acpw.models import (
    MODEL_SEP,
    dump_model,
    join_model,
    model_option,
    probe_models,
    release_session,
    split_model,
)
from acpw.proxy.backend import BackendProcess
from acpw.store import Store
from acpw.usage import run_usage_command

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
_THOUGHT_LEVEL_COMPAT_IDS = frozenset({THOUGHT_LEVEL_ID, "effort"})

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

ACPW_STATUS_COMMAND = AvailableCommand(
    name="acpw:status",
    description="查看当前会话状态（会话 ID、标题、后端、模型、模式等）",
)
ACPW_MODEL_COMMAND = AvailableCommand(
    name="acpw:model",
    description="查看可用模型或切换后端/模型（用法: /acpw:model 或 /acpw:model <序号|后端名|后端/模型|关键词>）",
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="[index | backend | backend/model]")),
)
ACPW_MODE_COMMAND = AvailableCommand(
    name="acpw:mode",
    description="查看或切换会话模式（用法: /acpw:mode 或 /acpw:mode <序号|模式名|yolo>）",
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="[index | mode | yolo]")),
)
ACPW_RENAME_COMMAND = AvailableCommand(
    name="acpw:rename",
    description="重命名当前会话标题（用法: /acpw:rename <新标题>）",
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="<new title>")),
)
ACPW_RETRY_COMMAND = AvailableCommand(
    name="acpw:retry",
    description="回退上一轮并重发最后一条用户消息（用法: /acpw:retry）",
)
ACPW_SYNC_COMMAND = AvailableCommand(
    name="acpw:sync",
    description=(
        "列出可同步会话，或将当前会话绑定到已有会话以跨端续聊（用法: /acpw:sync [all | 会话ID | 序号 | 关键词]）"
    ),
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="[all | session_id | index | keyword]")),
)
ACPW_USAGE_COMMAND = AvailableCommand(
    name="acpw:usage",
    description="查看当前会话上下文用量及后端配额（用法: /acpw:usage [后端名 | all]）",
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="[backend | all]")),
)
ACPW_EXPORT_COMMAND = AvailableCommand(
    name="acpw:export",
    description="导出当前会话历史到文件（用法: /acpw:export [--user-only] [--json] [路径]）",
    input=AvailableCommandInput(root=UnstructuredCommandInput(hint="[--user-only] [--json] [path]")),
)
ACPW_COMMANDS: tuple[AvailableCommand, ...] = (
    ACPW_STATUS_COMMAND,
    ACPW_MODEL_COMMAND,
    ACPW_MODE_COMMAND,
    ACPW_RENAME_COMMAND,
    ACPW_RETRY_COMMAND,
    ACPW_SYNC_COMMAND,
    ACPW_USAGE_COMMAND,
    ACPW_EXPORT_COMMAND,
)
_ACPW_CMD_RE = re.compile(r"^/acpw:([a-z0-9_-]+)(?:\s+(.*))?$", re.IGNORECASE)
_CMD_ARG_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:@+-]+$")


@dataclass(frozen=True)
class _ModelEntry:
    index: int
    backend: str
    raw_model: str
    full_value: str
    label: str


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
    native_modes: SessionModeState | None = None
    native_config_options: list[Any] | None = None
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
    last_prompt_usage: Usage | None = None

    def __post_init__(self) -> None:
        if not self.canonical_vsid:
            self.canonical_vsid = self.vsid


class ProxyAgent:
    """对客户端伪装成单个 ACP agent，内部持有可替换的后端。"""

    def __init__(
        self,
        backends: list[Backend],
        store: Store,
        backend_name: str | None = None,
        *,
        unstable: bool = False,
        explicit_backend: bool = False,
        append_system_prompt: str | None = None,
    ) -> None:
        assert backends, "at least one backend"
        self._backends = {b.name: b for b in backends}
        self._name = backend_name if backend_name in self._backends else backends[0].name
        self._cmd = self._backends[self._name].cmd
        self._store = store
        self._unstable = unstable
        self._explicit_backend = explicit_backend
        self._append_system_prompt = append_system_prompt
        self._client: Any = None
        self._client_caps: ClientCapabilities | None = None
        self._client_name: str = ""
        self._backend: BackendProcess | None = None
        self._init_kwargs: dict[str, Any] | None = None
        self._sessions: dict[str, _Session] = {}
        self._b2v: dict[str, str] = {}
        self._suppressed_bsids: dict[str, int] = {}
        self._pending_commands: dict[str, list[AvailableCommand]] = {}
        self._client_compaction = False
        self._request_timeout = float(os.environ.get("ACPW_REQUEST_TIMEOUT", "120"))
        self._stall_timeout = float(os.environ.get("ACPW_STALL_TIMEOUT", "600"))
        self._handoff_max_chars = int(os.environ.get("ACPW_HANDOFF_MAX_CHARS", "120000"))
        self._handoff_max_bytes = int(os.environ.get("ACPW_HANDOFF_MAX_BYTES", "160000"))
        self._load_max_turns = int(os.environ.get("ACPW_LOAD_MAX_TURNS", "10"))
        self._probe_failed: dict[str, float] = {}
        self._probe_task: asyncio.Task[None] | None = None
        self._probe_pending: dict[str, Backend] = {}
        self._spawn_task: asyncio.Task[Any] | None = None
        self._backend_lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    def on_connect(self, conn: Any) -> None:
        self._client = conn

    # ---- Agent 侧 ----

    async def initialize(
        self, protocol_version: int, client_capabilities: Any = None, client_info: Any = None, **kw: Any
    ) -> InitializeResponse:
        self._client_caps = cast(ClientCapabilities, client_capabilities) if client_capabilities is not None else None
        self._client_name = _extract_client_name(client_info)
        self._init_kwargs = {
            "protocol_version": protocol_version,
            "client_capabilities": self._upgrade_client_caps(client_capabilities),
            "client_info": client_info,
        }
        backend_init = await self._init_backend_for_handshake()
        caps = backend_init.agent_capabilities if backend_init is not None else None
        # 只声明 ACPW 真正实现的能力；system_prompt 由 ACPW 按后端能力自动适配或兜底注入
        session_caps = SessionCapabilities(
            list=SessionListCapabilities(),
            close=SessionCloseCapabilities(),
            delete=SessionDeleteCapabilities(),
            resume=SessionResumeCapabilities(),
            additional_directories=SessionAdditionalDirectoriesCapabilities(),
            system_prompt=SessionSystemPromptCapabilities(),
            title=SessionTitleCapabilities() if self._unstable else None,
        )
        return InitializeResponse(
            protocol_version=backend_init.protocol_version if backend_init is not None else protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=caps.prompt_capabilities if caps else None,
                mcp_capabilities=caps.mcp_capabilities if caps else None,
                session_capabilities=session_caps,
                auth=(
                    AgentAuthCapabilities(
                        logout=caps.auth.logout,
                        status=caps.auth.status if self._unstable else None,
                    )
                    if caps and caps.auth
                    else None
                ),
            ),
            auth_methods=backend_init.auth_methods if backend_init is not None else None,
            agent_info=Implementation(name="acpw", title="ACPW", version=__version__),
        )

    async def _init_backend_for_handshake(self) -> InitializeResponse | None:
        """initialize 不能被后端冷启动拖住：给握手一个短预算，超时就先回乐观能力、后台继续拉起。"""
        existing = self._backend
        if existing is not None and existing.alive and existing.init_response is not None:
            return existing.init_response
        budget = float(os.environ.get("ACPW_INIT_BACKEND_BUDGET", "5"))
        spawn = self._spawn_task
        if spawn is None or spawn.done():
            spawn = asyncio.create_task(self._spawn_backend_bounded())
            self._spawn_task = spawn
            self._bg_tasks.add(spawn)
            spawn.add_done_callback(self._bg_tasks.discard)
            spawn.add_done_callback(_consume_task_result)
        try:
            return await asyncio.wait_for(asyncio.shield(spawn), timeout=budget)
        except TimeoutError:
            log(f"backend handshake not ready within {budget:.0f}s; replying with optimistic capabilities")
            return None
        except Exception as exc:
            log(f"backend handshake failed during initialize: {exc!r}")
            return None

    async def _spawn_backend_bounded(self) -> InitializeResponse:
        async with self._backend_lock:
            await self._spawn_backend_locked()
            backend = self._require_backend()
            # 防止并发初始化重复拉起：已有任务在等锁时直接复用结果
            assert backend.init_response is not None
            return backend.init_response

    async def authenticate(self, method_id: str, **kw: Any) -> AuthenticateResponse | None:
        return cast(
            AuthenticateResponse | None,
            await self._call(lambda: self._require_backend().client.authenticate(method_id, **kw)),
        )

    async def logout(self, **kw: Any) -> LogoutResponse:
        resp = await self._call(lambda: self._require_backend().client.logout(**kw))
        return cast(LogoutResponse, resp) if resp is not None else LogoutResponse()

    async def auth_status(self, **kw: Any) -> AuthStatusResponse:
        return cast(
            AuthStatusResponse,
            await self._call(lambda: self._require_backend().client.auth_status(**kw)),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Any = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kw: Any,
    ) -> NewSessionResponse:
        async with self._backend_lock:
            if self._backend is None or not self._backend.alive:
                await self._spawn_backend_locked()
            backend = self._require_backend()
            vsid = self._store.claim_vsid(cwd)
            sess = _Session(
                vsid=vsid,
                canonical_vsid=vsid,
                cwd=cwd,
                additional_directories=additional_directories,
                mcp_servers=mcp_servers,
                system_prompt=system_prompt,
            )
            self._sessions[vsid] = sess
            created = await self._new_session(backend, sess)
            self._bind(sess, created.session_id)
            self._save_backend_session(sess, turn=0)
            sess.native_modes = created.modes
            sess.native_config_options = list(created.config_options) if created.config_options is not None else None
            self._touch(vsid)
            log(f"new_session {vsid} -> backend {created.session_id}")
            self._seed_catalog(self._name, created.config_options)
            self._record_default_model(vsid, self._name, created.config_options)
        await self._probe_missing(cwd)
        if config_options:
            await self._apply_initial_config_options(vsid, config_options)
        self._schedule_commands_update(vsid)
        return NewSessionResponse(
            session_id=vsid,
            modes=self._synth_modes(sess),
            config_options=self._synth_options(vsid, sess.native_config_options),
        )

    async def _restore_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Any = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
    ) -> _Session:
        canonical = self._store.resolve_vsid(session_id)
        if not self._store.session_exists(canonical):
            # ACP：客户端引用一个已知层不存在的会话时用 -32002（Resource not found），不得静默新建
            raise RequestError(-32002, f"unknown session: {session_id}")
        resolved_cwd = cwd or self._store.get_cwd(canonical) or "."
        self._store.add_session(canonical, resolved_cwd)
        sess = self._get_session(session_id, cwd=resolved_cwd)
        sess.canonical_vsid = canonical
        sess.turn = max(sess.turn, self._store.last_turn(canonical))
        old_mcp_map = _mcp_server_map(sess.mcp_servers)
        old_dirs = sess.additional_directories
        old_sp = sess.system_prompt
        mcp_changed = False
        mcp_removed = False
        dirs_changed = False
        sp_changed = False
        if additional_directories is not None:
            dirs_changed = (additional_directories or []) != (old_dirs or [])
            sess.additional_directories = additional_directories
        if mcp_servers is not None:
            new_mcp_map = _mcp_server_map(mcp_servers)
            mcp_changed = new_mcp_map != old_mcp_map
            mcp_removed = bool(set(old_mcp_map) - set(new_mcp_map))
            sess.mcp_servers = mcp_servers
        if system_prompt is not None:
            sp_changed = bool(system_prompt) and _canonicalize_value(system_prompt) != _canonicalize_value(old_sp)
            sess.system_prompt = system_prompt
        await self._align_backend_for_restore(session_id)
        if sess.bsid is not None and not sess.busy and (mcp_changed or dirs_changed or sp_changed):
            sess.needs_rebuild = True
            if mcp_removed:
                async with self._backend_lock:
                    if (
                        self._backend is not None
                        and self._backend.alive
                        and not any(s.busy for s in self._sessions.values())
                    ):
                        log(f"restarting backend {self._name} for {session_id}: MCP servers removed")
                        await self._spawn_backend_locked()
        await self._ensure_session(session_id)
        self._touch(session_id)
        await self._probe_missing(sess.cwd)
        if config_options:
            await self._apply_initial_config_options(session_id, config_options)
        return sess

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Any = None,
        additional_directories: list[str] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kw: Any,
    ) -> LoadSessionResponse:
        sess = await self._restore_session(
            session_id,
            cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
            config_options=config_options,
        )
        canonical = sess.canonical_vsid
        if self._client is not None:
            items, omitted = self._store.replay_window(canonical, self._load_max_turns)
            if omitted > 0:
                await self._client.session_update(
                    session_id,
                    AgentMessageChunk(
                        content=TextContentBlock(
                            text=(
                                f"*[已省略更早的 {omitted} 轮历史以加速加载；后端上下文仍完整保留。"
                                "设置 `ACPW_LOAD_MAX_TURNS=0` 可全量回放]*"
                            )
                        )
                    ),
                )
            for kind, payload in items:
                if kind == "message":
                    role, text = payload
                    chunk = (
                        UserMessageChunk(content=TextContentBlock(text=text))
                        if role == "user"
                        else AgentMessageChunk(content=TextContentBlock(text=text))
                    )
                    await self._client.session_update(session_id, chunk)
                else:
                    cid, status, summary = payload
                    if self._client_compaction:
                        update = SessionUpdateCompactionUpdate(
                            compaction_id=cid,
                            status=status,
                            summary=[TextContentBlock(text=summary)] if summary else None,
                        )
                        await self._client.session_update(session_id, update)
                    elif omitted > 0 and status == "completed" and summary:
                        await self._client.session_update(
                            session_id,
                            AgentMessageChunk(content=TextContentBlock(text=f"【历史压缩摘要】\n{summary}")),
                        )
            title = self._store.get_title(canonical)
            if title is not None:
                await self._client.session_update(session_id, SessionInfoUpdate(title=title))
        self._schedule_commands_update(session_id)
        log(f"load_session {session_id} replayed from store")
        return LoadSessionResponse(
            modes=self._synth_modes(sess),
            config_options=self._synth_options(session_id, sess.native_config_options),
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Any = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kw: Any,
    ) -> ResumeSessionResponse:
        sess = await self._restore_session(
            session_id,
            cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
            config_options=config_options,
        )
        self._schedule_commands_update(session_id)
        log(f"resume_session {session_id} ready (no replay)")
        return ResumeSessionResponse(
            modes=self._synth_modes(sess),
            config_options=self._synth_options(session_id, sess.native_config_options),
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: str | None = None,
        **kw: Any,
    ) -> ListSessionsResponse:
        offset = 0
        if cursor is not None:
            try:
                offset = int(cursor)
            except ValueError as exc:
                raise RequestError(-32602, f"invalid cursor: {cursor}") from exc
            if offset < 0:
                raise RequestError(-32602, f"invalid cursor: {cursor}")
        page_size = 50
        rows, has_more = self._store.list_sessions(cwd=cwd, limit=page_size, offset=offset)
        sessions = [
            SessionInfo(
                session_id=vsid,
                cwd=row_cwd,
                title=title,
                updated_at=_iso_utc(ts),
            )
            for vsid, row_cwd, title, ts in rows
        ]
        next_cursor = str(offset + page_size) if has_more else None
        return ListSessionsResponse(sessions=sessions, next_cursor=next_cursor)

    async def close_session(self, session_id: str, **kw: Any) -> CloseSessionResponse:
        await self._teardown_session(session_id, delete_remote=False)
        log(f"close_session {session_id}")
        return CloseSessionResponse()

    async def delete_session(self, session_id: str, **kw: Any) -> DeleteSessionResponse:
        is_alias = self._store.is_alias(session_id)
        await self._teardown_session(session_id, delete_remote=not is_alias)
        unbound = self._store.unbind_alias(session_id)
        if unbound is not None:
            log(f"delete_session {session_id}: unbound alias from {unbound}")
        else:
            self._store.purge([session_id])
            log(f"delete_session {session_id}")
        return DeleteSessionResponse()

    async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
        sess = self._get_session(session_id)
        if sess.busy:
            raise RequestError(PROXY_ERROR_CODE, "该会话上一轮尚未结束")

        raw_text = "".join(getattr(b, "text", "") for b in prompt if getattr(b, "type", None) == "text")
        is_retry = False
        parsed = _parse_acpw_command(raw_text)
        if parsed is not None and parsed[0] == "retry":
            retry_res = await self._prepare_retry(session_id, parsed[1])
            if retry_res == "handled":
                return PromptResponse(stop_reason="end_turn")
            if retry_res != "passthrough":
                prompt = retry_res
                is_retry = True
        elif await self._maybe_handle_acpw_command(session_id, raw_text):
            return PromptResponse(stop_reason="end_turn")

        canonical = sess.canonical_vsid
        db_last_turn = self._store.last_turn(canonical)
        if sess.bsid is not None and not sess.needs_rebuild and db_last_turn > sess.turn:
            # 另一客户端进程推进了同一规范会话：重置本进程陈旧的后端上下文，确保接续最新历史
            log(f"session {canonical} advanced externally ({sess.turn} -> {db_last_turn}); rebuilding backend")
            await self._reset_remote_session(sess, delete_remote=False)
            sess.needs_rebuild = True

        stored_text = _prompt_text(prompt)
        prev_turn = sess.turn
        turn = max(sess.turn, db_last_turn) + 1
        sess.turn = turn
        sess.busy = True
        saved = False
        try:
            try:
                # 先确保会话已建立，再在落库前构造交接前缀，避免当前指令在交接中被重复注入
                await self._ensure_session(session_id)
                handoff_prefix = self._build_prompt_prefix(sess, prompt)
                self._store.add_message(canonical, turn, "user", stored_text)
                saved = True
                self._touch(session_id)
                backend = self._require_backend()
                assert sess.bsid is not None
                outgoing_prompt = [TextContentBlock(text=handoff_prefix), *prompt] if handoff_prefix else prompt
                used_handoff = sess.pending_handoff
                used_sp = sess.pending_system_prompt
                resp = await self._prompt_with_watchdog(backend, sess.bsid, outgoing_prompt, kw)
                if used_handoff:
                    sess.pending_handoff = False
                if used_sp:
                    sess.pending_system_prompt = None
            except BackendGone as exc:
                if is_retry and not saved:
                    # 重试在重建阶段就断连时保留待重发消息，避免下次 /acpw:retry 误退到更早轮次
                    self._store.add_message(canonical, turn, "user", stored_text)
                self._flush_assistant(sess)
                await self._close_turn(sess, turn, str(exc))
                return PromptResponse(stop_reason="cancelled")
            except BaseException:
                self._cancel_perm_tasks(sess)
                if saved and not sess.assistant_buf and not is_retry:
                    # 后端直接拒绝本轮（如 401 AuthRequired / -32603）且无回复时回滚悬空用户消息，并保留待交接标记
                    self._store.delete_turn_messages(canonical, turn)
                    sess.turn = prev_turn
                else:
                    if sess.assistant_buf:
                        sess.pending_handoff = False
                        sess.pending_system_prompt = None
                    self._flush_assistant(sess)
                    if sess.bsid is not None and sess.turn == turn:
                        self._save_backend_session(sess, turn=turn)
                raise
        finally:
            sess.busy = False

        self._flush_assistant(sess)
        if resp.usage is not None:
            sess.last_prompt_usage = resp.usage
        self._store.record_turn(canonical, turn, resp.stop_reason)
        self._save_backend_session(sess, turn=turn)
        self._touch(session_id)
        return resp

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kw: Any
    ) -> SetSessionConfigOptionResponse:
        await self._ensure_session(session_id)
        sess = self._get_session(session_id)
        is_model = self._is_model_config(config_id)
        if is_model and isinstance(value, str):
            target, raw = split_model(value)
            if target is not None and target != self._name:
                if target not in self._backends:
                    raise RequestError(-32602, f"未知后端 {target}")
                native = await self._switch(session_id, target, raw)
                sess.native_config_options = list(native)
                return SetSessionConfigOptionResponse(config_options=self._synth_options(session_id, native))
            value = raw
            config_id = self._model_id(self._name)

        is_mode = self._is_mode_config(sess, config_id) and isinstance(value, str)
        store_mode: str | None = None
        if is_mode and isinstance(value, str):
            requested = _normalize_mode_value(value)
            assert requested is not None
            store_mode = requested
            if requested == YOLO_MODE_ID:
                native_yolo = _find_native_yolo_id(sess)
                if native_yolo is None:
                    await self._enable_proxy_yolo(sess)
                    return SetSessionConfigOptionResponse(
                        config_options=self._synth_options(session_id, sess.native_config_options)
                    )
                value = native_yolo
            sess.yolo = False
            self._store.set_mode(sess.canonical_vsid, store_mode)
            if (
                _mode_config_option(sess) is None
                and sess.native_modes is None
                and store_mode == DEFAULT_FALLBACK_MODE.id
            ):
                await self._notify_mode(session_id, DEFAULT_FALLBACK_MODE.id)
                return SetSessionConfigOptionResponse(
                    config_options=self._synth_options(session_id, sess.native_config_options)
                )

        is_thought = False
        if not is_model and not is_mode:
            native_ids = {getattr(opt, "id", None) for opt in (sess.native_config_options or [])}
            native_tl = _thought_level_option(sess)
            is_thought = (
                (native_tl is not None and config_id == getattr(native_tl, "id", None))
                or config_id == THOUGHT_LEVEL_ID
                or (config_id in _THOUGHT_LEVEL_COMPAT_IDS and config_id not in native_ids)
            )
            if is_thought:
                if native_tl is None:
                    # 当前后端无 thought_level 选项（如刚切后端时前端旧弹窗连选）：静默刷新选项，不发必错请求
                    return SetSessionConfigOptionResponse(
                        config_options=self._synth_options(session_id, sess.native_config_options)
                    )
                if isinstance(value, str):
                    valid_values = _select_option_values(getattr(native_tl, "options", None))
                    if valid_values and value not in valid_values:
                        # 旧后端档位（如 opencode 的 max）在新后端不存在：静默返回最新选项对齐前端
                        return SetSessionConfigOptionResponse(
                            config_options=self._synth_options(session_id, sess.native_config_options)
                        )
                config_id = str(native_tl.id)

        backend = self._require_backend()
        assert sess.bsid is not None
        resp = await self._call(
            lambda: backend.client.set_config_option(config_id=config_id, session_id=sess.bsid, value=value)
        )
        sess.native_config_options = list(resp.config_options) if resp.config_options is not None else None
        if is_mode and isinstance(value, str):
            self._update_native_mode_id(sess, value)
            await self._notify_mode(session_id, store_mode or value)
        if is_model:
            chosen = model_option(resp.config_options)
            if chosen is not None:
                self._store.set_model_choice(sess.canonical_vsid, self._name, chosen.current_value)
        if is_thought and isinstance(value, str):
            tl_after = _thought_level_option(sess)
            saved_tl = getattr(tl_after, "current_value", None) or value
            if isinstance(saved_tl, str) and saved_tl:
                self._store.set_thought_level(sess.canonical_vsid, self._name, saved_tl)
        return SetSessionConfigOptionResponse(config_options=self._synth_options(session_id, resp.config_options))

    async def set_session_mode(self, session_id: str, mode_id: str, **kw: Any) -> SetSessionModeResponse | None:
        await self._ensure_session(session_id)
        sess = self._get_session(session_id)
        requested = _normalize_mode_value(mode_id) or mode_id
        if requested == YOLO_MODE_ID:
            native_yolo = _find_native_yolo_id(sess)
            if native_yolo is None:
                await self._enable_proxy_yolo(sess)
                return SetSessionModeResponse()
            mode_id = native_yolo

        sess.yolo = False
        self._store.set_mode(sess.canonical_vsid, requested)
        # 后端未声明 modes 且用户切回默认模式时，由代理层本地切回，不向后端发不支持的请求
        if sess.native_modes is None and requested == DEFAULT_FALLBACK_MODE.id:
            await self._notify_mode(session_id, DEFAULT_FALLBACK_MODE.id)
            await self._notify_mode_config(sess)
            return SetSessionModeResponse()

        backend = self._require_backend()
        assert sess.bsid is not None
        resp = cast(
            SetSessionModeResponse | None,
            await self._call(lambda: backend.client.set_session_mode(session_id=sess.bsid, mode_id=mode_id, **kw)),
        )
        self._update_native_mode_id(sess, mode_id)
        await self._notify_mode(session_id, requested)
        await self._notify_mode_config(sess)
        return resp

    async def set_session_title(self, session_id: str, title: str, **kw: Any) -> SetSessionTitleResponse:
        title = title.strip()
        if not title:
            raise RequestError(-32602, "title must not be empty")
        canonical = self._db_vsid(session_id)
        self._store.set_title(canonical, title)
        log(f"title {canonical}: {title}")
        return SetSessionTitleResponse(title=title)

    async def cancel(self, session_id: str, **kw: Any) -> None:
        sess = self._sessions.get(session_id)
        if sess is not None:
            self._cancel_perm_tasks(sess)
        bsid = sess.bsid if sess is not None else None
        backend = self._backend
        if bsid and backend is not None and backend.alive:
            try:
                await asyncio.wait_for(backend.client.cancel(bsid), timeout=10)
            except Exception as exc:  # 后端卡死时不能拖住客户端的 cancel
                log(f"cancel {bsid} failed: {exc!r}")

    async def notify_mcp(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        **kw: Any,
    ) -> None:
        backend = self._backend
        if backend is not None and backend.alive:
            await backend.client.notify_mcp(server_id, request_id, method, params=params, **kw)

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            await self._call(lambda: self._require_backend().client.ext_method(method, params)),
        )

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        backend = self._backend
        if backend is not None and backend.alive:
            await backend.client.ext_notification(method, params)

    async def shutdown(self) -> None:
        # initialize 期间可能仍有后台启动任务占着 _backend_lock，先取消再获取锁，避免退出被拖到请求超时
        spawn = self._spawn_task
        if spawn is not None and not spawn.done():
            spawn.cancel()
            with contextlib.suppress(BaseException):
                await spawn
        async with self._backend_lock:
            if self._closed:
                return
            self._closed = True
            for task in list(self._bg_tasks):
                task.cancel()
            self._bg_tasks.clear()
            for sess in self._sessions.values():
                self._flush_assistant(sess)
            await self._stop_backend_locked()
            if self._cleanup_tasks:
                await asyncio.gather(*list(self._cleanup_tasks), return_exceptions=True)
                self._cleanup_tasks.clear()
            self._store.close()
            log("down")

    # ---- 后端转发 ----

    @contextlib.contextmanager
    def _suppress(self, bsid: str) -> Iterator[None]:
        self._suppressed_bsids[bsid] = self._suppressed_bsids.get(bsid, 0) + 1
        try:
            yield
        finally:
            n = self._suppressed_bsids.get(bsid, 0) - 1
            if n <= 0:
                self._suppressed_bsids.pop(bsid, None)
            else:
                self._suppressed_bsids[bsid] = n

    async def forward_update(self, bsid: str, update: Any) -> None:
        vsid = self._b2v.get(bsid)
        if isinstance(update, AvailableCommandsUpdate):
            # 建会话或静默交接阶段后端推送的命令列表先暂存，避免在未绑定或抑制窗口内被丢弃
            if vsid is None or bsid in self._suppressed_bsids:
                self._pending_commands[bsid] = list(update.available_commands)
                return
            self._pending_commands.pop(bsid, None)
            sess = self._sessions.get(vsid)
            if sess is not None:
                sess.commands_sent = True
            if self._client is not None:
                await self._client.session_update(
                    vsid, AvailableCommandsUpdate(available_commands=_synth_commands(update.available_commands))
                )
            return
        if vsid is None or bsid in self._suppressed_bsids:
            return
        sess = self._sessions.get(vsid)
        canonical = sess.canonical_vsid if sess is not None else self._store.resolve_vsid(vsid)
        if isinstance(update, SessionUpdateCompactionUpdate):
            if sess is not None:
                self._flush_assistant(sess)
            summary = None if update.summary is None else "".join(_block_text(b) for b in update.summary)
            self._store.apply_compaction(canonical, update.compaction_id, status=update.status, summary=summary)
            if not self._client_compaction:
                return
        elif isinstance(update, SessionUpdateCompactionSummaryChunk):
            if sess is not None:
                self._flush_assistant(sess)
            self._store.apply_compaction(canonical, update.compaction_id, chunk=_block_text(update.content))
            if not self._client_compaction:
                return
        elif isinstance(update, ConfigOptionUpdate):
            if sess is not None:
                sess.native_config_options = list(update.config_options)
            chosen = model_option(update.config_options)
            if chosen is not None:
                self._store.set_model_choice(canonical, self._name, chosen.current_value)
            await self._client.session_update(
                vsid, ConfigOptionUpdate(config_options=self._synth_options(vsid, update.config_options))
            )
            return
        elif isinstance(update, CurrentModeUpdate):
            if sess is not None:
                self._update_native_mode_id(sess, update.current_mode_id)
                if sess.yolo and not _has_native_yolo_session(sess):
                    return  # 代理层 YOLO 生效期间，不让后端的默认模式回推覆盖前端显示

        elif isinstance(update, UsageUpdate):
            if sess is not None and (update.used > 0 or update.size > 0):
                sess.last_usage = update
        elif isinstance(update, (ToolCallStart, ToolCallProgress)):
            if sess is not None and sess.assistant_buf:
                sess.pending_break = True
        elif isinstance(update, AgentMessageChunk):
            text = getattr(update.content, "text", "") or ""
            if text:
                if sess is not None:
                    if sess.pending_break:
                        sess.pending_break = False
                        if (
                            sess.assistant_buf
                            and not sess.assistant_buf[-1].endswith("\n")
                            and not text.startswith("\n")
                        ):
                            sess.assistant_buf.append("\n\n")
                    sess.assistant_buf.append(text)
                else:
                    self._store.add_message(canonical, self._store.last_turn(canonical), "assistant", text)
        elif isinstance(update, SessionInfoUpdate):
            if update.title is not None:
                if self._store.get_title(canonical) is not None:
                    return  # 用户已命名，标题归 acpw 所有，不让后端覆盖
                self._store.set_title(canonical, update.title)
            await self._client.session_update(vsid, update)
            return
        await self._client.session_update(vsid, self._scope_update(sess, update))

    def _scope_id(self, sess: _Session | None, raw_id: str) -> str:
        """为后端局部 ID（如 agy 的 step-N）加会话代次前缀，防止跨重建/切换后与前端历史撞号。"""
        if sess is None or not raw_id:
            return raw_id
        return f"{sess.stream_ns}:{raw_id}"

    def scope_tool_call_id(self, vsid: str, tool_call_id: str) -> str:
        return self._scope_id(self._sessions.get(vsid), tool_call_id)

    def _scope_update(self, sess: _Session | None, update: Any) -> Any:
        if sess is None:
            return update
        if isinstance(update, (AgentMessageChunk, AgentThoughtChunk, UserMessageChunk)):
            if update.message_id:
                return update.model_copy(update={"message_id": self._scope_id(sess, update.message_id)})
            return update
        if isinstance(update, (ToolCallStart, ToolCallProgress)):
            if update.tool_call_id:
                return update.model_copy(update={"tool_call_id": self._scope_id(sess, update.tool_call_id)})
            return update
        return update

    async def forward_permission(self, vsid: str, tool_call: Any, options: Any) -> RequestPermissionResponse:
        sess = self._get_session(vsid)
        if sess.yolo and not _has_native_yolo_session(sess):
            chosen = _pick_allow_option(options)
            if chosen is not None:
                label = getattr(tool_call, "title", None) or getattr(tool_call, "tool_call_id", "")
                log(f"yolo auto-approve {vsid}: {label} -> {chosen.option_id} ({chosen.kind})")
                return RequestPermissionResponse(outcome=AllowedOutcome(option_id=chosen.option_id))
        if self._client is None:
            return RequestPermissionResponse(outcome=DeniedOutcome())
        scoped_tool_call = tool_call
        raw_tcid = getattr(tool_call, "tool_call_id", None)
        if raw_tcid and hasattr(tool_call, "model_copy"):
            scoped_tool_call = tool_call.model_copy(update={"tool_call_id": self._scope_id(sess, raw_tcid)})
        req_task: asyncio.Task[RequestPermissionResponse] = asyncio.create_task(
            self._client.request_permission(vsid, scoped_tool_call, options)
        )
        sess.perm_tasks.add(req_task)
        try:
            return await req_task
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            if cur is None or not cur.cancelling():
                return RequestPermissionResponse(outcome=DeniedOutcome())
            raise
        finally:
            sess.perm_tasks.discard(req_task)
            if not req_task.done():
                req_task.cancel()
                with contextlib.suppress(BaseException):
                    await req_task

    # ---- /acpw:* 斜杠命令 ----

    async def _push_commands(self, sess: _Session, commands: list[AvailableCommand] | None) -> None:
        sess.commands_sent = True
        if self._client is None:
            return
        with contextlib.suppress(Exception):
            await self._client.session_update(
                sess.vsid, AvailableCommandsUpdate(available_commands=_synth_commands(commands))
            )

    def _schedule_commands_update(self, vsid: str) -> None:
        """在 new_session / load_session / resume_session 返回后异步声明 /acpw:* 命令；若后端已推送则合并下发。"""
        if self._client is None or self._closed:
            return
        sess = self._sessions.get(vsid)
        if sess is None or sess.commands_sent:
            return

        async def _send() -> None:
            await asyncio.sleep(0)
            if self._closed or self._client is None:
                return
            current = self._sessions.get(vsid)
            if current is None or current.commands_sent:
                return
            pending = self._pending_commands.pop(current.bsid, None) if current.bsid is not None else None
            await self._push_commands(current, pending)

        task = asyncio.create_task(_send())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _model_entries(self, vsid: str) -> tuple[list[_ModelEntry], str | None]:
        agg = self._aggregate(vsid)
        if agg is None:
            return [], None
        entries: list[_ModelEntry] = []
        for idx, opt in enumerate(agg.options, start=1):
            backend_name, raw = split_model(opt.value)
            bname = backend_name or self._name
            entries.append(
                _ModelEntry(
                    index=idx,
                    backend=bname,
                    raw_model=raw,
                    full_value=opt.value,
                    label=opt.name or opt.value,
                )
            )
        return entries, agg.current_value

    def _default_entry_for_backend(
        self, vsid: str, backend_name: str, entries: list[_ModelEntry]
    ) -> _ModelEntry | None:
        by_backend = [e for e in entries if e.backend == backend_name]
        if not by_backend:
            return None
        chosen = self._store.model_choice(self._db_vsid(vsid), backend_name)
        if chosen:
            for e in by_backend:
                if e.raw_model == chosen:
                    return e
        catalog = self._store.cached_models(backend_name, ttl=None) or {}
        fallback = catalog.get("current")
        if fallback:
            for e in by_backend:
                if e.raw_model == fallback:
                    return e
        return by_backend[0]

    def _resolve_model_target(
        self, vsid: str, arg: str, entries: list[_ModelEntry]
    ) -> tuple[_ModelEntry | None, list[_ModelEntry]]:
        """解析 /acpw:model 参数：支持序号、完整值、后端名、纯模型 ID 与不区分大小写子串。"""
        q = arg.strip()
        ql = q.lower()

        if q.isdigit():
            idx = int(q)
            if 1 <= idx <= len(entries):
                return entries[idx - 1], []
            return None, []

        for e in entries:
            if e.full_value.lower() == ql:
                return e, []

        # 精确匹配后端名 → 一键切换到该后端（沿用上次模型或默认模型）
        for bname in self._backends:
            if bname.lower() == ql:
                chosen = self._default_entry_for_backend(vsid, bname, entries)
                if chosen is not None:
                    return chosen, []

        raw_exact = [e for e in entries if e.raw_model.lower() == ql]
        if len(raw_exact) == 1:
            return raw_exact[0], []
        if len(raw_exact) > 1:
            return None, raw_exact

        fuzzy = [e for e in entries if ql in e.full_value.lower() or ql in e.label.lower()]
        if len(fuzzy) == 1:
            return fuzzy[0], []
        return None, fuzzy

    def _format_model_list(self, entries: list[_ModelEntry], current: str | None, *, header: str | None = None) -> str:
        lines: list[str] = []
        if header:
            lines.append(header)
        elif current:
            lines.append(f"当前模型: `{current}`")
        grouped: dict[str, list[_ModelEntry]] = {}
        for e in entries:
            grouped.setdefault(e.backend, []).append(e)
        for bname, items in grouped.items():
            lines.append(f"\n### {bname}\n")
            for e in items:
                suffix = f" — {e.label}" if e.label != e.full_value else ""
                cur = " **(当前)**" if e.full_value == current else ""
                lines.append(f"- `{e.index}` `{e.full_value}`{suffix}{cur}")
        lines.append("\n切换用法: `/acpw:model <序号 | 后端名 | 后端/模型 | 关键词>`")
        return "\n".join(lines)

    async def _maybe_handle_acpw_command(self, session_id: str, text: str) -> bool:
        parsed = _parse_acpw_command(text)
        if parsed is None:
            return False
        cmd, arg = parsed
        if cmd == "model":
            return await self._handle_model_command(session_id, arg)
        if cmd == "mode":
            return await self._handle_mode_command(session_id, arg)
        if cmd == "rename":
            return await self._handle_rename_command(session_id, arg)
        if cmd == "status":
            return await self._handle_status_command(session_id, arg)
        if cmd == "sync":
            return await self._handle_sync_command(session_id, arg)
        if cmd == "usage":
            return await self._handle_usage_command(session_id, arg)
        if cmd == "export":
            return await self._handle_export_command(session_id, arg)
        if arg and not _CMD_ARG_TOKEN_RE.match(arg):
            return False
        names = "、".join(f"/{c.name}" for c in ACPW_COMMANDS)
        await self._notify(session_id, f"未知的 ACPW 命令: `/acpw:{cmd}`\n\n可用命令: {names}")
        return True

    async def _handle_model_command(self, session_id: str, arg: str) -> bool:
        is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))

        sess = self._get_session(session_id)
        try:
            await self._ensure_session(session_id)
        except Exception as exc:
            if arg and not is_token:
                return False
            await self._notify(session_id, f"无法获取模型列表：{exc}")
            return True

        await self._probe_missing(sess.cwd)
        # 用户主动查/切模型时值得等一下探测结果；建会话路径仍然不等
        probed = self._probe_task
        if probed is not None and not probed.done():
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(probed), timeout=MODEL_PROBE_WAIT)
        entries, current = self._model_entries(session_id)

        if not arg:
            if not entries:
                await self._notify(session_id, "当前没有可用的模型列表。")
            else:
                await self._notify(session_id, self._format_model_list(entries, current))
            return True
        target, candidates = self._resolve_model_target(session_id, arg, entries)
        if target is None and not candidates and is_token:
            # 模型目录还没探测完（后台任务）时，也允许按后端名直接切过去，用该后端默认模型
            exact = next((b for b in self._backends if b.lower() == arg.strip().lower()), None)
            if exact is not None:
                target = _ModelEntry(
                    index=0,
                    backend=exact,
                    raw_model="",
                    full_value=f"{exact}{MODEL_SEP}",
                    label=exact,
                )
        if target is None and not candidates:
            # 非标识符形式的自然语言（如 "/acpw:model 这个命令是怎么实现的？"）且不匹配任何模型时，放行给 LLM
            if not is_token:
                return False
            if not entries:
                await self._notify(session_id, "当前没有可用的模型列表。")
            elif arg.isdigit():
                await self._notify(session_id, f"序号超出范围（可选 1..{len(entries)}）。发送 /acpw:model 查看列表。")
            else:
                await self._notify(session_id, f"未找到匹配的模型或后端: `{arg}`\n\n发送 `/acpw:model` 查看可用列表。")
            return True

        if target is None:
            header = f"匹配到多个模型（{arg}），请用序号或完整名称指定:"
            await self._notify(session_id, self._format_model_list(candidates, current, header=header))
            return True

        if not target.raw_model and target.backend == self._name:
            await self._notify(session_id, f"当前已经是后端 {self._name}，无需切换。")
            return True
        if target.full_value == current:
            await self._notify(session_id, f"当前已经是 {target.full_value}，无需切换。")
            return True

        switched_backend = target.backend != self._name
        display = target.label if not target.raw_model else target.full_value
        try:
            resp = await self.set_config_option(self._model_id(self._name), session_id, target.full_value)
        except Exception as exc:
            await self._notify(session_id, f"切换到 {display} 失败: {exc}")
            return True

        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.session_update(session_id, ConfigOptionUpdate(config_options=resp.config_options))
        extra = "（已切换后端并交接上下文）" if switched_backend else ""
        await self._notify(session_id, f"已切换到 {display}{extra}")
        return True

    def _mode_entries(self, sess: _Session) -> tuple[list[_ModeEntry], str]:
        mode_opt = _mode_config_option(sess)
        if sess.native_modes is None and mode_opt is not None:
            synth_opt = self._synth_mode_option(sess, mode_opt)
            flat = _flatten_select_options(getattr(synth_opt, "options", None))
            entries = [
                _ModeEntry(
                    index=idx,
                    mode_id=opt.value,
                    name=opt.name or opt.value,
                    description=getattr(opt, "description", None),
                )
                for idx, opt in enumerate(flat, start=1)
            ]
            current = str(getattr(synth_opt, "current_value", "") or (entries[0].mode_id if entries else ""))
            return entries, current
        modes = self._synth_modes(sess)
        entries = [
            _ModeEntry(index=idx, mode_id=m.id, name=m.name or m.id, description=m.description)
            for idx, m in enumerate(modes.available_modes, start=1)
        ]
        return entries, modes.current_mode_id

    def _resolve_mode_target(self, arg: str, entries: list[_ModeEntry]) -> tuple[_ModeEntry | None, list[_ModeEntry]]:
        q = arg.strip()
        ql = q.lower()
        if q.isdigit():
            idx = int(q)
            if 1 <= idx <= len(entries):
                return entries[idx - 1], []
            return None, []
        for e in entries:
            if e.mode_id.lower() == ql:
                return e, []
        if ql == "yolo":
            for e in entries:
                if e.mode_id.lower() in _NATIVE_YOLO_IDS:
                    return e, []
        name_exact = [e for e in entries if e.name.lower() == ql]
        if len(name_exact) == 1:
            return name_exact[0], []
        if len(name_exact) > 1:
            return None, name_exact
        fuzzy = [e for e in entries if ql in e.mode_id.lower() or ql in e.name.lower()]
        if len(fuzzy) == 1:
            return fuzzy[0], []
        return None, fuzzy

    def _format_mode_list(
        self, sess: _Session, entries: list[_ModeEntry], current: str, *, header: str | None = None
    ) -> str:
        lines: list[str] = []
        if header:
            lines.append(header)
        else:
            proxy_tag = " [ACPW 代理放通]" if sess.yolo and not _has_native_yolo_session(sess) else ""
            lines.append(f"当前模式: `{current}`{proxy_tag}")
        lines.append("")
        for e in entries:
            label = f"`{e.mode_id}` ({e.name})" if e.name.lower() != e.mode_id.lower() else f"`{e.mode_id}`"
            desc = f" — {e.description}" if e.description else ""
            cur = " **(当前)**" if e.mode_id == current else ""
            lines.append(f"- `{e.index}` {label}{desc}{cur}")
        lines.append("\n切换用法: `/acpw:mode <序号 | 模式 ID | 名称 | yolo>`")
        return "\n".join(lines)

    async def _handle_mode_command(self, session_id: str, arg: str) -> bool:
        is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))
        sess = self._get_session(session_id)
        try:
            await self._ensure_session(session_id)
        except Exception as exc:
            if arg and not is_token:
                return False
            await self._notify(session_id, f"无法获取模式列表：{exc}")
            return True

        entries, current = self._mode_entries(sess)
        if not arg:
            if not entries:
                await self._notify(session_id, "当前没有可用的会话模式。")
            else:
                await self._notify(session_id, self._format_mode_list(sess, entries, current))
            return True

        target, candidates = self._resolve_mode_target(arg, entries)
        if target is None and not candidates:
            if not is_token:
                return False
            if arg.isdigit():
                await self._notify(session_id, f"序号超出范围（可选 1..{len(entries)}）。发送 /acpw:mode 查看列表。")
            else:
                await self._notify(session_id, f"未找到匹配的模式: `{arg}`\n\n发送 `/acpw:mode` 查看可用列表。")
            return True

        if target is None:
            header = f"匹配到多个模式（{arg}），请用序号或完整 ID 指定:"
            await self._notify(session_id, self._format_mode_list(sess, candidates, current, header=header))
            return True

        label = f"{target.mode_id} ({target.name})" if target.name.lower() != target.mode_id.lower() else target.mode_id
        if target.mode_id == current:
            await self._notify(session_id, f"当前已经是 {label}，无需切换。")
            return True

        try:
            mode_opt = _mode_config_option(sess)
            if sess.native_modes is None and mode_opt is not None:
                resp = await self.set_config_option(mode_opt.id, session_id, target.mode_id)
                if self._client is not None:
                    with contextlib.suppress(Exception):
                        await self._client.session_update(
                            session_id, ConfigOptionUpdate(config_options=resp.config_options)
                        )
            else:
                await self.set_session_mode(session_id, target.mode_id)
        except Exception as exc:
            await self._notify(session_id, f"切换模式为 {label} 失败: {exc}")
            return True

        extra = "（ACPW 代理自动放通）" if sess.yolo and not _has_native_yolo_session(sess) else ""
        await self._notify(session_id, f"已切换模式为 {label}{extra}")
        return True

    async def _handle_rename_command(self, session_id: str, arg: str) -> bool:
        if not arg:
            current = self._store.get_title(self._db_vsid(session_id))
            head = f"当前标题: {current}" if current else "当前会话尚未设置标题。"
            await self._notify(session_id, f"{head}\n\n用法: `/acpw:rename <新标题>`")
            return True
        try:
            resp = await self.set_session_title(session_id, arg)
        except Exception as exc:
            await self._notify(session_id, f"重命名失败: {exc}")
            return True
        if self._client is not None and resp.title is not None:
            with contextlib.suppress(Exception):
                await self._client.session_update(session_id, SessionInfoUpdate(title=resp.title))
        await self._notify(session_id, f"已将会话重命名为: {resp.title}")
        return True

    async def _handle_status_command(self, session_id: str, arg: str) -> bool:
        if arg and not _CMD_ARG_TOKEN_RE.match(arg):
            return False
        sess = self._get_session(session_id)
        ensure_err: str | None = None
        try:
            await self._ensure_session(session_id)
        except Exception as exc:
            ensure_err = str(exc)

        canonical = sess.canonical_vsid
        title = self._store.get_title(canonical)
        session_line = f"`{canonical}` ({title})" if title else f"`{canonical}`"
        endpoints = self._store.session_endpoints(canonical)
        if len(endpoints) > 1:
            linked = ", ".join(f"`{ep.vsid}`" for ep in endpoints)
            session_line += f" — 当前 ID `{session_id}`，共 {len(endpoints)} 个绑定: {linked}"

        backend_alive = self._backend is not None and self._backend.alive
        if ensure_err:
            bstate = f"异常 ({ensure_err})"
        elif backend_alive and sess.bsid is not None and not sess.needs_rebuild:
            bstate = "运行中"
        elif sess.needs_rebuild:
            bstate = "待重建"
        else:
            bstate = "未连接"

        agg = self._aggregate(session_id)
        if agg is not None and agg.current_value:
            model_text = agg.current_value
        else:
            raw_choice = self._store.last_model(canonical, self._name)
            model_text = join_model(self._name, raw_choice) if raw_choice else "未知"

        entries, current_mode = self._mode_entries(sess)
        mode_match = next((e for e in entries if e.mode_id == current_mode), None)
        if mode_match is not None and mode_match.name.lower() != mode_match.mode_id.lower():
            mode_text = f"`{mode_match.mode_id}` ({mode_match.name})"
        else:
            mode_text = f"`{current_mode or 'default'}`"
        if sess.yolo and not _has_native_yolo_session(sess):
            mode_text += " [ACPW 代理放通]"

        turns = max(sess.turn, self._store.last_turn(canonical))
        compacted = self._store.latest_completed(canonical) is not None
        turns_text = f"{turns}（含历史压缩摘要）" if compacted else str(turns)

        lines = [
            f"- **会话**: {session_line}",
            f"- **后端**: `{self._name}`（{bstate}）",
            f"- **模型**: `{model_text}`",
            f"- **模式**: {mode_text}",
            f"- **轮次**: {turns_text}",
            f"- **目录**: `{sess.cwd}`",
        ]
        await self._notify(session_id, "\n".join(lines))
        return True

    async def _handle_usage_command(self, session_id: str, arg: str) -> bool:
        if arg and not _CMD_ARG_TOKEN_RE.match(arg):
            return False
        sess = self._get_session(session_id)
        lines = _format_session_usage(sess)

        targets: list[Backend] = []
        if not arg:
            current = self._backends.get(self._name)
            if current is not None and current.usage_cmd:
                targets = [current]
            else:
                lines.append(
                    f"- **后端配额（`{self._name}`）**: 未配置用量查询命令（可在终端运行 `acpw backend add` 配置）"
                )
                others = [b.name for b in self._backends.values() if b.usage_cmd]
                if others:
                    other_tags = "、".join(f"`{n}`" for n in others)
                    lines.append(
                        f"- **已配置用量查询的后端**: {other_tags}"
                        f"（可发送 `/acpw:usage {others[0]}` 或 `/acpw:usage all`）"
                    )
        elif arg.lower() == "all":
            targets = [b for b in self._backends.values() if b.usage_cmd]
            if not targets:
                lines.append("- **后端配额**: 尚无后端配置用量查询命令（可在终端运行 `acpw backend add` 配置）")
        else:
            matched: Backend | None = self._backends.get(arg)
            if matched is None:
                ql = arg.lower()
                ci = [b for b in self._backends.values() if b.name.lower() == ql]
                matched = ci[0] if len(ci) == 1 else None
            if matched is None:
                avail = "、".join(f"`{n}`" for n in self._backends)
                await self._notify(
                    session_id,
                    f"未找到后端: `{arg}`（可用后端: {avail}；查看全部已配置后端请用 `/acpw:usage all`）",
                )
                return True
            if matched.usage_cmd:
                targets = [matched]
            else:
                lines.append(
                    f"- **后端配额（`{matched.name}`）**: 未配置用量查询命令（可在终端运行 `acpw backend add` 配置）"
                )

        if targets:
            results = await asyncio.gather(*(run_usage_command(b, cwd=sess.cwd) for b in targets))
            for res in results:
                lines.append(f"\n### {res.backend}（`{res.cmd}`）\n")
                if res.ok:
                    if res.output:
                        fence = "````" if "```" in res.output else "```"
                        lines.append(f"{fence}text\n{res.output}\n{fence}")
                    else:
                        lines.append("(无输出)")
                else:
                    lines.append(f"查询失败：{res.error or '命令执行失败'}")

        await self._notify(session_id, "\n".join(lines))
        return True

    async def _handle_export_command(self, session_id: str, arg: str) -> bool:
        user_only = False
        as_json = False
        raw_path: str | None = None
        if arg:
            try:
                tokens = shlex.split(arg)
            except ValueError:
                return False
            for tok in tokens:
                if tok in ("--user-only", "-u"):
                    user_only = True
                elif tok == "--json":
                    as_json = True
                elif tok.startswith("-"):
                    await self._notify(
                        session_id,
                        f"未知选项: `{tok}`\n\n用法: `/acpw:export [--user-only] [--json] [路径]`",
                    )
                    return True
                elif raw_path is None:
                    is_path_like = (
                        bool(_CMD_ARG_TOKEN_RE.match(tok))
                        or "/" in tok
                        or "\\" in tok
                        or tok.startswith("~")
                    )
                    if not is_path_like:
                        return False
                    raw_path = tok
                else:
                    return False

        sess = self._get_session(session_id)
        canonical = sess.canonical_vsid
        exported = self._store.export_session(canonical, user_only=user_only)
        if exported is None or not exported.messages:
            await self._notify(session_id, "当前会话暂无可导出的历史消息。")
            return True

        ext = "json" if as_json else "md"
        default_name = f"{canonical}{'-user' if user_only else ''}.{ext}"
        if raw_path:
            target = Path(raw_path).expanduser()
            if not target.is_absolute():
                target = Path(sess.cwd) / target
            if raw_path.endswith(("/", os.sep)) or target.is_dir():
                target = target / default_name
        else:
            target = Path(tempfile.gettempdir()) / default_name

        content = format_export([exported], user_only=user_only, as_json=as_json)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            await self._notify(session_id, f"导出失败: {exc}")
            return True

        mode_label = "仅用户原话" if user_only else "完整对话"
        fmt_label = "JSON" if as_json else "Markdown"
        size_kb = len(content.encode("utf-8")) / 1024
        await self._notify(
            session_id,
            "\n".join(
                [
                    f"已导出当前会话 `{canonical}`（{mode_label} · {fmt_label} · {len(exported.messages)} 条）",
                    f"- **文件**: `{target}`（{size_kb:.1f} KB）",
                ]
            ),
        )
        return True

    def _format_sync_list(
        self,
        rows: list[tuple[str, str, str | None, str | None, int, float]],
        *,
        header: str,
        show_cwd: bool,
    ) -> str:
        lines = [header, ""]
        for idx, (vsid, row_cwd, title, backend, turns, updated_at) in enumerate(rows, start=1):
            label = _preview_text(title or self._store.first_user_text(vsid) or "(无标题)", 48)
            model = self._store.last_model(vsid, backend) if backend else None
            model_tag = join_model(backend, model) if backend and model else (backend or "未知后端")
            eps = self._store.session_endpoints(vsid)
            id_tag = f"`{vsid}` (+{len(eps) - 1})" if len(eps) > 1 else f"`{vsid}`"
            stamp = time.strftime("%m-%d %H:%M", time.localtime(updated_at))
            cwd_part = f" · `{row_cwd}`" if show_cwd else ""
            lines.append(f"- `{idx}` {id_tag} — **{label}**（{turns} 轮 · `{model_tag}` · {stamp}{cwd_part}）")
        lines.append("\n绑定用法: `/acpw:sync <会话ID | 序号>`；查看全部目录: `/acpw:sync all`")
        return "\n".join(lines)

    async def _handle_sync_command(self, session_id: str, arg: str) -> bool:
        is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))
        sess = self._get_session(session_id)

        if not arg or arg.lower() == "all":
            show_all = arg.lower() == "all"
            rows = self._store.list_syncable_sessions(
                exclude_canonical=sess.canonical_vsid,
                cwd=None if show_all else sess.cwd,
                limit=20,
            )
            fell_back = False
            if not show_all and not rows:
                rows = self._store.list_syncable_sessions(
                    exclude_canonical=sess.canonical_vsid,
                    cwd=None,
                    limit=20,
                )
                fell_back = bool(rows)
            if not rows:
                await self._notify(session_id, "当前没有可同步的历史会话。")
                return True
            sess.last_sync_list = [r[0] for r in rows]
            if show_all:
                header = "可同步的历史会话（全部目录）："
            elif fell_back:
                header = f"当前目录 `{sess.cwd}` 暂无历史会话，以下为全部目录的最近会话："
            else:
                header = f"可同步的历史会话（当前目录 `{sess.cwd}`）："
            await self._notify(session_id, self._format_sync_list(rows, header=header, show_cwd=show_all or fell_back))
            return True

        target_id: str | None = None
        if arg.isdigit():
            idx = int(arg)
            pool = sess.last_sync_list
            if not pool:
                rows = self._store.list_syncable_sessions(
                    exclude_canonical=sess.canonical_vsid, cwd=sess.cwd, limit=20
                ) or self._store.list_syncable_sessions(exclude_canonical=sess.canonical_vsid, cwd=None, limit=20)
                pool = [r[0] for r in rows]
                sess.last_sync_list = pool
            if 1 <= idx <= len(pool):
                target_id = pool[idx - 1]
            else:
                if not pool:
                    await self._notify(session_id, "当前没有可同步的历史会话。")
                else:
                    await self._notify(
                        session_id, f"序号超出范围（可选 1..{len(pool)}）。发送 `/acpw:sync` 查看列表。"
                    )
                return True
        else:
            exact = self._store.find_vsid_ci(arg)
            if exact is not None:
                target_id = exact
            else:
                ql = arg.lower()
                all_rows = self._store.list_syncable_sessions(
                    exclude_canonical=sess.canonical_vsid, cwd=None, limit=50
                )
                matched = [
                    r
                    for r in all_rows
                    if ql in r[0].lower()
                    or ql in (r[2] or "").lower()
                    or ql in (self._store.first_user_text(r[0]) or "").lower()
                ]
                if len(matched) == 1:
                    target_id = matched[0][0]
                elif len(matched) > 1:
                    sess.last_sync_list = [r[0] for r in matched]
                    await self._notify(
                        session_id,
                        self._format_sync_list(
                            matched, header=f"匹配到多个会话（{arg}），请用 ID 或序号指定：", show_cwd=True
                        ),
                    )
                    return True
                else:
                    if not is_token:
                        return False
                    await self._notify(
                        session_id, f"未找到匹配的会话: `{arg}`\n\n发送 `/acpw:sync` 查看可同步会话列表。"
                    )
                    return True

        assert target_id is not None
        try:
            canonical = self._store.bind_alias(
                session_id,
                target_id,
                client_name=self._client_name,
                backend=self._name,
                pid=os.getpid(),
            )
        except ValueError as exc:
            await self._notify(session_id, str(exc))
            return True

        sess.canonical_vsid = canonical
        sess.turn = self._store.last_turn(canonical)
        sess.assistant_buf.clear()
        sess.pending_break = False
        sess.yolo = False
        await self._reset_remote_session(sess, delete_remote=False)
        self._store.clear_backend_session(canonical, self._name)
        sess.needs_rebuild = True

        prev_backend = self._name
        switch_err: str | None = None
        try:
            await self._align_backend_for_restore(session_id, force=True)
            await self._ensure_session(session_id)
            self._touch(session_id)
            await self._probe_missing(sess.cwd)
        except Exception as exc:
            switch_err = str(exc)
            self._touch(session_id)

        title = self._store.get_title(canonical)
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.session_update(
                    session_id,
                    ConfigOptionUpdate(config_options=self._synth_options(session_id, sess.native_config_options)),
                )
            await self._notify_mode(session_id, self._synth_modes(sess).current_mode_id)
            if title is not None:
                with contextlib.suppress(Exception):
                    await self._client.session_update(session_id, SessionInfoUpdate(title=title))
            if self._name != prev_backend or (sess.bsid is not None and sess.bsid in self._pending_commands):
                pending = self._pending_commands.pop(sess.bsid, None) if sess.bsid is not None else None
                await self._push_commands(sess, pending)

        agg = self._aggregate(session_id)
        raw_choice = self._store.last_model(canonical, self._name)
        model_text = (
            agg.current_value
            if agg is not None and agg.current_value
            else (join_model(self._name, raw_choice) if raw_choice else self._name)
        )
        turns = self._store.last_turn(canonical)
        title_part = f"（{title}）" if title else ""
        via_part = f"经 `{target_id}` " if target_id != canonical else ""
        lines = [
            f"会话已同步：`{session_id}` → {via_part}`{canonical}`{title_part}",
            "",
            f"- **后端 / 模型**: `{model_text}`",
            f"- **轮次**: {turns}",
        ]
        if switch_err:
            lines.append(f"- **注意**: 后端自动对齐失败（将在下一条消息时重试）：{switch_err}")

        recent = self._store.recent_messages(canonical, limit=5)
        if recent:
            lines.append(f"\n### 最近 {len(recent)} 条消息\n")
            for idx, (role, text) in enumerate(recent, start=1):
                who = "用户" if role == "user" else "助手"
                snippet = _preview_text(text, 240)
                lines.append(f"- `{idx}` **{who}**: {snippet}")
        else:
            lines.append("\n（该会话暂无历史消息）")

        await self._notify(session_id, "\n".join(lines))
        return True

    async def _prepare_retry(
        self, session_id: str, arg: str
    ) -> list[Any] | Literal["handled", "passthrough"]:
        if arg and not _CMD_ARG_TOKEN_RE.match(arg):
            return "passthrough"
        if arg:
            await self._notify(session_id, "用法: `/acpw:retry`（无需参数，回退上一轮并重发最后一条用户消息）")
            return "handled"
        sess = self._get_session(session_id)
        canonical = sess.canonical_vsid
        try:
            rolled = self._store.rollback_last_user_turn(canonical)
        except ValueError as exc:
            await self._notify(session_id, str(exc))
            return "handled"
        if rolled is None:
            await self._notify(session_id, "当前会话还没有可重试的用户消息。")
            return "handled"
        retry_text, _rolled_turn = rolled
        sess.turn = self._store.last_turn(canonical)
        sess.assistant_buf.clear()
        sess.pending_break = False
        await self._reset_remote_session(sess, delete_remote=False)
        self._store.clear_backend_session(canonical, self._name)
        sess.needs_rebuild = True
        preview = " ".join(retry_text.split())
        if len(preview) > 60:
            preview = preview[:59] + "…"
        await self._notify(session_id, f"正在重试上一轮：`{preview}`\n\n")
        return [TextContentBlock(text=retry_text)]

    # ---- 模式与代理层 YOLO ----

    def _synth_modes(self, sess: _Session) -> SessionModeState:
        """合成会话模式：若后端未原生声明 YOLO，则补充代理层 bypassPermissions(YOLO) 选项。"""
        native = sess.native_modes
        if native is None:
            return SessionModeState(
                current_mode_id=YOLO_MODE_ID if sess.yolo else DEFAULT_FALLBACK_MODE.id,
                available_modes=[DEFAULT_FALLBACK_MODE, YOLO_MODE],
            )
        modes = [YOLO_MODE if m.id.lower() in _NATIVE_YOLO_IDS else m for m in native.available_modes]
        if not any(m.id == YOLO_MODE_ID for m in modes):
            modes.append(YOLO_MODE)
        native_current = _normalize_mode_value(native.current_mode_id) or native.current_mode_id
        current = YOLO_MODE_ID if sess.yolo else native_current
        return SessionModeState(current_mode_id=current, available_modes=modes)

    def _update_native_mode_id(self, sess: _Session, mode_id: str) -> None:
        if sess.native_modes is not None:
            sess.native_modes = sess.native_modes.model_copy(update={"current_mode_id": mode_id})

    def _is_mode_config(self, sess: _Session, config_id: str) -> bool:
        if config_id == "mode":
            return True
        for opt in sess.native_config_options or []:
            if getattr(opt, "category", None) == "mode" and getattr(opt, "id", None) == config_id:
                return True
        return False

    async def _enable_proxy_yolo(self, sess: _Session) -> None:
        """开启代理层 YOLO：若后端正停在 plan 模式，先切回执行模式避免卡在只读态。"""
        native = sess.native_modes
        if native is not None and native.current_mode_id.lower() == "plan":
            fallback = _pick_non_plan_mode(native)
            if fallback is not None and sess.bsid is not None and self._backend is not None and self._backend.alive:
                try:
                    await self._call(
                        lambda: self._require_backend().client.set_session_mode(session_id=sess.bsid, mode_id=fallback)
                    )
                    self._update_native_mode_id(sess, fallback)
                except Exception as exc:
                    log(f"leave plan mode before yolo on {sess.vsid} failed: {exc!r}")
        sess.yolo = True
        self._store.set_mode(sess.canonical_vsid, YOLO_MODE_ID)
        log(f"mode {sess.canonical_vsid}: {YOLO_MODE_ID} (proxy yolo)")
        await self._notify_mode(sess.vsid, YOLO_MODE_ID)
        await self._notify_mode_config(sess)

    async def _notify_mode(self, vsid: str, mode_id: str) -> None:
        if self._client is None:
            return
        with contextlib.suppress(Exception):
            await self._client.session_update(vsid, CurrentModeUpdate(current_mode_id=mode_id))

    async def _notify_mode_config(self, sess: _Session) -> None:
        if self._client is None or _mode_config_option(sess) is None:
            return
        with contextlib.suppress(Exception):
            await self._client.session_update(
                sess.vsid,
                ConfigOptionUpdate(config_options=self._synth_options(sess.vsid, sess.native_config_options)),
            )

    async def _reconcile_mode_after_create(
        self, sess: _Session, backend: BackendProcess, bsid: str, *, push_update: bool
    ) -> None:
        """重建或跨后端切换后对齐模式与 YOLO 状态（持 _backend_lock 期间调用，不走 _call）。"""
        desired = (
            YOLO_MODE_ID
            if sess.yolo
            else _normalize_mode_value(self._store.get_mode(sess.canonical_vsid))
        )
        with self._suppress(bsid):
            if desired == YOLO_MODE_ID:
                native_yolo = _find_native_yolo_id(sess)
                if native_yolo is not None:
                    sess.yolo = False
                    mode_opt = _mode_config_option(sess)
                    cur = (
                        sess.native_modes.current_mode_id
                        if sess.native_modes is not None
                        else getattr(mode_opt, "current_value", None)
                    )
                    if cur != native_yolo:
                        try:
                            if sess.native_modes is not None:
                                await asyncio.wait_for(
                                    backend.client.set_session_mode(session_id=bsid, mode_id=native_yolo),
                                    timeout=self._request_timeout,
                                )
                                self._update_native_mode_id(sess, native_yolo)
                            elif mode_opt is not None:
                                resp = await asyncio.wait_for(
                                    backend.client.set_config_option(
                                        config_id=mode_opt.id, session_id=bsid, value=native_yolo
                                    ),
                                    timeout=self._request_timeout,
                                )
                                if resp.config_options is not None:
                                    sess.native_config_options = list(resp.config_options)
                        except Exception as exc:
                            log(f"reconcile native yolo {native_yolo} on {sess.vsid} failed: {exc!r}")
                else:
                    sess.yolo = True
                    native = sess.native_modes
                    if native is not None and native.current_mode_id.lower() == "plan":
                        fallback = _pick_non_plan_mode(native)
                        if fallback is not None:
                            try:
                                await asyncio.wait_for(
                                    backend.client.set_session_mode(session_id=bsid, mode_id=fallback),
                                    timeout=self._request_timeout,
                                )
                                self._update_native_mode_id(sess, fallback)
                            except Exception as exc:
                                log(f"leave plan mode on rebuild {sess.vsid} failed: {exc!r}")
            else:
                sess.yolo = False
                native = sess.native_modes
                if (
                    desired is not None
                    and native is not None
                    and any(m.id == desired for m in native.available_modes)
                    and native.current_mode_id != desired
                ):
                    try:
                        await asyncio.wait_for(
                            backend.client.set_session_mode(session_id=bsid, mode_id=desired),
                            timeout=self._request_timeout,
                        )
                        self._update_native_mode_id(sess, desired)
                    except Exception as exc:
                        log(f"restore mode {desired} on {sess.vsid} failed: {exc!r}")
        if push_update:
            await self._notify_mode(sess.vsid, self._synth_modes(sess).current_mode_id)

    async def _apply_initial_config_options(self, session_id: str, config_options: list[Any]) -> None:
        for opt in config_options:
            cid = getattr(opt, "config_id", None)
            val = getattr(opt, "value", None)
            if cid is None or val is None:
                continue
            await self.set_config_option(cid, session_id, val)

    def _cancel_perm_tasks(self, sess: _Session) -> None:
        current = asyncio.current_task()
        for task in list(sess.perm_tasks):
            if task is not current and not task.done():
                task.cancel()
        sess.perm_tasks.clear()

    async def _reset_remote_session(self, sess: _Session, *, delete_remote: bool) -> None:
        self._cancel_perm_tasks(sess)
        self._flush_assistant(sess)
        bsid = sess.bsid
        sess.bsid = None
        if bsid is None:
            return
        self._b2v.pop(bsid, None)
        self._suppressed_bsids.pop(bsid, None)
        self._pending_commands.pop(bsid, None)
        backend = self._backend
        if backend is None or not backend.alive:
            return
        if sess.busy:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(backend.client.cancel(bsid), timeout=5)
        try:
            if delete_remote:
                await asyncio.wait_for(release_session(backend.client, bsid), timeout=5)
            else:
                await asyncio.wait_for(backend.client.close_session(bsid), timeout=5)
        except Exception as exc:
            log(f"remote {'delete' if delete_remote else 'close'} {bsid} failed: {exc!r}")

    async def _teardown_session(self, session_id: str, *, delete_remote: bool) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is None:
            return
        await self._reset_remote_session(sess, delete_remote=delete_remote)

    # ---- 内部 ----

    def _db_vsid(self, client_vsid: str) -> str:
        sess = self._sessions.get(client_vsid)
        if sess is not None:
            return sess.canonical_vsid
        return self._store.resolve_vsid(client_vsid)

    def _touch(self, client_vsid: str, *, backend: str | None = None) -> None:
        self._store.touch(
            self._db_vsid(client_vsid),
            backend or self._name,
            os.getpid(),
            client_vsid=client_vsid,
            client_name=self._client_name,
        )

    def _get_session(self, vsid: str, *, cwd: str | None = None) -> _Session:
        sess = self._sessions.get(vsid)
        if sess is not None:
            if cwd:
                sess.cwd = cwd
            return sess
        canonical = self._store.resolve_vsid(vsid)
        resolved_cwd = cwd or self._store.get_cwd(canonical) or "."
        sess = _Session(vsid=vsid, canonical_vsid=canonical, cwd=resolved_cwd, turn=self._store.last_turn(canonical))
        self._sessions[vsid] = sess
        return sess

    def _flush_assistant(self, sess: _Session) -> None:
        sess.pending_break = False
        if not sess.assistant_buf:
            return
        text = "".join(sess.assistant_buf)
        sess.assistant_buf.clear()
        if text:
            self._store.add_message(sess.canonical_vsid, sess.turn, "assistant", text)

    def _require_backend(self) -> BackendProcess:
        assert self._backend is not None, "backend not spawned"
        return self._backend

    def _schedule_cleanup(self, coro: Any) -> None:
        """在后台异步回收旧后端进程，避免阻塞新进程启动与会话切换；shutdown 时统一等待完成。"""

        async def _run() -> None:
            try:
                await coro
            except Exception as exc:
                log(f"background backend cleanup failed: {exc!r}")

        task: asyncio.Task[Any] = asyncio.create_task(_run())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _spawn_backend_locked(self) -> None:
        old = self._backend
        self._backend = None
        if old is not None:
            self._schedule_cleanup(old.stop())
        for sess in self._sessions.values():
            if sess.bsid is not None:
                sess.needs_rebuild = True
                sess.bsid = None
        self._b2v.clear()
        self._suppressed_bsids.clear()
        self._pending_commands.clear()
        proc = BackendProcess(self._cmd, self)
        proc.env = build_backend_env(self._backends[self._name])
        self._backend = proc
        try:
            init = await asyncio.wait_for(self._backend.start(self._init_kwargs or {}), timeout=self._request_timeout)
        except TimeoutError as exc:
            log(f"backend handshake timed out after {self._request_timeout:.0f}s")
            await self._stop_backend_locked()
            raise RequestError(-32001, f"后端 {self._name} 握手超时（{self._request_timeout:.0f}s）") from exc
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            await self._stop_backend_locked()
            raise
        except BaseException as exc:
            await self._stop_backend_locked()
            # 后端起不来必须是客户端能读懂的 ACP error，而不是进程静默退出或 Internal error
            raise RequestError(
                -32001, f"后端 {self._name} 启动失败（{' '.join(self._cmd)}）: {exc}"
            ) from exc
        caps = init.agent_capabilities
        log(f"backend up: {' '.join(self._cmd)} (loadSession={bool(caps and caps.load_session)})")

    async def _stop_backend_locked(self) -> None:
        if self._backend is not None:
            await self._backend.stop()
            self._backend = None

    async def _stop_backend(self) -> None:
        async with self._backend_lock:
            await self._stop_backend_locked()

    async def _prepare_session_call(
        self, backend: BackendProcess, sess: _Session
    ) -> tuple[Any, Callable[[], tuple[dict[str, Any], str | None]]]:
        """构造 new_session / resume_session 共用的 MCP 列表与 system_prompt 参数。"""
        sp_mode = _system_prompt_mode(getattr(backend, "init_response", None))

        def build_kwargs() -> tuple[dict[str, Any], str | None]:
            kw: dict[str, Any] = {"cwd": sess.cwd}
            if sess.additional_directories is not None:
                kw["additional_directories"] = sess.additional_directories
            merged_sp, append_text = _merge_system_prompt(
                _prepend_system_prompt(sess.system_prompt, self._append_system_prompt), None
            )
            if sp_mode in ("standard", "unknown"):
                if merged_sp is not None:
                    kw["system_prompt"] = merged_sp
                return kw, None
            if sp_mode == "antigravity_meta":
                if append_text:
                    kw["antigravity"] = {"systemPrompt": {"append": append_text}}
                return kw, None
            # 后端未声明任何 system_prompt 能力：不在创建/恢复会话时传未知参数，留给 handoff 或首轮 prompt 兜底
            return kw, append_text

        return sess.mcp_servers, build_kwargs

    async def _new_session(self, backend: BackendProcess, sess: _Session, *, timeout: float | None = None) -> Any:
        """new_session 统一入口：按后端能力适配 system_prompt。"""
        mcp, build_kwargs = await self._prepare_session_call(backend, sess)
        kw, pending_sp = build_kwargs()

        def factory() -> Any:
            return backend.client.new_session(mcp_servers=mcp, **kw)

        created = (
            await self._call(factory, locked=True)
            if timeout is None
            else await asyncio.wait_for(factory(), timeout=timeout)
        )
        sess.pending_system_prompt = pending_sp
        return created

    def _supports_resume(self, backend: BackendProcess) -> bool:
        init_resp = getattr(backend, "init_response", None)
        caps = getattr(init_resp, "agent_capabilities", None)
        sc = getattr(caps, "session_capabilities", None)
        return bool(sc is not None and getattr(sc, "resume", None) is not None)

    async def _try_resume_session(
        self, backend: BackendProcess, name: str, sess: _Session, bsid: str
    ) -> Any | None:
        """重启或闲置重连时优先尝试 resume 原后端会话；接不上时清理失效映射并退回重建。"""
        if not self._supports_resume(backend):
            return None
        mcp, build_kwargs = await self._prepare_session_call(backend, sess)
        kw, pending_sp = build_kwargs()

        try:
            with self._suppress(bsid):
                resumed = await self._call(
                    lambda: backend.client.resume_session(session_id=bsid, mcp_servers=mcp, **kw),
                    locked=True,
                )
            sess.pending_system_prompt = pending_sp
            return resumed
        except BackendGone:
            raise
        except Exception as exc:
            log(f"resume_session {sess.canonical_vsid} ({bsid}) on {name} failed: {exc!r}; falling back to rebuild")
            self._store.clear_backend_session(sess.canonical_vsid, name)
            return None

    async def _align_backend_for_restore(self, vsid: str, *, force: bool = False) -> None:
        """恢复已有会话时优先切回该会话上次使用的后端，避免被全局 last_backend 串台。"""
        if self._explicit_backend and not force:
            return
        canonical = self._db_vsid(vsid)
        saved = self._store.session_backend(canonical)
        if not saved or saved == self._name or saved not in self._backends:
            return
        async with self._backend_lock:
            sess = self._sessions.get(vsid)
            if sess is not None and sess.bsid is not None and not sess.needs_rebuild:
                return
            if self._name == saved:
                return
            if any(s.busy for s in self._sessions.values()):
                log(f"restore {canonical}: keep backend {self._name} (another session is busy)")
                return
            prev_name, prev_cmd = self._name, self._cmd
            log(f"restore {canonical}: switching backend {prev_name} -> {saved}")
            self._name = saved
            self._cmd = self._backends[saved].cmd
            try:
                await self._spawn_backend_locked()
            except Exception:
                self._name, self._cmd = prev_name, prev_cmd
                raise

    async def _close_bsid(self, backend: BackendProcess, bsid: str) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(backend.client.close_session(bsid), timeout=5)

    async def _ensure_session(self, vsid: str) -> None:
        sess = self._get_session(vsid)
        if self._backend is not None and self._backend.alive and sess.bsid is not None and not sess.needs_rebuild:
            return
        canonical = sess.canonical_vsid
        async with self._backend_lock:
            if self._backend is None or not self._backend.alive:
                await self._spawn_backend_locked()
            backend = self._require_backend()
            if sess.bsid is not None and not sess.needs_rebuild:
                return
            old_bsid = sess.bsid
            db_turn = self._store.last_turn(canonical)
            resumed: Any = None
            saved_bs = self._store.backend_session(canonical, self._name)
            if (
                not sess.needs_rebuild
                and old_bsid is None
                and db_turn > 0
                and saved_bs is not None
                and self._store.session_backend(canonical) == self._name
                and saved_bs[1] == db_turn
                and saved_bs[2] == _mcp_server_names(sess.mcp_servers)
            ):
                resumed = await self._try_resume_session(backend, self._name, sess, saved_bs[0])

            close_task: asyncio.Task[None] | None = None
            if resumed is not None and saved_bs is not None:
                active_bsid = saved_bs[0]
                self._bind(sess, active_bsid)
                sess.native_modes = resumed.modes
                sess.native_config_options = (
                    list(resumed.config_options) if resumed.config_options is not None else None
                )
                sess.needs_rebuild = False
                sess.pending_handoff = False
                self._seed_catalog(self._name, resumed.config_options)
                log(f"resumed backend session {canonical} -> {active_bsid} ({self._name})")
            else:
                created = await self._new_session(backend, sess)
                active_bsid = created.session_id
                self._bind(sess, active_bsid)
                close_task = (
                    asyncio.create_task(self._close_bsid(backend, old_bsid))
                    if old_bsid is not None and old_bsid != active_bsid
                    else None
                )
                sess.native_modes = created.modes
                sess.native_config_options = (
                    list(created.config_options) if created.config_options is not None else None
                )
                sess.needs_rebuild = False
                sess.pending_handoff = True
                self._seed_catalog(self._name, created.config_options)

            self._save_backend_session(sess, turn=db_turn)
            try:
                with self._suppress(active_bsid):
                    await self._apply_choice(canonical, active_bsid, sess=sess)
                    self._record_default_model(canonical, self._name, sess.native_config_options)
                    await self._apply_thought_level(canonical, active_bsid, sess=sess)
                    await self._reconcile_mode_after_create(sess, backend, active_bsid, push_update=False)
            finally:
                if close_task is not None:
                    with contextlib.suppress(Exception):
                        await close_task
            sess.turn = max(sess.turn, db_turn)
            if sess.commands_sent and active_bsid in self._pending_commands:
                await self._push_commands(sess, self._pending_commands.pop(active_bsid, None))

    def _save_backend_session(self, sess: _Session, *, turn: int) -> None:
        if sess.bsid is None:
            return
        self._store.set_backend_session(
            sess.canonical_vsid,
            self._name,
            sess.bsid,
            turn,
            _mcp_server_names(sess.mcp_servers),
        )

    def _bind(self, sess: _Session, bsid: str) -> None:
        if sess.bsid != bsid:
            if sess.bsid is not None:
                self._b2v.pop(sess.bsid, None)
            sess.stream_ns = uuid.uuid4().hex[:8]
        sess.bsid = bsid
        self._b2v[bsid] = sess.vsid

    def _build_prompt_prefix(self, sess: _Session, prompt: Sequence[Any] | None = None) -> str | None:
        """构造搭便车到下一条真实用户消息前的系统指令与历史交接上下文，避免空跑一轮 LLM。"""
        parts: list[str] = []
        if sess.pending_system_prompt:
            parts.append(f"【系统指令】\n{sess.pending_system_prompt}\n\n")
        if sess.pending_handoff:
            canonical = sess.canonical_vsid
            prompt_bytes = sum(
                len(text.encode("utf-8"))
                for block in (prompt or ())
                if isinstance(text := getattr(block, "text", None), str)
            )
            overhead_bytes = (
                sum(len(p.encode("utf-8")) for p in parts)
                + len(HANDOFF_HEADER.encode("utf-8"))
                + len(HANDOFF_FOOTER.encode("utf-8"))
                + prompt_bytes
            )
            max_bytes = max(0, self._handoff_max_bytes - overhead_bytes) if self._handoff_max_bytes > 0 else None
            if max_bytes is None or max_bytes > 128:
                material = self._handoff_material(canonical, max_bytes=max_bytes)
                if material is not None:
                    compacted = self._store.latest_completed(canonical) is not None
                    log(
                        f"piggyback handoff for {canonical} "
                        f"({'summary+tail' if compacted else 'full history'} -> {sess.bsid})"
                    )
                    parts.append(f"{HANDOFF_HEADER}{material}{HANDOFF_FOOTER}")
        return "".join(parts) if parts else None

    def _handoff_material(self, vsid: str, max_bytes: int | None = None) -> str | None:
        compacted = self._store.latest_completed(vsid)
        if compacted is not None:
            summary, anchor = compacted
            tail = _coalesce(self._store.history(vsid, after_id=anchor))
            summary_part = f"【历史压缩摘要】\n{summary}"
            if max_bytes is not None and max_bytes > 0 and len(summary_part.encode("utf-8")) >= max_bytes:
                return _tail_utf8_bytes(summary_part, max_bytes)
            if self._handoff_max_chars > 0 and len(summary_part) >= self._handoff_max_chars:
                return summary_part[-self._handoff_max_chars :]
            parts = [summary_part]
            if tail:
                tail_header = "\n\n【压缩之后的对话】\n"
                char_budget = (
                    max(0, self._handoff_max_chars - len(summary_part) - len(tail_header))
                    if self._handoff_max_chars > 0
                    else 0
                )
                byte_budget = (
                    max(0, max_bytes - len(summary_part.encode("utf-8")) - len(tail_header.encode("utf-8")))
                    if max_bytes is not None and max_bytes > 0
                    else None
                )
                if (self._handoff_max_chars <= 0 or char_budget > 64) and (byte_budget is None or byte_budget > 64):
                    parts.append("【压缩之后的对话】\n" + _truncate_transcript(tail, char_budget, byte_budget))
            return "\n\n".join(parts)
        history = _coalesce(self._store.history(vsid))
        return _truncate_transcript(history, self._handoff_max_chars, max_bytes) if history else None

    def _upgrade_client_caps(self, caps: Any) -> ClientCapabilities:
        """对后端声明 compaction 支持以拿到结构化压缩事件；非 unstable 传输剥离未路由的 unstable 能力。"""
        base = cast(ClientCapabilities, caps) if caps is not None else ClientCapabilities()
        upgraded = base.model_copy(deep=True)
        session = upgraded.session or ClientSessionCapabilities()
        self._client_compaction = session.compaction is not None
        session.compaction = CompactionCapabilities()
        upgraded.session = session
        if not self._unstable:
            upgraded.elicitation = None
            upgraded.auth = None
        return upgraded

    # ---- 模型目录：把各后端的模型合成一个选择器，值编码为 backend/model ----

    def _seed_catalog(self, name: str, native: Any) -> None:
        data = dump_model(model_option(native))
        if data is not None:
            self._store.cache_models(name, data)

    def _record_default_model(self, vsid: str, backend_name: str, native: Any) -> None:
        """首次建会话或重建无显式选择时记下后端实际默认模型，便于 acpw status 与 /acpw:status 准确展示。"""
        if self._store.model_choice(vsid, backend_name) is not None:
            return
        chosen = model_option(native)
        if chosen is not None and chosen.current_value:
            self._store.set_model_choice(vsid, backend_name, chosen.current_value)

    async def _probe_missing(self, cwd: str) -> None:
        """后台刷新缺失/过期的模型目录：客户端建会话不能被其它后端的探测拖慢。"""
        now = time.monotonic()
        targets: dict[str, Backend] = {}
        for name, backend in self._backends.items():
            if name == self._name or self._store.cached_models(name) is not None:
                continue
            if name in self._probe_failed and now - self._probe_failed[name] < PROBE_FAILURE_BACKOFF:
                continue
            targets[name] = backend
        if targets:
            self._schedule_stale_probe(targets, cwd)

    def _schedule_stale_probe(self, targets: dict[str, Backend], cwd: str) -> None:
        if self._closed:
            return
        self._probe_pending.update(targets)
        if self._probe_task is not None and not self._probe_task.done():
            return

        async def _refresh() -> None:
            while self._probe_pending:
                batch, cwd_now = dict(self._probe_pending), cwd
                self._probe_pending.clear()
                try:
                    await self._run_probe_batch(batch, cwd_now, notify_on_change=True)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    log(f"background model probe failed: {exc!r}")
                    return

        task = asyncio.create_task(_refresh())
        self._probe_task = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        task.add_done_callback(lambda _t: self._reschedule_pending_probe(cwd))

    def _reschedule_pending_probe(self, cwd: str) -> None:
        """处理“刷新任务刚好结束、pending 又进来”的竞态，避免新目标一直没人探测。"""
        if not self._closed and self._probe_pending:
            self._schedule_stale_probe({}, cwd)

    async def _run_probe_batch(
        self, targets: dict[str, Backend], cwd: str, *, notify_on_change: bool
    ) -> None:
        old_sigs = {
            name: _catalog_signature(self._store.cached_models(name, ttl=None))
            for name in targets
        }
        results = await asyncio.gather(*(probe_models(backend, cwd) for backend in targets.values()))
        if self._closed:
            return
        ready: list[str] = []
        changed = False
        for name, data in zip(targets, results, strict=False):
            if data is not None:
                self._store.cache_models(name, data)
                self._probe_failed.pop(name, None)
                ready.append(name)
                if _catalog_signature(data) != old_sigs[name]:
                    changed = True
            else:
                self._probe_failed[name] = time.monotonic()
        log(f"probed model catalogs: {', '.join(ready) or 'none'}")
        if notify_on_change and changed and not self._closed and self._client is not None:
            for sess in list(self._sessions.values()):
                with contextlib.suppress(Exception):
                    await self._client.session_update(
                        sess.vsid,
                        ConfigOptionUpdate(config_options=self._synth_options(sess.vsid, sess.native_config_options)),
                    )

    def _model_id(self, name: str) -> str:
        data = self._store.cached_models(name, ttl=None) or {}
        return str(data.get("option_id") or "model")

    def _is_model_config(self, config_id: str) -> bool:
        return config_id == self._model_id(self._name) or config_id == "model"

    def _aggregate(self, vsid: str) -> SessionConfigOptionSelect | None:
        # 展示聚合菜单时容忍缓存超过 TTL（永不因 10 分钟过期导致下拉菜单突然消失）
        current_catalog = self._store.cached_models(self._name, ttl=None)
        if current_catalog is None:
            return None
        options: list[SessionConfigSelectOption] = []
        valid: set[str] = set()
        for name in self._backends:
            data = self._store.cached_models(name, ttl=None)
            if not data:
                continue
            for item in data.get("options", []):
                value = join_model(name, item["value"])
                valid.add(value)
                label = item.get("name") or item["value"]
                options.append(SessionConfigSelectOption(value=value, name=f"{name} / {label}"))
        if not options:
            return None
        current = None
        chosen = self._store.model_choice(self._db_vsid(vsid), self._name)
        if chosen:
            current = join_model(self._name, chosen)
        if current not in valid:
            fallback = current_catalog.get("current")
            candidate = join_model(self._name, fallback) if fallback else None
            current = candidate if candidate in valid else options[0].value
        return SessionConfigOptionSelect(
            id=self._model_id(self._name),
            name="Model",
            category="model",
            type="select",
            current_value=current,
            options=options,
        )

    def _synth_mode_option(self, sess: _Session | None, option: Any) -> Any:
        if sess is None or not isinstance(option, SessionConfigOptionSelect):
            return option
        if option.options and not isinstance(option.options[0], SessionConfigSelectOption):
            return option
        mapped = _map_mode_options(option.options)
        if not any(item.value == YOLO_MODE_ID for item in _flatten_select_options(mapped)):
            mapped = [
                *mapped,
                SessionConfigSelectOption(value=YOLO_MODE_ID, name=YOLO_MODE.name, description=YOLO_MODE.description),
            ]
        native_current = (
            sess.native_modes.current_mode_id
            if sess.native_modes is not None
            else option.current_value
        )
        current = YOLO_MODE_ID if sess.yolo else (_normalize_mode_value(native_current) or native_current)
        valid = _select_option_values(mapped)
        if current not in valid:
            current = option.current_value
        if current == option.current_value and mapped == list(option.options or []):
            return option
        return option.model_copy(update={"options": mapped, "current_value": current})

    def _synth_options(self, vsid: str, native: Any) -> list[Any]:
        sess = self._sessions.get(vsid)
        options = list(native or [])
        model = self._aggregate(vsid)
        out: list[Any] = []
        replaced = False
        for option in options:
            cat = getattr(option, "category", None)
            if cat == "model" and model is not None:
                if not replaced:
                    out.append(model)
                    replaced = True
                continue
            if cat == "mode":
                out.append(self._synth_mode_option(sess, option))
                continue
            if cat == "thought_level":
                # 按 ACP 标准 category 统一对外 ID，避免跨后端（如 effort <-> thought_level）切换时前端旧弹窗报错
                if getattr(option, "id", None) != THOUGHT_LEVEL_ID and hasattr(option, "model_copy"):
                    out.append(option.model_copy(update={"id": THOUGHT_LEVEL_ID}))
                else:
                    out.append(option)
                continue
            out.append(option)
        if model is not None and not replaced:
            out.insert(0, model)
        return out

    async def _apply_choice(self, canonical_vsid: str, bsid: str, *, sess: _Session | None = None) -> None:
        choice = self._store.model_choice(canonical_vsid, self._name)
        if not choice:
            return
        current_model = model_option(sess.native_config_options if sess is not None else None)
        if current_model is not None and current_model.current_value == choice:
            return
        backend = self._require_backend()
        with self._suppress(bsid):
            try:
                resp = await asyncio.wait_for(
                    backend.client.set_config_option(
                        config_id=self._model_id(self._name), session_id=bsid, value=choice
                    ),
                    timeout=self._request_timeout,
                )
                if sess is not None and getattr(resp, "config_options", None) is not None:
                    sess.native_config_options = list(resp.config_options)
            except TimeoutError as exc:
                log(f"apply model choice timed out for {canonical_vsid}; stopping backend")
                await self._stop_backend_locked()
                raise BackendGone(f"set_config_option timeout {self._request_timeout:.0f}s") from exc
            except Exception as exc:  # 模型不可用时退回后端默认，不阻塞重建
                log(f"apply model choice failed for {canonical_vsid}: {exc!r}")

    async def _apply_thought_level(
        self,
        canonical_vsid: str,
        bsid: str,
        *,
        backend: BackendProcess | None = None,
        backend_name: str | None = None,
        sess: _Session | None = None,
        native_options: list[Any] | None = None,
    ) -> list[Any] | None:
        """重建或切换后端后按 (会话, 后端) 恢复已选思考深度，已一致或新后端不支持时跳过。"""
        target_name = backend_name or self._name
        saved = self._store.thought_level(canonical_vsid, target_name)
        opts = (
            native_options
            if native_options is not None
            else (sess.native_config_options if sess is not None else None)
        )
        if not saved or not opts:
            return native_options
        native_tl = next((opt for opt in opts if getattr(opt, "category", None) == THOUGHT_LEVEL_ID), None)
        if native_tl is None or getattr(native_tl, "current_value", None) == saved:
            return native_options
        valid_values = _select_option_values(getattr(native_tl, "options", None))
        if valid_values and saved not in valid_values:
            return native_options
        target_backend = backend if backend is not None else self._require_backend()
        with self._suppress(bsid):
            try:
                resp = await asyncio.wait_for(
                    target_backend.client.set_config_option(
                        config_id=str(native_tl.id), session_id=bsid, value=saved
                    ),
                    timeout=self._request_timeout,
                )
                if getattr(resp, "config_options", None) is not None:
                    updated = list(resp.config_options)
                    if sess is not None:
                        sess.native_config_options = updated
                    return updated
            except Exception as exc:  # 思考深度恢复失败不阻塞会话重建
                log(f"apply thought_level failed for {canonical_vsid}: {exc!r}")
        return native_options

    async def _switch(self, vsid: str, target_name: str, raw_model: str) -> list[Any]:
        async with self._backend_lock:
            if any(s.busy for s in self._sessions.values()):
                raise RequestError(PROXY_ERROR_CODE, "有会话尚未结束，turn 边界后再切换后端")
            target = self._backends[target_name]
            sess = self._get_session(vsid)
            canonical = sess.canonical_vsid
            log(f"switch {canonical}: {self._name} -> {target_name} (model {raw_model})")
            new = BackendProcess(target.cmd, self)
            new.env = build_backend_env(target)
            temp_bsid: str | None = None
            try:
                await asyncio.wait_for(new.start(self._init_kwargs or {}), timeout=self._request_timeout)
                created = await self._new_session(new, sess, timeout=self._request_timeout)
                temp_bsid = created.session_id
                # 交接期间先建立反向映射并屏蔽中间状态通知（如空会话的 usage_update(0)）
                self._b2v[temp_bsid] = vsid
                with self._suppress(temp_bsid):
                    default_model = model_option(created.config_options)
                    if not raw_model or (
                        default_model is not None and default_model.current_value == raw_model
                    ):
                        native = list(created.config_options or [])
                        raw_model = raw_model or str(getattr(default_model, "current_value", "") or "")
                    else:
                        resp = await asyncio.wait_for(
                            new.client.set_config_option(
                                config_id=self._model_id(target_name), session_id=temp_bsid, value=raw_model
                            ),
                            timeout=self._request_timeout,
                        )
                        native = list(resp.config_options or [])
                    applied_tl = await self._apply_thought_level(
                        canonical, temp_bsid, backend=new, backend_name=target_name, native_options=native
                    )
                    if applied_tl is not None:
                        native = applied_tl
            except Exception as exc:
                if temp_bsid is not None:
                    self._b2v.pop(temp_bsid, None)
                    self._pending_commands.pop(temp_bsid, None)
                await new.stop()
                raise RequestError(PROXY_ERROR_CODE, f"切换到 {target_name} 失败: {exc}") from exc

            with self._suppress(created.session_id):
                for other_vsid, other in self._sessions.items():
                    if other_vsid != vsid and other.bsid is not None:
                        other.needs_rebuild = True
                        other.bsid = None
                old_backend = self._backend
                self._backend = None
                if old_backend is not None:
                    self._schedule_cleanup(old_backend.stop())
                self._backend = new
                self._name = target_name
                self._cmd = target.cmd
                self._b2v.clear()
                sess.bsid = None
                self._bind(sess, created.session_id)
                self._save_backend_session(sess, turn=self._store.last_turn(canonical))
                sess.native_modes = created.modes
                sess.native_config_options = list(native)
                sess.needs_rebuild = False
                sess.pending_handoff = True
                sess.last_usage = None
                sess.last_prompt_usage = None
                self._store.set_model_choice(canonical, target_name, raw_model)
                self._store.set_setting("last_backend", target_name)
                self._touch(vsid, backend=target_name)
                self._seed_catalog(target_name, native)
                await self._reconcile_mode_after_create(sess, new, created.session_id, push_update=True)
            await self._push_commands(sess, self._pending_commands.pop(created.session_id, None))
            return native

    async def _close_turn(self, sess: _Session, turn: int, reason: str) -> None:
        log(f"backend died during turn {turn} of {sess.canonical_vsid}: {reason}")
        self._cancel_perm_tasks(sess)
        sess.needs_rebuild = True
        if sess.bsid is not None:
            self._b2v.pop(sess.bsid, None)
            sess.bsid = None
        self._store.clear_backend_session(sess.canonical_vsid, self._name)
        self._store.record_turn(sess.canonical_vsid, turn, "cancelled")
        await self._notify(sess.vsid, _format_interrupt_notice(reason))

    async def _notify(self, vsid: str, text: str) -> None:
        try:
            await self._client.session_update(vsid, AgentMessageChunk(content=TextContentBlock(text=text)))
        except Exception:  # 客户端已断开时无需再通知
            pass

    async def _call(self, factory: Any, *, locked: bool = False) -> Any:
        try:
            return await asyncio.wait_for(factory(), timeout=self._request_timeout)
        except TimeoutError as exc:
            log(f"backend request timed out after {self._request_timeout:.0f}s; stopping backend")
            if locked:
                await self._stop_backend_locked()
            else:
                await self._stop_backend()
            raise BackendGone(f"backend request timeout {self._request_timeout:.0f}s") from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            dead = self._backend is None or not self._backend.alive
            if dead or isinstance(exc, (ConnectionError, BrokenPipeError, EOFError)):
                raise BackendGone(str(exc) or exc.__class__.__name__) from exc
            raise

    async def _prompt_with_watchdog(
        self, backend: BackendProcess, bsid: str, prompt: list[Any], kw: dict[str, Any], *, locked: bool = False
    ) -> PromptResponse:
        """turn 期间监控后端静默：超过 stall 阈值就杀掉进程并抛 BackendGone。"""
        backend.touch()
        task = asyncio.create_task(backend.client.prompt(bsid, prompt, **kw))
        try:
            while True:
                idle = time.monotonic() - backend.last_activity
                if idle >= self._stall_timeout:
                    log(f"backend silent for {idle:.0f}s during turn; stopping it")
                    if backend is self._backend:
                        if locked:
                            await self._stop_backend_locked()
                        else:
                            await self._stop_backend()
                    else:
                        await backend.stop()
                    raise BackendGone(f"backend silent for {idle:.0f}s")
                await asyncio.wait({task}, timeout=max(1.0, self._stall_timeout - idle))
                if task.done():
                    if task.cancelled():
                        raise BackendGone("prompt task cancelled")
                    exc = task.exception()
                    if exc is None:
                        return task.result()
                    if not backend.alive or isinstance(exc, (ConnectionError, BrokenPipeError, EOFError)):
                        raise BackendGone(str(exc) or exc.__class__.__name__) from exc
                    raise exc
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


def _extract_client_name(client_info: Any) -> str:
    if client_info is None:
        return ""
    if isinstance(client_info, dict):
        raw = client_info.get("name") or client_info.get("title") or ""
    else:
        raw = getattr(client_info, "name", None) or getattr(client_info, "title", None) or ""
    return str(raw).strip()


def _preview_text(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _mode_config_option(sess: _Session | None) -> Any | None:
    if sess is None:
        return None
    for opt in sess.native_config_options or []:
        if getattr(opt, "category", None) == "mode":
            return opt
    return None


def _thought_level_option(sess: _Session | None) -> Any | None:
    if sess is None:
        return None
    for opt in sess.native_config_options or []:
        if getattr(opt, "category", None) == "thought_level":
            return opt
    return None


def _flatten_select_options(options: Any) -> list[Any]:
    out: list[Any] = []
    for item in options or []:
        value = getattr(item, "value", None)
        if isinstance(value, str):
            out.append(item)
        sub = getattr(item, "options", None)
        if sub:
            out.extend(_flatten_select_options(sub))
    return out


def _select_option_values(options: Any) -> set[str]:
    return {item.value for item in _flatten_select_options(options)}


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    """后台任务的结果已被别处等待或有意丢弃时，避免 asyncio 报 'exception was never retrieved'。"""
    with contextlib.suppress(BaseException):
        task.exception()


def _normalize_mode_value(value: str | None) -> str | None:
    """把任意后端原生 yolo id 归一成对外稳定别名 `yolo`（其余模式原样返回）。"""
    if value is None:
        return None
    return YOLO_MODE_ID if value.lower() in _NATIVE_YOLO_IDS else value


def _map_mode_options(options: Any) -> list[Any]:
    """config option 里把原生 yolo 值替换成 `yolo`，嵌套 select 递归处理。"""
    out: list[Any] = []
    for item in options or []:
        value = getattr(item, "value", None)
        if isinstance(value, str) and value.lower() in _NATIVE_YOLO_IDS:
            out.append(
                SessionConfigSelectOption(value=YOLO_MODE_ID, name=YOLO_MODE.name, description=YOLO_MODE.description)
            )
            continue
        sub = getattr(item, "options", None)
        if sub and hasattr(item, "model_copy"):
            out.append(item.model_copy(update={"options": _map_mode_options(sub)}))
            continue
        out.append(item)
    return out


def _has_native_yolo(modes: SessionModeState | None) -> bool:
    if modes is None:
        return False
    return any(m.id.lower() in _NATIVE_YOLO_IDS for m in modes.available_modes)


def _has_native_yolo_options(options: Any) -> bool:
    for item in options or []:
        value = getattr(item, "value", None)
        if isinstance(value, str) and value.lower() in _NATIVE_YOLO_IDS:
            return True
        sub = getattr(item, "options", None)
        if sub and _has_native_yolo_options(sub):
            return True
    return False


def _has_native_yolo_session(sess: _Session) -> bool:
    if _has_native_yolo(sess.native_modes):
        return True
    opt = _mode_config_option(sess)
    return bool(opt is not None and _has_native_yolo_options(getattr(opt, "options", None)))


def _find_native_yolo_id(sess: _Session) -> str | None:
    if sess.native_modes is not None:
        for m in sess.native_modes.available_modes:
            if m.id.lower() in _NATIVE_YOLO_IDS:
                return m.id
    opt = _mode_config_option(sess)
    if opt is not None:
        for val in _select_option_values(getattr(opt, "options", None)):
            if val.lower() in _NATIVE_YOLO_IDS:
                return val
    return None


def _pick_non_plan_mode(modes: SessionModeState) -> str | None:
    ids = [m.id for m in modes.available_modes if m.id.lower() != "plan"]
    for preferred in ("default", "accept-edits"):
        for mid in ids:
            if mid.lower() == preferred:
                return mid
    return ids[0] if ids else None


def _pick_allow_option(options: Any) -> Any:
    """优先选 allow_once（避免污染后端全局白名单），无则退而选 allow_always。"""
    items = list(options or [])
    for opt in items:
        if getattr(opt, "kind", None) == "allow_once":
            return opt
    for opt in items:
        if getattr(opt, "kind", None) == "allow_always":
            return opt
    return None


def _synth_commands(commands: list[AvailableCommand] | None) -> list[AvailableCommand]:
    owned = {c.name for c in ACPW_COMMANDS}
    rest = [c for c in (commands or []) if c.name not in owned]
    return [*ACPW_COMMANDS, *rest]


def _parse_acpw_command(text: str) -> tuple[str, str] | None:
    """只看首行，既能穿透客户端追加在尾部的上下文后缀，又保留参数文本给后续匹配判断。"""
    stripped = text.lstrip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0].strip()
    m = _ACPW_CMD_RE.match(first_line)
    if not m:
        return None
    return m.group(1).lower(), (m.group(2) or "").strip()


def _prompt_text(blocks: list[Any]) -> str:
    """提取用户消息落库文本，为图片/音频/资源等非文本块保留简短占位符。"""
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            text = getattr(block, "text", "") or ""
            if text:
                parts.append(text)
            continue
        if kind == "image":
            tag = "[image]"
        elif kind == "audio":
            tag = "[audio]"
        elif kind == "resource_link":
            ref = getattr(block, "name", None) or getattr(block, "uri", None)
            tag = f"[resource: {ref}]" if ref else "[resource]"
        elif kind == "resource":
            res = getattr(block, "resource", None)
            uri = getattr(res, "uri", None) if res is not None else None
            tag = f"[resource: {uri}]" if uri else "[resource]"
        elif kind:
            tag = f"[{kind}]"
        else:
            continue
        if parts and not parts[-1].endswith(("\n", " ")):
            parts.append("\n")
        parts.append(tag)
    return "".join(parts)


def _system_prompt_mode(
    init_resp: InitializeResponse | None,
) -> Literal["standard", "antigravity_meta", "none", "unknown"]:
    if init_resp is None:
        return "unknown"
    caps = init_resp.agent_capabilities
    if caps is None:
        return "none"
    session_caps = caps.session_capabilities
    if session_caps is not None and session_caps.system_prompt is not None:
        return "standard"
    meta = caps.field_meta
    if isinstance(meta, dict):
        ag = meta.get("antigravity")
        if isinstance(ag, dict):
            sp = ag.get("systemPrompt")
            if isinstance(sp, dict) and sp.get("append"):
                return "antigravity_meta"
    return "none"


def _extract_system_prompt_text(sp: Any) -> str:
    if sp is None:
        return ""
    if isinstance(sp, str):
        return sp.strip()
    if isinstance(sp, SystemPrompt):
        return "\n".join(t for b in sp.content if (t := _block_text(b))).strip()
    if isinstance(sp, dict):
        content = sp.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                elif hasattr(item, "text") and getattr(item, "text", None):
                    parts.append(str(item.text))
            return "\n".join(parts).strip()
        if isinstance(content, str):
            return content.strip()
        if isinstance(sp.get("append"), str):
            return sp["append"].strip()
    return ""


def _join_nonempty(*parts: str | None) -> str | None:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(cleaned) if cleaned else None


def _merge_system_prompt(user_sp: Any, extra_append: str | None) -> tuple[Any, str | None]:
    user_text = _extract_system_prompt_text(user_sp)
    append_text = _join_nonempty(user_text, extra_append)
    if not extra_append:
        return user_sp, append_text
    if user_sp is None:
        return SystemPrompt(mode="append", content=[TextContentBlock(text=extra_append)]), append_text
    if isinstance(user_sp, SystemPrompt):
        merged = user_sp.model_copy(update={"content": [*user_sp.content, TextContentBlock(text=extra_append)]})
        return merged, append_text
    if isinstance(user_sp, str):
        return append_text, append_text
    if isinstance(user_sp, dict):
        content = user_sp.get("content")
        if isinstance(content, list):
            return {**user_sp, "content": [*content, {"type": "text", "text": extra_append}]}, append_text
    return SystemPrompt(mode="append", content=[TextContentBlock(text=append_text or extra_append)]), append_text


def _prepend_system_prompt(user_sp: Any, prefix: str | None) -> Any:
    """把客户端追加的指令（`--append-system-prompt-file`）拼在会话 system_prompt 之前，顺序固定。"""
    if not prefix:
        return user_sp
    if user_sp is None:
        return SystemPrompt(mode="append", content=[TextContentBlock(text=prefix)])
    if isinstance(user_sp, SystemPrompt):
        return user_sp.model_copy(update={"content": [TextContentBlock(text=prefix), *user_sp.content]})
    if isinstance(user_sp, str):
        return f"{prefix}\n\n{user_sp}" if user_sp.strip() else prefix
    if isinstance(user_sp, dict):
        content = user_sp.get("content")
        if isinstance(content, list):
            return {**user_sp, "content": [{"type": "text", "text": prefix}, *content]}
    text = _extract_system_prompt_text(user_sp)
    return f"{prefix}\n\n{text}" if text and text.strip() else prefix


def _block_text(block: Any) -> str:
    return getattr(block, "text", "") or ""


def _coalesce(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    for role, text in rows:
        if merged and merged[-1][0] == role:
            merged[-1] = (role, merged[-1][1] + text)
        else:
            merged.append((role, text))
    return merged


def _transcript(rows: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'用户' if role == 'user' else '助手'}: {text}" for role, text in rows)


def _tail_utf8_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限从尾部保留完整字符，避免多字节字符被腰斩。"""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    sliced = raw[-max_bytes:]
    idx = 0
    while idx < len(sliced) and 0x80 <= sliced[idx] < 0xC0:
        idx += 1
    return sliced[idx:].decode("utf-8")


def _truncate_transcript(rows: list[tuple[str, str]], max_chars: int, max_bytes: int | None = None) -> str:
    full = _transcript(rows)
    over_chars = max_chars > 0 and len(full) > max_chars
    over_bytes = max_bytes is not None and max_bytes > 0 and len(full.encode("utf-8")) > max_bytes
    if not over_chars and not over_bytes:
        return full
    marker = "...[更早的对话已截断]...\n"
    marker_bytes = len(marker.encode("utf-8"))
    if max_bytes is not None and max_bytes > 0 and max_bytes <= marker_bytes:
        return _tail_utf8_bytes(marker.rstrip(), max_bytes)
    if max_chars > 0 and max_chars <= len(marker):
        return marker.rstrip()[:max_chars]
    tail = full
    if max_chars > 0:
        keep = max_chars - len(marker)
        if len(tail) > keep:
            tail = tail[-keep:]
    if max_bytes is not None and max_bytes > 0:
        keep_bytes = max_bytes - marker_bytes
        tail = _tail_utf8_bytes(tail, keep_bytes)
    return marker + tail if tail else marker.rstrip()


def _catalog_signature(data: dict[str, Any] | None) -> tuple[Any, Any] | None:
    if data is None:
        return None
    return (data.get("option_id"), data.get("options"))


def _format_interrupt_notice(reason: str) -> str:
    detail = reason.strip()
    if detail.startswith("backend silent for "):
        duration = detail.removeprefix("backend silent for ")
        return (
            f"\n\n后端已静默超过 {duration}，ACPW 看门狗已主动中断并重置后端"
            "（常见原因：上游模型响应卡死，或长命令输出被缓冲无进展；可通过 ACPW_STALL_TIMEOUT 调大阈值）。"
            "文件改动已保留，重新发送即可。"
        )
    if "timeout" in detail.lower():
        return f"\n\n后端请求超时（{detail}），本轮已取消。文件改动已保留，重新发送即可。"
    suffix = f"（{detail}，可能是进程退出、断连或额度耗尽）" if detail else "（可能是额度耗尽或进程退出）"
    return f"\n\n后端已中断{suffix}，本轮已取消。文件改动已保留，重新发送即可。"


def _canonicalize_value(val: Any) -> Any:
    if hasattr(val, "model_dump"):
        return val.model_dump(mode="json", exclude_none=True)
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in val.items() if v is not None}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(item) for item in val]
    return val


def _mcp_server_map(servers: Any) -> dict[str, Any]:
    if not servers or not isinstance(servers, (list, tuple)):
        return {}
    result: dict[str, Any] = {}
    for idx, item in enumerate(servers):
        dumped = _canonicalize_value(item)
        name = dumped.get("name") if isinstance(dumped, dict) else None
        key = str(name) if name else f"#{idx}"
        result[key] = dumped
    return result


def _mcp_server_names(servers: Any) -> list[str]:
    return sorted(_mcp_server_map(servers).keys())


def _format_session_usage(sess: _Session) -> list[str]:
    lines: list[str] = []
    if sess.last_usage is not None:
        used = sess.last_usage.used
        size = sess.last_usage.size
        pct = f" ({used / size * 100:.1f}%)" if size > 0 else ""
        ctx = f"`{used:,} / {size:,}` tokens{pct}" if size > 0 else f"`{used:,}` tokens"
        if sess.last_usage.cost is not None:
            ctx += f" · 费用 `{sess.last_usage.cost.amount:g} {sess.last_usage.cost.currency}`"
        lines.append(f"- **当前会话上下文**: {ctx}")
    if sess.last_prompt_usage is not None:
        u = sess.last_prompt_usage
        details = [f"输入 `{u.input_tokens:,}`", f"输出 `{u.output_tokens:,}`"]
        if u.thought_tokens:
            details.append(f"思考 `{u.thought_tokens:,}`")
        if u.cached_read_tokens:
            details.append(f"缓存读取 `{u.cached_read_tokens:,}`")
        lines.append(f"- **最近一轮 Token**: 总计 `{u.total_tokens:,}`（{' / '.join(details)}）")
    if not lines:
        lines.append("- **当前会话上下文**: 后端尚未上报")
    return lines
