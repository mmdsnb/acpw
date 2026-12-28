from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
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
    SessionDeleteCapabilities,
    SessionInfo,
    SessionInfoUpdate,
    SessionListCapabilities,
    SessionModeState,
    SessionResumeCapabilities,
    SessionSystemPromptCapabilities,
    SessionTitleCapabilities,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SetSessionTitleResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
    UserMessageChunk,
)

from acpw import __version__
from acpw.config import Backend, build_backend_env
from acpw.errors import BackendGone
from acpw.log import log
from acpw.models import (
    model_option,
    probe_models,
    release_session,
    split_model,
)
from acpw.proxy.backend import BackendProcess
from acpw.proxy.catalog import (
    aggregate_model_option,
    apply_choice,
    apply_thought_level,
    default_entry_for_backend,
    is_model_config,
    model_entries,
    model_id,
    probe_missing,
    record_default_model,
    resolve_model_target,
    run_probe_batch,
    schedule_stale_probe,
    seed_catalog,
    synth_mode_option,
    synth_options,
)
from acpw.proxy.commands import (
    ACPW_COMMANDS,
    ACPW_EXPORT_COMMAND,
    ACPW_MODE_COMMAND,
    ACPW_MODEL_COMMAND,
    ACPW_RELOAD_COMMAND,
    ACPW_RENAME_COMMAND,
    ACPW_RETRY_COMMAND,
    ACPW_STATUS_COMMAND,
    ACPW_SYNC_COMMAND,
    ACPW_USAGE_COMMAND,
    _parse_acpw_command,
    _synth_commands,
    maybe_handle_acpw_command,
    prepare_retry,
)
from acpw.proxy.handoff import (
    _block_text,
    _canonicalize_value,
    _coalesce,
    _extract_client_name,
    _format_interrupt_notice,
    _iso_utc,
    _mcp_server_map,
    _mcp_server_names,
    _merge_system_prompt,
    _prepend_system_prompt,
    _prompt_text,
    _system_prompt_mode,
    _tail_utf8_bytes,
    _truncate_transcript,
)
from acpw.proxy.modes import (
    _capture_native_default_mode,
    _find_native_yolo_id,
    _has_native_yolo_session,
    _mode_config_option,
    _normalize_mode_for_session,
    _pick_allow_option,
    _resolve_native_mode_id,
    _select_option_values,
    _thought_level_option,
    enable_proxy_yolo,
    is_mode_config,
    notify_mode,
    notify_mode_config,
    reconcile_mode_after_create,
    synth_modes,
    update_native_mode_id,
)
from acpw.proxy.state import (
    _THOUGHT_LEVEL_COMPAT_IDS,
    DEFAULT_FALLBACK_MODE,
    HANDOFF_FOOTER,
    HANDOFF_HEADER,
    MODEL_PROBE_WAIT,
    PROBE_FAILURE_BACKOFF,
    PROXY_ERROR_CODE,
    THOUGHT_LEVEL_ID,
    YOLO_MODE,
    YOLO_MODE_ID,
    _ModelEntry,
    _Session,
)
from acpw.store import Store

__all__ = [
    "ACPW_COMMANDS",
    "ACPW_EXPORT_COMMAND",
    "ACPW_MODE_COMMAND",
    "ACPW_MODEL_COMMAND",
    "ACPW_RELOAD_COMMAND",
    "ACPW_RENAME_COMMAND",
    "ACPW_RETRY_COMMAND",
    "ACPW_STATUS_COMMAND",
    "ACPW_SYNC_COMMAND",
    "ACPW_USAGE_COMMAND",
    "DEFAULT_FALLBACK_MODE",
    "HANDOFF_FOOTER",
    "HANDOFF_HEADER",
    "MODEL_PROBE_WAIT",
    "PROBE_FAILURE_BACKOFF",
    "PROXY_ERROR_CODE",
    "THOUGHT_LEVEL_ID",
    "YOLO_MODE",
    "YOLO_MODE_ID",
    "ProxyAgent",
    "_format_interrupt_notice",
]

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
        config_loader: Callable[[], list[Backend]] | None = None,
    ) -> None:
        assert backends, "at least one backend"
        self._backends = {b.name: b for b in backends}
        self._name = backend_name if backend_name in self._backends else backends[0].name
        self._cmd = self._backends[self._name].cmd
        self._store = store
        self._unstable = unstable
        self._explicit_backend = explicit_backend
        self._append_system_prompt = append_system_prompt
        self._config_loader = config_loader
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
        self._probe_errors: dict[str, str] = {}
        self._probe_owner = f"{os.getpid()}:{uuid.uuid4().hex[:8]}"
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

    def _cache_init_response(
        self, backend_name: str, cmd: Sequence[str], init_resp: InitializeResponse | None
    ) -> None:
        if init_resp is None:
            return
        with contextlib.suppress(Exception):
            self._store.cache_backend_init(
                backend_name,
                cmd,
                init_resp.model_dump(mode="json", by_alias=True, exclude_none=True),
            )

    def _cached_init_response(self, backend_name: str, cmd: Sequence[str]) -> InitializeResponse | None:
        raw = self._store.cached_backend_init(backend_name, cmd=cmd)
        if raw is None:
            return None
        try:
            import acp as _acp

            wire_ctx = getattr(_acp, "WIRE_VALIDATION_CONTEXT", None)
            if wire_ctx is not None:
                return InitializeResponse.model_validate(raw, context=wire_ctx)
            return InitializeResponse.model_validate(raw)
        except Exception:
            return None

    async def _ensure_backend_started(self) -> None:
        if self._backend is not None and self._backend.alive:
            return
        async with self._backend_lock:
            if self._backend is None or not self._backend.alive:
                await self._spawn_backend_locked()

    async def _init_backend_for_handshake(self) -> InitializeResponse | None:
        """initialize 优先命中已缓存能力（延迟到建/恢复会话时再按目标后端精准拉起），无缓存走短预算。"""
        existing = self._backend
        if existing is not None and existing.alive and existing.init_response is not None:
            return existing.init_response
        cached = self._cached_init_response(self._name, self._cmd)
        if cached is not None:
            log(f"initialize: using cached capabilities for {self._name} (deferred backend spawn)")
            return cached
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
            if self._backend is not None and self._backend.alive and self._backend.init_response is not None:
                return self._backend.init_response
            await self._spawn_backend_locked()
            backend = self._require_backend()
            # 防止并发初始化重复拉起：已有任务在等锁时直接复用结果
            assert backend.init_response is not None
            return backend.init_response

    async def authenticate(self, method_id: str, **kw: Any) -> AuthenticateResponse | None:
        await self._ensure_backend_started()
        return cast(
            AuthenticateResponse | None,
            await self._call(lambda: self._require_backend().client.authenticate(method_id, **kw)),
        )

    async def logout(self, **kw: Any) -> LogoutResponse:
        await self._ensure_backend_started()
        resp = await self._call(lambda: self._require_backend().client.logout(**kw))
        return cast(LogoutResponse, resp) if resp is not None else LogoutResponse()

    async def auth_status(self, **kw: Any) -> AuthStatusResponse:
        await self._ensure_backend_started()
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
            sess = _Session(
                vsid="",
                canonical_vsid="",
                cwd=cwd,
                additional_directories=additional_directories,
                mcp_servers=mcp_servers,
                system_prompt=system_prompt,
            )
            created = await self._new_session(backend, sess)
            vsid = self._store.claim_vsid(cwd)
            sess.vsid = vsid
            sess.canonical_vsid = vsid
            self._sessions[vsid] = sess
            self._bind(sess, created.session_id)
            self._save_backend_session(sess, turn=0)
            sess.native_modes = created.modes
            sess.native_config_options = list(created.config_options) if created.config_options is not None else None
            _capture_native_default_mode(sess)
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
        prompt_usage = getattr(resp, "token_usage", None)
        if prompt_usage is None:
            prompt_usage = getattr(resp, "usage", None)
        if prompt_usage is not None:
            sess.last_prompt_usage = prompt_usage
        self._store.record_turn(canonical, turn, resp.stop_reason)
        chosen_model = model_option(sess.native_config_options)
        active_model = (
            chosen_model.current_value
            if chosen_model is not None and chosen_model.current_value
            else self._store.last_model(canonical, self._name)
        )
        if active_model:
            self._store.record_model_usage(self._name, active_model)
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
            requested = _normalize_mode_for_session(sess, value)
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
            else:
                resolved_mode = _resolve_native_mode_id(sess, requested)
                if resolved_mode is not None:
                    value = resolved_mode
            sess.yolo = False
            self._store.set_mode(sess.canonical_vsid, store_mode)
            mode_opt = _mode_config_option(sess)
            if mode_opt is not None:
                config_id = str(mode_opt.id)
            if (
                mode_opt is None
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
        requested = _normalize_mode_for_session(sess, mode_id) or mode_id
        if requested == YOLO_MODE_ID:
            native_yolo = _find_native_yolo_id(sess)
            if native_yolo is None:
                await self._enable_proxy_yolo(sess)
                return SetSessionModeResponse()
            mode_id = native_yolo
        else:
            resolved_mode = _resolve_native_mode_id(sess, requested)
            if resolved_mode is not None:
                mode_id = resolved_mode

        sess.yolo = False
        self._store.set_mode(sess.canonical_vsid, requested)
        mode_opt = _mode_config_option(sess)
        # 后端未声明 modes 但通过 configOptions(category=mode) 暴露模式（如 opencode v2.6.7）：回译走 set_config_option
        if sess.native_modes is None and mode_opt is not None:
            backend = self._require_backend()
            assert sess.bsid is not None
            resp_opt = await self._call(
                lambda: backend.client.set_config_option(
                    config_id=str(mode_opt.id), session_id=sess.bsid, value=mode_id
                )
            )
            sess.native_config_options = list(resp_opt.config_options) if resp_opt.config_options is not None else None
            await self._notify_mode(session_id, requested)
            await self._notify_mode_config(sess)
            return SetSessionModeResponse()
        # 后端未声明任何模式且用户切回默认模式时，由代理层本地切回，不向后端发不支持的请求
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
                norm_mode = _normalize_mode_for_session(sess, update.current_mode_id)
                if norm_mode is not None and norm_mode != update.current_mode_id:
                    update = update.model_copy(update={"current_mode_id": norm_mode})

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
        return model_entries(self, vsid)

    def _default_entry_for_backend(
        self, vsid: str, backend_name: str, entries: list[_ModelEntry]
    ) -> _ModelEntry | None:
        return default_entry_for_backend(self, vsid, backend_name, entries)

    def _resolve_model_target(
        self, vsid: str, arg: str, entries: list[_ModelEntry]
    ) -> tuple[_ModelEntry | None, list[_ModelEntry]]:
        return resolve_model_target(self, vsid, arg, entries)

    async def _maybe_handle_acpw_command(self, session_id: str, text: str) -> bool:
        return await maybe_handle_acpw_command(self, session_id, text)

    async def _prepare_retry(
        self, session_id: str, arg: str
    ) -> list[Any] | Literal["handled", "passthrough"]:
        return await prepare_retry(self, session_id, arg)

    # ---- 模式与代理层 YOLO ----

    def _synth_modes(self, sess: _Session) -> SessionModeState:
        return synth_modes(sess)

    def _update_native_mode_id(self, sess: _Session, mode_id: str) -> None:
        update_native_mode_id(sess, mode_id)

    def _is_mode_config(self, sess: _Session, config_id: str) -> bool:
        return is_mode_config(sess, config_id)

    async def _enable_proxy_yolo(self, sess: _Session) -> None:
        await enable_proxy_yolo(self, sess)

    async def _notify_mode(self, vsid: str, mode_id: str) -> None:
        await notify_mode(self, vsid, mode_id)

    async def _notify_mode_config(self, sess: _Session) -> None:
        await notify_mode_config(self, sess)

    async def _reconcile_mode_after_create(
        self, sess: _Session, backend: BackendProcess, bsid: str, *, push_update: bool
    ) -> None:
        await reconcile_mode_after_create(self, sess, backend, bsid, push_update=push_update)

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
        self._cache_init_response(self._name, self._cmd, init)
        self._probe_failed.pop(self._name, None)
        self._probe_errors.pop(self._name, None)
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
                sess.default_native_mode_id = None
                _capture_native_default_mode(sess)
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
                sess.default_native_mode_id = None
                _capture_native_default_mode(sess)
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
        return (
            _truncate_transcript(history, self._handoff_max_chars, max_bytes, keep_head=True)
            if history
            else None
        )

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
        seed_catalog(self, name, native)

    def _record_default_model(self, vsid: str, backend_name: str, native: Any) -> None:
        record_default_model(self, vsid, backend_name, native)

    async def _probe_missing(self, cwd: str) -> None:
        await probe_missing(self, cwd)

    def _schedule_stale_probe(self, targets: dict[str, Backend], cwd: str) -> None:
        schedule_stale_probe(self, targets, cwd)

    async def _run_probe_batch(
        self, targets: dict[str, Backend], cwd: str, *, notify_on_change: bool
    ) -> None:
        await run_probe_batch(self, targets, cwd, notify_on_change=notify_on_change, probe_fn=probe_models)

    def _model_id(self, name: str) -> str:
        return model_id(self, name)

    def _is_model_config(self, config_id: str) -> bool:
        return is_model_config(self, config_id)

    def _aggregate(self, vsid: str) -> SessionConfigOptionSelect | None:
        return aggregate_model_option(self, vsid)

    def _synth_mode_option(self, sess: _Session | None, option: Any) -> Any:
        return synth_mode_option(sess, option)

    def _synth_options(self, vsid: str, native: Any) -> list[Any]:
        return synth_options(self, vsid, native)

    async def _apply_choice(self, canonical_vsid: str, bsid: str, *, sess: _Session | None = None) -> None:
        await apply_choice(self, canonical_vsid, bsid, sess=sess)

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
        return await apply_thought_level(
            self,
            canonical_vsid,
            bsid,
            backend=backend,
            backend_name=backend_name,
            sess=sess,
            native_options=native_options,
        )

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
                sess.default_native_mode_id = None
                _capture_native_default_mode(sess)
                sess.needs_rebuild = False
                sess.pending_handoff = True
                sess.last_usage = None
                sess.last_prompt_usage = None
                self._store.set_model_choice(canonical, target_name, raw_model)
                self._store.set_setting("last_backend", target_name)
                self._touch(vsid, backend=target_name)
                self._cache_init_response(target_name, target.cmd, new.init_response)
                self._probe_failed.pop(target_name, None)
                self._probe_errors.pop(target_name, None)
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


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    """后台任务的结果已被别处等待或有意丢弃时，避免 asyncio 报 'exception was never retrieved'。"""
    with contextlib.suppress(BaseException):
        task.exception()
