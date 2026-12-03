from __future__ import annotations

import asyncio
import contextlib
import os
import time
from typing import Any, cast

from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AuthenticateResponse,
    ClientCapabilities,
    ClientSessionCapabilities,
    CompactionCapabilities,
    ConfigOptionUpdate,
    Implementation,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    RequestPermissionResponse,
    SessionCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfoUpdate,
    SessionTitleCapabilities,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SetSessionConfigOptionResponse,
    SetSessionTitleResponse,
    TextContentBlock,
    UserMessageChunk,
)

from acpw.bridge import Bridge
from acpw.config import Backend
from acpw.errors import BackendGone
from acpw.log import log
from acpw.models import dump_model, join_model, model_option, probe_models, split_model
from acpw.proxy.backend import BackendProcess
from acpw.store import Store

HANDOFF_HEADER = "你正在接续一个被中断的会话。下面是此前的对话，请在此基础上继续，不要重复已完成的工作。\n\n"


class ProxyAgent:
    """对客户端伪装成单个 ACP agent，内部持有可替换的后端。"""

    def __init__(
        self, backends: list[Backend], store: Store, backend_name: str | None = None, *, unstable: bool = False
    ) -> None:
        assert backends, "at least one backend"
        self._backends = {b.name: b for b in backends}
        self._name = backend_name if backend_name in self._backends else backends[0].name
        self._cmd = self._backends[self._name].cmd
        self._store = store
        self._unstable = unstable
        self._client: Any = None
        self._backend: BackendProcess | None = None
        self._init_kwargs: dict[str, Any] | None = None
        self._v2b: dict[str, str] = {}
        self._b2v: dict[str, str] = {}
        self._cwd: dict[str, str] = {}
        self._turn: dict[str, int] = {}
        self._needs_rebuild: set[str] = set()
        self._busy: set[str] = set()
        self._perm_tasks: set[asyncio.Task[Any]] = set()
        self._suppress = False
        self._client_compaction = False
        self._request_timeout = float(os.environ.get("ACPW_REQUEST_TIMEOUT", "120"))
        self._stall_timeout = float(os.environ.get("ACPW_STALL_TIMEOUT", "600"))
        self._bridges: dict[str, Bridge] = {}

    def on_connect(self, conn: Any) -> None:
        self._client = conn

    # ---- Agent 侧 ----

    async def initialize(
        self, protocol_version: int, client_capabilities: Any = None, client_info: Any = None, **kw: Any
    ) -> InitializeResponse:
        self._init_kwargs = {
            "protocol_version": protocol_version,
            "client_capabilities": self._upgrade_client_caps(client_capabilities),
            "client_info": client_info,
        }
        await self._spawn_backend()
        backend_init = self._require_backend().init_response
        assert backend_init is not None
        caps = backend_init.agent_capabilities
        # 只声明 ACPW 真正实现的能力，其余一律不声明（能力向下取交集）
        return InitializeResponse(
            protocol_version=backend_init.protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=caps.prompt_capabilities if caps else None,
                mcp_capabilities=caps.mcp_capabilities if caps else None,
                session_capabilities=SessionCapabilities(title=SessionTitleCapabilities())
                if self._unstable
                else None,
            ),
            agent_info=Implementation(name="acpw", title="ACPW", version="0.0.4"),
        )

    async def authenticate(self, method_id: str, **kw: Any) -> AuthenticateResponse | None:
        return await self._require_backend().client.authenticate(method_id, **kw)

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: Any = None,
        system_prompt: Any = None,
        **kw: Any,
    ) -> NewSessionResponse:
        if self._backend is None or not self._backend.alive:
            await self._spawn_backend()
        backend = self._require_backend()
        vsid = self._store.claim_vsid(cwd)
        created = await self._new_session(
            backend.client,
            self._name,
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
        )
        self._bind(vsid, created.session_id, cwd)
        self._store.touch(vsid, self._name, os.getpid())
        log(f"new_session {vsid} -> backend {created.session_id}")
        self._seed_catalog(self._name, created.config_options)
        await self._probe_missing(cwd)
        return NewSessionResponse(
            session_id=vsid,
            modes=created.modes,
            config_options=self._synth_options(vsid, created.config_options),
        )

    async def load_session(self, cwd: str, session_id: str, mcp_servers: Any = None, **kw: Any) -> LoadSessionResponse:
        self._cwd.setdefault(session_id, cwd)
        await self._ensure_session(session_id)
        self._store.touch(session_id, self._name, os.getpid())
        await self._probe_missing(cwd)
        for kind, payload in self._store.timeline(session_id):
            if kind == "message":
                role, text = payload
                chunk = (
                    UserMessageChunk(content=TextContentBlock(text=text))
                    if role == "user"
                    else AgentMessageChunk(content=TextContentBlock(text=text))
                )
                await self._client.session_update(session_id, chunk)
            elif self._client_compaction:
                cid, status, summary = payload
                update = SessionUpdateCompactionUpdate(
                    compaction_id=cid,
                    status=status,
                    summary=[TextContentBlock(text=summary)] if summary else None,
                )
                await self._client.session_update(session_id, update)
        log(f"load_session {session_id} replayed from store")
        return LoadSessionResponse(config_options=self._synth_options(session_id, None))

    async def prompt(self, session_id: str, prompt: list[Any], **kw: Any) -> PromptResponse:
        text = "".join(getattr(b, "text", "") for b in prompt if getattr(b, "type", None) == "text")
        turn = self._turn.get(session_id)
        if turn is None:
            turn = self._store.last_turn(session_id)
        turn += 1
        self._turn[session_id] = turn
        self._store.add_message(session_id, turn, "user", text)

        self._busy.add(session_id)
        try:
            try:
                await self._ensure_session(session_id)
                self._store.touch(session_id, self._name, os.getpid())
                backend = self._require_backend()
                resp = await self._prompt_with_watchdog(backend, self._v2b[session_id], prompt, kw)
            except BackendGone as exc:
                await self._close_turn(session_id, turn, str(exc))
                return PromptResponse(stop_reason="cancelled")
        finally:
            self._busy.discard(session_id)

        self._store.record_turn(session_id, turn, resp.stop_reason)
        self._store.touch(session_id, self._name, os.getpid())
        return resp

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kw: Any
    ) -> SetSessionConfigOptionResponse:
        await self._ensure_session(session_id)
        if config_id == "model" and isinstance(value, str):
            target, raw = split_model(value)
            if target is not None and target != self._name:
                if target not in self._backends:
                    raise RequestError(-32602, f"未知后端 {target}")
                if session_id in self._busy:
                    raise RequestError(-32000, "本轮尚未结束，turn 边界后再切换后端")
                native = await self._switch(session_id, target, raw)
                return SetSessionConfigOptionResponse(config_options=self._synth_options(session_id, native))
            value = raw

        backend = self._require_backend()
        resp = await self._call(
            lambda: backend.client.set_config_option(
                config_id=config_id, session_id=self._v2b[session_id], value=value
            )
        )
        if config_id == "model":
            chosen = model_option(resp.config_options)
            if chosen is not None:
                self._store.set_model_choice(session_id, self._name, chosen.current_value)
        return SetSessionConfigOptionResponse(config_options=self._synth_options(session_id, resp.config_options))

    async def set_session_title(self, session_id: str, title: str, **kw: Any) -> SetSessionTitleResponse:
        title = title.strip()
        if not title:
            raise RequestError(-32602, "title must not be empty")
        self._store.set_title(session_id, title)
        log(f"title {session_id}: {title}")
        return SetSessionTitleResponse(title=title)

    async def cancel(self, session_id: str, **kw: Any) -> None:
        bsid = self._v2b.get(session_id)
        backend = self._backend
        if bsid and backend is not None and backend.alive:
            try:
                await asyncio.wait_for(backend.client.cancel(bsid), timeout=10)
            except Exception as exc:  # 后端卡死时不能拖住客户端的 cancel
                log(f"cancel {bsid} failed: {exc!r}")

    async def shutdown(self) -> None:
        for name in list(self._bridges):
            await self._close_bridge(name)
        await self._stop_backend()
        self._store.close()
        log("down")

    # ---- 后端转发 ----

    async def forward_update(self, bsid: str, update: Any) -> None:
        vsid = self._b2v.get(bsid)
        if vsid is None or self._suppress:
            return
        if isinstance(update, SessionUpdateCompactionUpdate):
            summary = None if update.summary is None else "".join(_block_text(b) for b in update.summary)
            self._store.apply_compaction(vsid, update.compaction_id, status=update.status, summary=summary)
            if not self._client_compaction:
                return
        elif isinstance(update, SessionUpdateCompactionSummaryChunk):
            self._store.apply_compaction(vsid, update.compaction_id, chunk=_block_text(update.content))
            if not self._client_compaction:
                return
        elif isinstance(update, ConfigOptionUpdate):
            if self._suppress:
                return
            chosen = model_option(update.config_options)
            if chosen is not None:
                self._store.set_model_choice(vsid, self._name, chosen.current_value)
            await self._client.session_update(
                vsid, ConfigOptionUpdate(config_options=self._synth_options(vsid, update.config_options))
            )
            return
        elif isinstance(update, AgentMessageChunk):
            text = getattr(update.content, "text", "") or ""
            if text:
                self._store.add_message(vsid, self._turn.get(vsid, 0), "assistant", text)
        elif isinstance(update, SessionInfoUpdate):
            if update.title is not None:
                if self._store.get_title(vsid) is not None:
                    return  # 用户已命名，标题归 acpw 所有，不让后端覆盖
                self._store.set_title(vsid, update.title)
            await self._client.session_update(vsid, update)
            return
        await self._client.session_update(vsid, update)

    async def forward_permission(self, vsid: str, tool_call: Any, options: Any) -> RequestPermissionResponse:
        task = asyncio.current_task()
        if task is not None:
            self._perm_tasks.add(task)
        try:
            return await self._client.request_permission(vsid, tool_call, options)
        finally:
            if task is not None:
                self._perm_tasks.discard(task)

    # ---- 内部 ----

    def _require_backend(self) -> BackendProcess:
        assert self._backend is not None, "backend not spawned"
        return self._backend

    async def _spawn_backend(self) -> None:
        await self._stop_backend()
        self._needs_rebuild.update(self._v2b)
        self._v2b.clear()
        self._b2v.clear()
        self._backend = BackendProcess(self._cmd, self)
        try:
            init = await asyncio.wait_for(self._backend.start(self._init_kwargs or {}), timeout=self._request_timeout)
        except TimeoutError as exc:
            log(f"backend handshake timed out after {self._request_timeout:.0f}s")
            await self._stop_backend()
            raise BackendGone(f"backend handshake timeout {self._request_timeout:.0f}s") from exc
        caps = init.agent_capabilities
        log(f"backend up: {' '.join(self._cmd)} (loadSession={bool(caps and caps.load_session)})")

    async def _stop_backend(self) -> None:
        if self._backend is not None:
            await self._backend.stop()
            self._backend = None

    def _bridge_for(self, name: str) -> Bridge | None:
        backend = self._backends.get(name)
        if backend is None or backend.bridge is None:
            return None
        bridge = self._bridges.get(name)
        if bridge is None:
            bridge = Bridge(backend.bridge)
            self._bridges[name] = bridge
        return bridge

    async def _close_bridge(self, name: str) -> None:
        bridge = self._bridges.pop(name, None)
        if bridge is not None:
            try:
                await bridge.close()
            except Exception as exc:  # 清理阶段尽力而为
                log(f"bridge {name} close failed: {exc!r}")

    async def _mcp_servers(self, name: str, extra: Any) -> Any:
        """客户端注入的 mcpServers + 该后端配置的桥（本机 fs/shell），桥不可用时降级为原列表。"""
        bridge = self._bridge_for(name)
        if bridge is None:
            return extra
        entry = await bridge.mcp_server()
        if entry is None:
            log(f"bridge {bridge.name} for backend {name} unavailable; continuing without it")
            return extra
        return [*(extra or []), entry]

    async def _new_session(self, client: Any, name: str, *, timeout: float | None = None, **kw: Any) -> Any:
        """new_session 统一入口：附加桥 MCP；后端拒绝桥条目时退回无桥重试一次。"""
        extra = kw.pop("mcp_servers", None)
        mcp = await self._mcp_servers(name, extra)

        async def attempt(servers: Any) -> Any:
            def factory() -> Any:
                return client.new_session(mcp_servers=servers, **kw)

            if timeout is None:
                return await self._call(factory)
            return await asyncio.wait_for(factory(), timeout=timeout)

        try:
            return await attempt(mcp)
        except BackendGone:
            raise
        except Exception as exc:
            if mcp is extra:
                raise
            log(f"new_session with bridge mcp on {name} failed: {exc!r}; retrying without it")
            await self._close_bridge(name)
            return await attempt(extra)

    async def _ensure_session(self, vsid: str) -> None:
        if self._backend is None or not self._backend.alive:
            await self._spawn_backend()
        backend = self._require_backend()
        if vsid in self._v2b and vsid not in self._needs_rebuild:
            return
        cwd = self._cwd.get(vsid, ".")
        created = await self._new_session(backend.client, self._name, cwd=cwd, mcp_servers=[])
        self._bind(vsid, created.session_id, cwd)
        self._needs_rebuild.discard(vsid)
        self._seed_catalog(self._name, created.config_options)
        await self._apply_choice(vsid, created.session_id)
        await self._inject_handoff(vsid, created.session_id)

    def _bind(self, vsid: str, bsid: str, cwd: str) -> None:
        self._v2b[vsid] = bsid
        self._b2v[bsid] = vsid
        self._cwd.setdefault(vsid, cwd)

    async def _inject_handoff(self, vsid: str, bsid: str, backend: BackendProcess | None = None) -> None:
        material = self._handoff_material(vsid)
        if material is None:
            return
        compacted = self._store.latest_completed(vsid) is not None
        log(f"inject handoff for {vsid} ({'summary+tail' if compacted else 'full history'} -> {bsid})")
        target = backend if backend is not None else self._require_backend()
        self._suppress = True
        try:
            await self._prompt_with_watchdog(target, bsid, [TextContentBlock(text=HANDOFF_HEADER + material)], {})
        except BackendGone:
            raise
        except Exception as exc:  # 注入失败不影响主流程，交接降级为空
            log(f"handoff injection failed: {exc!r}")
        finally:
            self._suppress = False

    def _handoff_material(self, vsid: str) -> str | None:
        compacted = self._store.latest_completed(vsid)
        if compacted is not None:
            summary, anchor = compacted
            tail = _coalesce(self._store.history(vsid, after_id=anchor))
            parts = [f"【历史压缩摘要】\n{summary}"]
            if tail:
                parts.append("【压缩之后的对话】\n" + _transcript(tail))
            return "\n\n".join(parts)
        history = _coalesce(self._store.history(vsid))
        return _transcript(history) if history else None

    def _upgrade_client_caps(self, caps: Any) -> ClientCapabilities:
        """对后端声明 compaction 支持以拿到结构化压缩事件；对真实客户端是否转发另行记录。"""
        base = cast(ClientCapabilities, caps) if caps is not None else ClientCapabilities()
        upgraded = base.model_copy(deep=True)
        session = upgraded.session or ClientSessionCapabilities()
        self._client_compaction = session.compaction is not None
        session.compaction = CompactionCapabilities()
        upgraded.session = session
        return upgraded

    # ---- 模型目录：把各后端的模型合成一个选择器，值编码为 backend/model ----

    def _seed_catalog(self, name: str, native: Any) -> None:
        data = dump_model(model_option(native))
        if data is not None:
            self._store.cache_models(name, data)

    async def _probe_missing(self, cwd: str) -> None:
        todo = {
            name: backend
            for name, backend in self._backends.items()
            if name != self._name and self._store.cached_models(name) is None
        }
        if not todo:
            return
        results = await asyncio.gather(*(probe_models(backend, cwd) for backend in todo.values()))
        ready = []
        for name, data in zip(todo, results, strict=False):
            if data is not None:
                self._store.cache_models(name, data)
                ready.append(name)
        log(f"probed model catalogs: {', '.join(ready) or 'none'}")

    def _model_id(self, name: str) -> str:
        data = self._store.cached_models(name) or {}
        return str(data.get("option_id") or "model")

    def _aggregate(self, vsid: str) -> SessionConfigOptionSelect | None:
        if self._store.cached_models(self._name) is None:
            return None
        options: list[SessionConfigSelectOption] = []
        valid: set[str] = set()
        for name in self._backends:
            data = self._store.cached_models(name)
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
        chosen = self._store.model_choice(vsid, self._name)
        if chosen:
            current = join_model(self._name, chosen)
        if current not in valid:
            fallback = (self._store.cached_models(self._name) or {}).get("current")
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

    def _synth_options(self, vsid: str, native: Any) -> list[Any]:
        options = list(native or [])
        model = self._aggregate(vsid)
        if model is None:
            return options
        out: list[Any] = []
        replaced = False
        for option in options:
            if getattr(option, "category", None) == "model":
                if not replaced:
                    out.append(model)
                    replaced = True
                continue
            out.append(option)
        if not replaced:
            out.insert(0, model)
        return out

    async def _apply_choice(self, vsid: str, bsid: str) -> None:
        choice = self._store.model_choice(vsid, self._name)
        if not choice:
            return
        backend = self._require_backend()
        self._suppress = True
        try:
            await asyncio.wait_for(
                backend.client.set_config_option(
                    config_id=self._model_id(self._name), session_id=bsid, value=choice
                ),
                timeout=self._request_timeout,
            )
        except TimeoutError as exc:
            log(f"apply model choice timed out for {vsid}; stopping backend")
            await self._stop_backend()
            raise BackendGone(f"set_config_option timeout {self._request_timeout:.0f}s") from exc
        except Exception as exc:  # 模型不可用时退回后端默认，不阻塞重建
            log(f"apply model choice failed for {vsid}: {exc!r}")
        finally:
            self._suppress = False

    async def _switch(self, vsid: str, target_name: str, raw_model: str) -> list[Any]:
        target = self._backends[target_name]
        cwd = self._cwd.get(vsid, ".")
        log(f"switch {vsid}: {self._name} -> {target_name} (model {raw_model})")
        new = BackendProcess(target.cmd, self)
        try:
            await asyncio.wait_for(new.start(self._init_kwargs or {}), timeout=self._request_timeout)
            created = await self._new_session(
                new.client, target_name, cwd=cwd, mcp_servers=[], timeout=self._request_timeout
            )
            resp = await asyncio.wait_for(
                new.client.set_config_option(
                    config_id=self._model_id(target_name), session_id=created.session_id, value=raw_model
                ),
                timeout=self._request_timeout,
            )
            native = list(resp.config_options or [])
            self._suppress = True
            try:
                await self._inject_handoff(vsid, created.session_id, backend=new)
            finally:
                self._suppress = False
        except Exception as exc:
            await new.stop()
            raise RequestError(-32000, f"切换到 {target_name} 失败: {exc}") from exc

        for other in list(self._v2b):
            if other != vsid:
                self._needs_rebuild.add(other)
        await self._stop_backend()
        self._backend = new
        self._name = target_name
        self._cmd = target.cmd
        self._v2b.clear()
        self._b2v.clear()
        self._bind(vsid, created.session_id, cwd)
        self._store.set_model_choice(vsid, target_name, raw_model)
        self._store.set_setting("last_backend", target_name)
        self._store.touch(vsid, target_name, os.getpid())
        self._seed_catalog(target_name, native)
        return native

    async def _close_turn(self, vsid: str, turn: int, reason: str) -> None:
        log(f"backend died during turn {turn} of {vsid}: {reason}")
        for task in list(self._perm_tasks):
            if task is not asyncio.current_task():
                task.cancel()
        self._perm_tasks.clear()
        self._needs_rebuild.add(vsid)
        self._v2b.pop(vsid, None)
        self._store.record_turn(vsid, turn, "cancelled")
        await self._notify(vsid, "后端已中断（可能是额度耗尽或进程退出），本轮已取消。文件改动已保留，重新发送即可。")

    async def _notify(self, vsid: str, text: str) -> None:
        try:
            await self._client.session_update(vsid, AgentMessageChunk(content=TextContentBlock(text=text)))
        except Exception:  # 客户端已断开时无需再通知
            pass

    async def _call(self, factory: Any) -> Any:
        try:
            return await asyncio.wait_for(factory(), timeout=self._request_timeout)
        except TimeoutError as exc:
            log(f"backend request timed out after {self._request_timeout:.0f}s; stopping backend")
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
        self, backend: BackendProcess, bsid: str, prompt: list[Any], kw: dict[str, Any]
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
