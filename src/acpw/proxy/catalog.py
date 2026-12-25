from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from acp.schema import ConfigOptionUpdate, SessionConfigOptionSelect, SessionConfigSelectOption

from acpw.config import Backend
from acpw.errors import BackendGone
from acpw.log import log
from acpw.models import dump_model, join_model, model_option, probe_backend_catalog, probe_models, split_model
from acpw.proxy.backend import BackendProcess
from acpw.proxy.handoff import _catalog_signature
from acpw.proxy.modes import (
    _default_alias_native_id,
    _flatten_select_options,
    _map_mode_options,
    _normalize_mode_for_session,
    _select_option_values,
)
from acpw.proxy.state import (
    PROBE_FAILURE_BACKOFF,
    THOUGHT_LEVEL_ID,
    YOLO_MODE,
    YOLO_MODE_ID,
    _ModelEntry,
    _Session,
)

if TYPE_CHECKING:
    from acpw.proxy.agent import ProxyAgent


def seed_catalog(agent: ProxyAgent, name: str, native: Any) -> None:
    data = dump_model(model_option(native))
    if data is not None:
        agent._store.cache_models(name, data)


def record_default_model(agent: ProxyAgent, vsid: str, backend_name: str, native: Any) -> None:
    """首次建会话或重建无显式选择时记下后端实际默认模型，便于 acpw status 与 /acpw:status 准确展示。"""
    if agent._store.model_choice(vsid, backend_name) is not None:
        return
    chosen = model_option(native)
    if chosen is not None and chosen.current_value:
        agent._store.set_model_choice(vsid, backend_name, chosen.current_value)


async def probe_missing(agent: ProxyAgent, cwd: str) -> None:
    """后台刷新缺失/过期的模型目录：客户端建会话不能被其它后端的探测拖慢。"""
    now = time.monotonic()
    targets: dict[str, Backend] = {}
    for name, backend in agent._backends.items():
        if name == agent._name or agent._store.cached_models(name) is not None:
            continue
        if name in agent._probe_failed and now - agent._probe_failed[name] < PROBE_FAILURE_BACKOFF:
            continue
        targets[name] = backend
    if targets:
        schedule_stale_probe(agent, targets, cwd)


def schedule_stale_probe(agent: ProxyAgent, targets: dict[str, Backend], cwd: str) -> None:
    if agent._closed:
        return
    agent._probe_pending.update(targets)
    if agent._probe_task is not None and not agent._probe_task.done():
        return

    async def _refresh() -> None:
        while agent._probe_pending:
            batch, cwd_now = dict(agent._probe_pending), cwd
            agent._probe_pending.clear()
            try:
                await agent._run_probe_batch(batch, cwd_now, notify_on_change=True)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log(f"background model probe failed: {exc!r}")
                return

    task = asyncio.create_task(_refresh())
    agent._probe_task = task
    agent._bg_tasks.add(task)
    task.add_done_callback(agent._bg_tasks.discard)
    task.add_done_callback(lambda _t: reschedule_pending_probe(agent, cwd))


def reschedule_pending_probe(agent: ProxyAgent, cwd: str) -> None:
    """处理“刷新任务刚好结束、pending 又进来”的竞态，避免新目标一直没人探测。"""
    if not agent._closed and agent._probe_pending:
        schedule_stale_probe(agent, {}, cwd)


async def run_probe_batch(
    agent: ProxyAgent,
    targets: dict[str, Backend],
    cwd: str,
    *,
    notify_on_change: bool,
    probe_fn: Callable[[Backend, str], Any],
) -> None:
    leased: dict[str, Backend] = {}
    for name, backend in targets.items():
        if agent._store.acquire_probe_lease(name, owner=agent._probe_owner):
            leased[name] = backend
        else:
            log(f"skipping model probe for {name}: lease held by another acpw process")
    if not leased:
        return

    old_sigs = {
        name: _catalog_signature(agent._store.cached_models(name, ttl=None))
        for name in leased
    }

    async def _probe_one(
        backend: Backend,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
        if probe_fn is probe_models:
            return await probe_backend_catalog(backend, cwd)
        try:
            data = await probe_fn(backend, cwd)
            return data, None, (None if data is not None else "探测失败")
        except Exception as exc:
            return None, None, (str(exc).strip() or exc.__class__.__name__)

    try:
        results = await asyncio.gather(*(_probe_one(backend) for backend in leased.values()))
    finally:
        for name in leased:
            agent._store.release_probe_lease(name, owner=agent._probe_owner)

    if agent._closed:
        return
    ready: list[str] = []
    changed = False
    for (name, probed_backend), (data, init_data, err_msg) in zip(leased.items(), results, strict=False):
        # 探测期间配置可能已被 /acpw:reload 删除或替换：丢弃过期结果，避免覆盖新配置
        if agent._backends.get(name) != probed_backend:
            continue
        if init_data is not None:
            agent._store.cache_backend_init(name, probed_backend.cmd, init_data)
        if data is not None:
            agent._store.cache_models(name, data)
            agent._probe_failed.pop(name, None)
            agent._probe_errors.pop(name, None)
            ready.append(name)
            if _catalog_signature(data) != old_sigs[name]:
                changed = True
        else:
            agent._probe_failed[name] = time.monotonic()
            agent._probe_errors[name] = err_msg or "探测失败"
    log(f"probed model catalogs: {', '.join(ready) or 'none'}")
    if notify_on_change and changed and not agent._closed and agent._client is not None:
        for sess in list(agent._sessions.values()):
            with contextlib.suppress(Exception):
                await agent._client.session_update(
                    sess.vsid,
                    ConfigOptionUpdate(config_options=synth_options(agent, sess.vsid, sess.native_config_options)),
                )


def model_id(agent: ProxyAgent, name: str) -> str:
    data = agent._store.cached_models(name, ttl=None) or {}
    return str(data.get("option_id") or "model")


def is_model_config(agent: ProxyAgent, config_id: str) -> bool:
    return config_id == model_id(agent, agent._name) or config_id == "model"


def aggregate_model_option(agent: ProxyAgent, vsid: str) -> SessionConfigOptionSelect | None:
    # 展示聚合菜单时容忍缓存超过 TTL（永不因 10 分钟过期导致下拉菜单突然消失）
    current_catalog = agent._store.cached_models(agent._name, ttl=None)
    if current_catalog is None:
        return None
    scores = agent._store.model_usage_scores()
    ranked: list[tuple[int, float, float, int, SessionConfigSelectOption]] = []
    valid: set[str] = set()
    seq = 0
    for name in agent._backends:
        data = agent._store.cached_models(name, ttl=None)
        if not data:
            continue
        for item in data.get("options", []):
            raw_val = item["value"]
            value = join_model(name, raw_val)
            valid.add(value)
            label = item.get("name") or raw_val
            opt = SessionConfigSelectOption(value=value, name=f"{name} / {label}")
            usage = scores.get((name, raw_val))
            if usage is not None and usage[0] > 0.0:
                score, last_used_at = usage
                ranked.append((0, -score, -last_used_at, seq, opt))
            else:
                ranked.append((1, 0.0, 0.0, seq, opt))
            seq += 1
    if not ranked:
        return None
    # 跨后端按时间衰减使用分从高到低置顶；未用过的保持原后端与原始顺序
    ranked.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    options = [r[4] for r in ranked]
    current = None
    chosen = agent._store.model_choice(agent._db_vsid(vsid), agent._name)
    if chosen:
        current = join_model(agent._name, chosen)
    if current not in valid:
        fallback = current_catalog.get("current")
        candidate = join_model(agent._name, fallback) if fallback else None
        current = candidate if candidate in valid else options[0].value
    return SessionConfigOptionSelect(
        id=model_id(agent, agent._name),
        name="Model",
        category="model",
        type="select",
        current_value=current,
        options=options,
    )


def model_entries(agent: ProxyAgent, vsid: str) -> tuple[list[_ModelEntry], str | None]:
    agg = aggregate_model_option(agent, vsid)
    if agg is None:
        return [], None
    scores = agent._store.model_usage_scores()
    entries: list[_ModelEntry] = []
    for idx, opt in enumerate(agg.options, start=1):
        backend_name, raw = split_model(opt.value)
        bname = backend_name or agent._name
        entries.append(
            _ModelEntry(
                index=idx,
                backend=bname,
                raw_model=raw,
                full_value=opt.value,
                label=opt.name or opt.value,
                frequent=(bname, raw) in scores,
            )
        )
    return entries, agg.current_value


def default_entry_for_backend(
    agent: ProxyAgent, vsid: str, backend_name: str, entries: list[_ModelEntry]
) -> _ModelEntry | None:
    by_backend = [e for e in entries if e.backend == backend_name]
    if not by_backend:
        return None
    chosen = agent._store.model_choice(agent._db_vsid(vsid), backend_name)
    if chosen:
        for e in by_backend:
            if e.raw_model == chosen:
                return e
    catalog = agent._store.cached_models(backend_name, ttl=None) or {}
    fallback = catalog.get("current")
    if fallback:
        for e in by_backend:
            if e.raw_model == fallback:
                return e
    return by_backend[0]


def resolve_model_target(
    agent: ProxyAgent, vsid: str, arg: str, entries: list[_ModelEntry]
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

    for bname in agent._backends:
        if bname.lower() == ql:
            chosen = default_entry_for_backend(agent, vsid, bname, entries)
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


def synth_mode_option(sess: _Session | None, option: Any) -> Any:
    if sess is None or not isinstance(option, SessionConfigOptionSelect):
        return option
    if option.options and not isinstance(option.options[0], SessionConfigSelectOption):
        return option
    default_alias = _default_alias_native_id(sess)
    mapped = _map_mode_options(option.options, default_alias=default_alias)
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
    current = YOLO_MODE_ID if sess.yolo else (_normalize_mode_for_session(sess, native_current) or native_current)
    valid = _select_option_values(mapped)
    if current not in valid:
        current = option.current_value
    if current == option.current_value and mapped == list(option.options or []):
        return option
    return option.model_copy(update={"options": mapped, "current_value": current})


def synth_options(agent: ProxyAgent, vsid: str, native: Any) -> list[Any]:
    sess = agent._sessions.get(vsid)
    options = list(native or [])
    model = aggregate_model_option(agent, vsid)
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
            out.append(synth_mode_option(sess, option))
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


async def apply_choice(
    agent: ProxyAgent, canonical_vsid: str, bsid: str, *, sess: _Session | None = None
) -> None:
    choice = agent._store.model_choice(canonical_vsid, agent._name)
    if not choice:
        return
    current_model = model_option(sess.native_config_options if sess is not None else None)
    if current_model is not None and current_model.current_value == choice:
        return
    backend = agent._require_backend()
    with agent._suppress(bsid):
        try:
            resp = await asyncio.wait_for(
                backend.client.set_config_option(
                    config_id=model_id(agent, agent._name), session_id=bsid, value=choice
                ),
                timeout=agent._request_timeout,
            )
            if sess is not None and getattr(resp, "config_options", None) is not None:
                sess.native_config_options = list(resp.config_options)
        except TimeoutError as exc:
            log(f"apply model choice timed out for {canonical_vsid}; stopping backend")
            await agent._stop_backend_locked()
            raise BackendGone(f"set_config_option timeout {agent._request_timeout:.0f}s") from exc
        except Exception as exc:  # 模型不可用时退回后端默认，不阻塞重建
            log(f"apply model choice failed for {canonical_vsid}: {exc!r}")


async def apply_thought_level(
    agent: ProxyAgent,
    canonical_vsid: str,
    bsid: str,
    *,
    backend: BackendProcess | None = None,
    backend_name: str | None = None,
    sess: _Session | None = None,
    native_options: list[Any] | None = None,
) -> list[Any] | None:
    """重建或切换后端后按 (会话, 后端) 恢复已选思考深度，已一致或新后端不支持时跳过。"""
    target_name = backend_name or agent._name
    saved = agent._store.thought_level(canonical_vsid, target_name)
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
    target_backend = backend if backend is not None else agent._require_backend()
    with agent._suppress(bsid):
        try:
            resp = await asyncio.wait_for(
                target_backend.client.set_config_option(
                    config_id=str(native_tl.id), session_id=bsid, value=saved
                ),
                timeout=agent._request_timeout,
            )
            if getattr(resp, "config_options", None) is not None:
                updated = list(resp.config_options)
                if sess is not None:
                    sess.native_config_options = updated
                return updated
        except Exception as exc:  # 思考深度恢复失败不阻塞会话重建
            log(f"apply thought_level failed for {canonical_vsid}: {exc!r}")
    return native_options
