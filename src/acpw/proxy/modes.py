from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any

from acp.schema import ConfigOptionUpdate, CurrentModeUpdate, SessionConfigSelectOption, SessionModeState

from acpw.log import log
from acpw.proxy.backend import BackendProcess
from acpw.proxy.state import (
    _DEFAULT_MODE_PREFERRED,
    _NATIVE_YOLO_IDS,
    DEFAULT_FALLBACK_MODE,
    YOLO_MODE,
    YOLO_MODE_ID,
    _Session,
)

if TYPE_CHECKING:
    from acpw.proxy.agent import ProxyAgent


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


def _normalize_mode_value(value: str | None) -> str | None:
    """把任意后端原生 yolo id 归一成对外稳定别名 `yolo`（其余模式原样返回）。"""
    if value is None:
        return None
    return YOLO_MODE_ID if value.lower() in _NATIVE_YOLO_IDS else value


def _native_mode_values(sess: _Session | None) -> list[str]:
    if sess is None:
        return []
    if sess.native_modes is not None:
        return [str(m.id) for m in sess.native_modes.available_modes]
    opt = _mode_config_option(sess)
    if opt is not None:
        return [str(item.value) for item in _flatten_select_options(getattr(opt, "options", None))]
    return []


def _capture_native_default_mode(sess: _Session) -> None:
    """记录后端新建/恢复会话时的初始非 plan/非 yolo 模式，用于无 default 选项的后端（如 opencode build）。"""
    cur: str | None = None
    if sess.native_modes is not None:
        cur = sess.native_modes.current_mode_id
    else:
        opt = _mode_config_option(sess)
        if opt is not None:
            raw = getattr(opt, "current_value", None)
            cur = str(raw) if isinstance(raw, str) else None
    if cur and cur.lower() != "plan" and cur.lower() not in _NATIVE_YOLO_IDS:
        sess.default_native_mode_id = cur


def _find_native_default_id(sess: _Session | None) -> str | None:
    """定位当前后端对应的原生默认模式 ID（优先原生 default，无则选初始/首选执行模式如 build）。"""
    values = _native_mode_values(sess)
    if not values:
        return None
    for val in values:
        if val.lower() == DEFAULT_FALLBACK_MODE.id:
            return val
    non_plan = [v for v in values if v.lower() != "plan" and v.lower() not in _NATIVE_YOLO_IDS]
    if not non_plan:
        return values[0]
    if sess is not None and sess.default_native_mode_id in non_plan:
        return sess.default_native_mode_id
    for preferred in _DEFAULT_MODE_PREFERRED:
        for val in non_plan:
            if val.lower() == preferred:
                return val
    return non_plan[0]


def _default_alias_native_id(sess: _Session | None) -> str | None:
    """当后端原生模式不含 `default` 时，返回应被对外映射为 `default` 的原生 ID（如 opencode 的 `build`）。"""
    values = _native_mode_values(sess)
    if not values or any(v.lower() == DEFAULT_FALLBACK_MODE.id for v in values):
        return None
    return _find_native_default_id(sess)


def _normalize_mode_for_session(sess: _Session | None, value: str | None) -> str | None:
    if value is None:
        return None
    norm = _normalize_mode_value(value)
    if norm is None or norm == YOLO_MODE_ID:
        return norm
    alias = _default_alias_native_id(sess)
    if alias is not None and value == alias:
        return DEFAULT_FALLBACK_MODE.id
    return norm


def _resolve_native_mode_id(sess: _Session, requested: str) -> str | None:
    """把客户端传入的逻辑模式值（如 default / yolo）回译为当前后端认识的原生模式 ID。"""
    norm = _normalize_mode_value(requested) or requested
    if norm == YOLO_MODE_ID:
        return _find_native_yolo_id(sess)
    if norm == DEFAULT_FALLBACK_MODE.id:
        return _find_native_default_id(sess)
    return requested


def _map_mode_options(options: Any, *, default_alias: str | None = None) -> list[Any]:
    """config option 里把原生 yolo 替换成 `yolo`，无 `default` 时把原生默认项（如 build）归一为 `default`。"""
    out: list[Any] = []
    for item in options or []:
        value = getattr(item, "value", None)
        if isinstance(value, str) and value.lower() in _NATIVE_YOLO_IDS:
            out.append(
                SessionConfigSelectOption(value=YOLO_MODE_ID, name=YOLO_MODE.name, description=YOLO_MODE.description)
            )
            continue
        if isinstance(value, str) and default_alias is not None and value == default_alias:
            if hasattr(item, "model_copy"):
                out.append(item.model_copy(update={"value": DEFAULT_FALLBACK_MODE.id}))
            else:
                out.append(
                    SessionConfigSelectOption(
                        value=DEFAULT_FALLBACK_MODE.id,
                        name=getattr(item, "name", DEFAULT_FALLBACK_MODE.name),
                        description=getattr(item, "description", DEFAULT_FALLBACK_MODE.description),
                    )
                )
            continue
        sub = getattr(item, "options", None)
        if sub and hasattr(item, "model_copy"):
            out.append(item.model_copy(update={"options": _map_mode_options(sub, default_alias=default_alias)}))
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
                return str(m.id)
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


def synth_modes(sess: _Session) -> SessionModeState:
    """合成会话模式：恒定包含 default 与 yolo，若后端未原生声明 YOLO 则补充代理层放通项。"""
    native = sess.native_modes
    if native is None:
        mode_opt = _mode_config_option(sess)
        if mode_opt is not None:
            raw_cur = getattr(mode_opt, "current_value", None)
            norm_cur = _normalize_mode_for_session(sess, raw_cur) or DEFAULT_FALLBACK_MODE.id
            return SessionModeState(
                current_mode_id=YOLO_MODE_ID if sess.yolo else norm_cur,
                available_modes=[DEFAULT_FALLBACK_MODE, YOLO_MODE],
            )
        return SessionModeState(
            current_mode_id=YOLO_MODE_ID if sess.yolo else DEFAULT_FALLBACK_MODE.id,
            available_modes=[DEFAULT_FALLBACK_MODE, YOLO_MODE],
        )
    default_alias = _default_alias_native_id(sess)
    modes = []
    for m in native.available_modes:
        if m.id.lower() in _NATIVE_YOLO_IDS:
            modes.append(YOLO_MODE)
        elif default_alias is not None and m.id == default_alias:
            modes.append(m.model_copy(update={"id": DEFAULT_FALLBACK_MODE.id}))
        else:
            modes.append(m)
    if not any(m.id == YOLO_MODE_ID for m in modes):
        modes.append(YOLO_MODE)
    native_current = _normalize_mode_for_session(sess, native.current_mode_id) or native.current_mode_id
    current = YOLO_MODE_ID if sess.yolo else native_current
    return SessionModeState(current_mode_id=current, available_modes=modes)


def update_native_mode_id(sess: _Session, mode_id: str) -> None:
    if sess.native_modes is not None:
        sess.native_modes = sess.native_modes.model_copy(update={"current_mode_id": mode_id})


def is_mode_config(sess: _Session, config_id: str) -> bool:
    if config_id == "mode":
        return True
    for opt in sess.native_config_options or []:
        if getattr(opt, "category", None) == "mode" and getattr(opt, "id", None) == config_id:
            return True
    return False


async def notify_mode(agent: ProxyAgent, vsid: str, mode_id: str) -> None:
    if agent._client is None:
        return
    with contextlib.suppress(Exception):
        await agent._client.session_update(vsid, CurrentModeUpdate(current_mode_id=mode_id))


async def notify_mode_config(agent: ProxyAgent, sess: _Session) -> None:
    if agent._client is None or _mode_config_option(sess) is None:
        return
    with contextlib.suppress(Exception):
        await agent._client.session_update(
            sess.vsid,
            ConfigOptionUpdate(config_options=agent._synth_options(sess.vsid, sess.native_config_options)),
        )


async def _leave_plan_mode(
    agent: ProxyAgent, sess: _Session, backend: BackendProcess, bsid: str, *, locked: bool
) -> None:
    """开启代理层 YOLO 前若后端正停在 plan 模式，切回执行模式避免卡在只读态（兼容 modes 与 configOptions）。"""
    native = sess.native_modes
    if native is not None and native.current_mode_id.lower() == "plan":
        fallback = _pick_non_plan_mode(native)
        if fallback is not None:
            try:
                if locked:
                    await asyncio.wait_for(
                        backend.client.set_session_mode(session_id=bsid, mode_id=fallback),
                        timeout=agent._request_timeout,
                    )
                else:
                    await agent._call(lambda: backend.client.set_session_mode(session_id=bsid, mode_id=fallback))
                update_native_mode_id(sess, fallback)
            except Exception as exc:
                log(f"leave plan mode before yolo on {sess.vsid} failed: {exc!r}")
        return
    mode_opt = _mode_config_option(sess)
    cur = getattr(mode_opt, "current_value", None) if mode_opt is not None else None
    if isinstance(cur, str) and cur.lower() == "plan" and mode_opt is not None:
        fallback = _find_native_default_id(sess)
        if fallback is not None and fallback.lower() != "plan":
            try:
                if locked:
                    resp = await asyncio.wait_for(
                        backend.client.set_config_option(config_id=mode_opt.id, session_id=bsid, value=fallback),
                        timeout=agent._request_timeout,
                    )
                else:
                    resp = await agent._call(
                        lambda: backend.client.set_config_option(
                            config_id=mode_opt.id, session_id=bsid, value=fallback
                        )
                    )
                if getattr(resp, "config_options", None) is not None:
                    sess.native_config_options = list(resp.config_options)
            except Exception as exc:
                log(f"leave plan mode (config) before yolo on {sess.vsid} failed: {exc!r}")


async def enable_proxy_yolo(agent: ProxyAgent, sess: _Session) -> None:
    """开启代理层 YOLO：若后端正停在 plan 模式，先切回执行模式避免卡在只读态。"""
    if sess.bsid is not None and agent._backend is not None and agent._backend.alive:
        await _leave_plan_mode(agent, sess, agent._require_backend(), sess.bsid, locked=False)
    sess.yolo = True
    agent._store.set_mode(sess.canonical_vsid, YOLO_MODE_ID)
    log(f"mode {sess.canonical_vsid}: {YOLO_MODE_ID} (proxy yolo)")
    await notify_mode(agent, sess.vsid, YOLO_MODE_ID)
    await notify_mode_config(agent, sess)


async def reconcile_mode_after_create(
    agent: ProxyAgent, sess: _Session, backend: BackendProcess, bsid: str, *, push_update: bool
) -> None:
    """重建或跨后端切换后对齐模式与 YOLO 状态（持 _backend_lock 期间调用，不走 _call）。"""
    desired = (
        YOLO_MODE_ID
        if sess.yolo
        else _normalize_mode_value(agent._store.get_mode(sess.canonical_vsid))
    )
    with agent._suppress(bsid):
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
                                timeout=agent._request_timeout,
                            )
                            update_native_mode_id(sess, native_yolo)
                        elif mode_opt is not None:
                            resp = await asyncio.wait_for(
                                backend.client.set_config_option(
                                    config_id=mode_opt.id, session_id=bsid, value=native_yolo
                                ),
                                timeout=agent._request_timeout,
                            )
                            if resp.config_options is not None:
                                sess.native_config_options = list(resp.config_options)
                    except Exception as exc:
                        log(f"reconcile native yolo {native_yolo} on {sess.vsid} failed: {exc!r}")
            else:
                sess.yolo = True
                await _leave_plan_mode(agent, sess, backend, bsid, locked=True)
        else:
            sess.yolo = False
            native_target = _resolve_native_mode_id(sess, desired) if desired is not None else None
            native = sess.native_modes
            mode_opt = _mode_config_option(sess)
            if (
                native_target is not None
                and native is not None
                and any(m.id == native_target for m in native.available_modes)
                and native.current_mode_id != native_target
            ):
                try:
                    await asyncio.wait_for(
                        backend.client.set_session_mode(session_id=bsid, mode_id=native_target),
                        timeout=agent._request_timeout,
                    )
                    update_native_mode_id(sess, native_target)
                except Exception as exc:
                    log(f"restore mode {native_target} on {sess.vsid} failed: {exc!r}")
            elif (
                native_target is not None
                and native is None
                and mode_opt is not None
                and native_target in _select_option_values(getattr(mode_opt, "options", None))
                and getattr(mode_opt, "current_value", None) != native_target
            ):
                try:
                    resp = await asyncio.wait_for(
                        backend.client.set_config_option(
                            config_id=mode_opt.id, session_id=bsid, value=native_target
                        ),
                        timeout=agent._request_timeout,
                    )
                    if resp.config_options is not None:
                        sess.native_config_options = list(resp.config_options)
                except Exception as exc:
                    log(f"restore mode (config) {native_target} on {sess.vsid} failed: {exc!r}")
    if push_update:
        await notify_mode(agent, sess.vsid, synth_modes(sess).current_mode_id)
