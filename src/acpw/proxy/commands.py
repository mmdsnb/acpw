from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from acp.exceptions import RequestError
from acp.schema import (
    AvailableCommand,
    AvailableCommandInput,
    ConfigOptionUpdate,
    SessionInfoUpdate,
    TextContentBlock,
    UnstructuredCommandInput,
)

from acpw.config import Backend
from acpw.export import format_export
from acpw.models import MODEL_SEP, join_model, model_option
from acpw.proxy.handoff import _format_session_usage, _preview_text
from acpw.proxy.modes import _flatten_select_options, _has_native_yolo_session, _mode_config_option
from acpw.proxy.state import (
    _NATIVE_YOLO_IDS,
    MODEL_PROBE_WAIT,
    _ModeEntry,
    _ModelEntry,
    _Session,
)
from acpw.usage import run_usage_command

if TYPE_CHECKING:
    from acpw.proxy.agent import ProxyAgent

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
ACPW_RELOAD_COMMAND = AvailableCommand(
    name="acpw:reload",
    description="原地重启当前后端并重建会话（重载二进制、本地 MCP/Skill、模型目录及配置；用法: /acpw:reload）",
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
    ACPW_RELOAD_COMMAND,
)
_ACPW_CMD_RE = re.compile(r"^/acpw:([a-z0-9_-]+)(?:\s+(.*))?$", re.IGNORECASE)
_CMD_ARG_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:@+-]+$")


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


def _format_probe_warnings(agent: ProxyAgent) -> str | None:
    items = [
        f"`{name}`（{err}）"
        for name, err in agent._probe_errors.items()
        if name in agent._backends and err
    ]
    if not items:
        return None
    return "、".join(items)


def format_model_list(entries: list[_ModelEntry], current: str | None, *, header: str | None = None) -> str:
    lines: list[str] = []
    if header:
        lines.append(header)
    elif current:
        lines.append(f"当前模型: `{current}`")
    frequent = [e for e in entries if e.frequent]
    rest = [e for e in entries if not e.frequent]

    def _append_entry(e: _ModelEntry) -> None:
        suffix = f" — {e.label}" if e.label != e.full_value else ""
        cur = " **(当前)**" if e.full_value == current else ""
        lines.append(f"- `{e.index}` `{e.full_value}`{suffix}{cur}")

    if frequent:
        lines.append("\n### 常用\n")
        for e in frequent:
            _append_entry(e)
    grouped: dict[str, list[_ModelEntry]] = {}
    for e in rest:
        grouped.setdefault(e.backend, []).append(e)
    for bname, items in grouped.items():
        lines.append(f"\n### {bname}\n")
        for e in items:
            _append_entry(e)
    lines.append("\n切换用法: `/acpw:model <序号 | 后端名 | 后端/模型 | 关键词>`")
    return "\n".join(lines)


def mode_entries(agent: ProxyAgent, sess: _Session) -> tuple[list[_ModeEntry], str]:
    mode_opt = _mode_config_option(sess)
    if sess.native_modes is None and mode_opt is not None:
        synth_opt = agent._synth_mode_option(sess, mode_opt)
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
    modes = agent._synth_modes(sess)
    entries = [
        _ModeEntry(index=idx, mode_id=m.id, name=m.name or m.id, description=m.description)
        for idx, m in enumerate(modes.available_modes, start=1)
    ]
    return entries, modes.current_mode_id


def resolve_mode_target(arg: str, entries: list[_ModeEntry]) -> tuple[_ModeEntry | None, list[_ModeEntry]]:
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


def format_mode_list(
    sess: _Session, entries: list[_ModeEntry], current: str, *, header: str | None = None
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


def format_sync_list(
    agent: ProxyAgent,
    rows: list[tuple[str, str, str | None, str | None, int, float]],
    *,
    header: str,
    show_cwd: bool,
) -> str:
    lines = [header, ""]
    for idx, (vsid, row_cwd, title, backend, turns, updated_at) in enumerate(rows, start=1):
        label = _preview_text(title or agent._store.first_user_text(vsid) or "(无标题)", 48)
        model = agent._store.last_model(vsid, backend) if backend else None
        model_tag = join_model(backend, model) if backend and model else (backend or "未知后端")
        eps = agent._store.session_endpoints(vsid)
        id_tag = f"`{vsid}` (+{len(eps) - 1})" if len(eps) > 1 else f"`{vsid}`"
        stamp = time.strftime("%m-%d %H:%M", time.localtime(updated_at))
        cwd_part = f" · `{row_cwd}`" if show_cwd else ""
        lines.append(f"- `{idx}` {id_tag} — **{label}**（{turns} 轮 · `{model_tag}` · {stamp}{cwd_part}）")
    lines.append("\n绑定用法: `/acpw:sync <会话ID | 序号>`；查看全部目录: `/acpw:sync all`")
    return "\n".join(lines)


async def maybe_handle_acpw_command(agent: ProxyAgent, session_id: str, text: str) -> bool:
    parsed = _parse_acpw_command(text)
    if parsed is None:
        return False
    cmd, arg = parsed
    if cmd == "model":
        return await handle_model_command(agent, session_id, arg)
    if cmd == "mode":
        return await handle_mode_command(agent, session_id, arg)
    if cmd == "rename":
        return await handle_rename_command(agent, session_id, arg)
    if cmd == "status":
        return await handle_status_command(agent, session_id, arg)
    if cmd == "sync":
        return await handle_sync_command(agent, session_id, arg)
    if cmd == "usage":
        return await handle_usage_command(agent, session_id, arg)
    if cmd == "export":
        return await handle_export_command(agent, session_id, arg)
    if cmd == "reload":
        return await handle_reload_command(agent, session_id, arg)
    if arg and not _CMD_ARG_TOKEN_RE.match(arg):
        return False
    names = "、".join(f"/{c.name}" for c in ACPW_COMMANDS)
    await agent._notify(session_id, f"未知的 ACPW 命令: `/acpw:{cmd}`\n\n可用命令: {names}")
    return True


async def handle_model_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))

    sess = agent._get_session(session_id)
    try:
        await agent._ensure_session(session_id)
    except Exception as exc:
        if arg and not is_token:
            return False
        await agent._notify(session_id, f"无法获取模型列表：{exc}")
        return True

    await agent._probe_missing(sess.cwd)
    # 用户主动查/切模型时值得等一下探测结果；建会话路径仍然不等
    probed = agent._probe_task
    if probed is not None and not probed.done():
        with contextlib.suppress(Exception):
            await asyncio.wait_for(asyncio.shield(probed), timeout=MODEL_PROBE_WAIT)
    entries, current = agent._model_entries(session_id)

    if not arg:
        warn = _format_probe_warnings(agent)
        if not entries:
            msg = "当前没有可用的模型列表。"
            if warn:
                msg += f"\n\n⚠ 模型目录探测失败: {warn}"
            await agent._notify(session_id, msg)
        else:
            msg = format_model_list(entries, current)
            if warn:
                msg += f"\n\n⚠ 模型目录探测失败: {warn}"
            await agent._notify(session_id, msg)
        return True
    target, candidates = agent._resolve_model_target(session_id, arg, entries)
    if target is None and not candidates and is_token:
        # 模型目录还没探测完（后台任务）时，也允许按后端名直接切过去，用该后端默认模型
        exact = next((b for b in agent._backends if b.lower() == arg.strip().lower()), None)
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
            await agent._notify(session_id, "当前没有可用的模型列表。")
        elif arg.isdigit():
            await agent._notify(session_id, f"序号超出范围（可选 1..{len(entries)}）。发送 /acpw:model 查看列表。")
        else:
            await agent._notify(session_id, f"未找到匹配的模型或后端: `{arg}`\n\n发送 `/acpw:model` 查看可用列表。")
        return True

    if target is None:
        header = f"匹配到多个模型（{arg}），请用序号或完整名称指定:"
        await agent._notify(session_id, format_model_list(candidates, current, header=header))
        return True

    if not target.raw_model and target.backend == agent._name:
        await agent._notify(session_id, f"当前已经是后端 {agent._name}，无需切换。")
        return True
    if target.full_value == current:
        await agent._notify(session_id, f"当前已经是 {target.full_value}，无需切换。")
        return True

    switched_backend = target.backend != agent._name
    display = target.label if not target.raw_model else target.full_value
    try:
        resp = await agent.set_config_option(agent._model_id(agent._name), session_id, target.full_value)
    except Exception as exc:
        await agent._notify(session_id, f"切换到 {display} 失败: {exc}")
        return True

    if agent._client is not None:
        with contextlib.suppress(Exception):
            await agent._client.session_update(session_id, ConfigOptionUpdate(config_options=resp.config_options))
    extra = "（已切换后端并交接上下文）" if switched_backend else ""
    await agent._notify(session_id, f"已切换到 {display}{extra}")
    return True


async def handle_mode_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))
    sess = agent._get_session(session_id)
    try:
        await agent._ensure_session(session_id)
    except Exception as exc:
        if arg and not is_token:
            return False
        await agent._notify(session_id, f"无法获取模式列表：{exc}")
        return True

    entries, current = mode_entries(agent, sess)
    if not arg:
        if not entries:
            await agent._notify(session_id, "当前没有可用的会话模式。")
        else:
            await agent._notify(session_id, format_mode_list(sess, entries, current))
        return True

    target, candidates = resolve_mode_target(arg, entries)
    if target is None and not candidates:
        if not is_token:
            return False
        if arg.isdigit():
            await agent._notify(session_id, f"序号超出范围（可选 1..{len(entries)}）。发送 /acpw:mode 查看列表。")
        else:
            await agent._notify(session_id, f"未找到匹配的模式: `{arg}`\n\n发送 `/acpw:mode` 查看可用列表。")
        return True

    if target is None:
        header = f"匹配到多个模式（{arg}），请用序号或完整 ID 指定:"
        await agent._notify(session_id, format_mode_list(sess, candidates, current, header=header))
        return True

    label = f"{target.mode_id} ({target.name})" if target.name.lower() != target.mode_id.lower() else target.mode_id
    if target.mode_id == current:
        await agent._notify(session_id, f"当前已经是 {label}，无需切换。")
        return True

    try:
        mode_opt = _mode_config_option(sess)
        if sess.native_modes is None and mode_opt is not None:
            resp = await agent.set_config_option(mode_opt.id, session_id, target.mode_id)
            if agent._client is not None:
                with contextlib.suppress(Exception):
                    await agent._client.session_update(
                        session_id, ConfigOptionUpdate(config_options=resp.config_options)
                    )
        else:
            await agent.set_session_mode(session_id, target.mode_id)
    except Exception as exc:
        await agent._notify(session_id, f"切换模式为 {label} 失败: {exc}")
        return True

    extra = "（ACPW 代理自动放通）" if sess.yolo and not _has_native_yolo_session(sess) else ""
    await agent._notify(session_id, f"已切换模式为 {label}{extra}")
    return True


async def handle_rename_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    if not arg:
        current = agent._store.get_title(agent._db_vsid(session_id))
        head = f"当前标题: {current}" if current else "当前会话尚未设置标题。"
        await agent._notify(session_id, f"{head}\n\n用法: `/acpw:rename <新标题>`")
        return True
    try:
        resp = await agent.set_session_title(session_id, arg)
    except Exception as exc:
        await agent._notify(session_id, f"重命名失败: {exc}")
        return True
    if agent._client is not None and resp.title is not None:
        with contextlib.suppress(Exception):
            await agent._client.session_update(session_id, SessionInfoUpdate(title=resp.title))
    await agent._notify(session_id, f"已将会话重命名为: {resp.title}")
    return True


async def handle_status_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    if arg and not _CMD_ARG_TOKEN_RE.match(arg):
        return False
    sess = agent._get_session(session_id)
    ensure_err: str | None = None
    try:
        await agent._ensure_session(session_id)
    except Exception as exc:
        ensure_err = str(exc)

    canonical = sess.canonical_vsid
    title = agent._store.get_title(canonical)
    session_line = f"`{canonical}` ({title})" if title else f"`{canonical}`"
    endpoints = agent._store.session_endpoints(canonical)
    if len(endpoints) > 1:
        linked = ", ".join(f"`{ep.vsid}`" for ep in endpoints)
        session_line += f" — 当前 ID `{session_id}`，共 {len(endpoints)} 个绑定: {linked}"

    backend_alive = agent._backend is not None and agent._backend.alive
    if ensure_err:
        bstate = f"异常 ({ensure_err})"
    elif backend_alive and sess.bsid is not None and not sess.needs_rebuild:
        bstate = "运行中"
    elif sess.needs_rebuild:
        bstate = "待重建"
    else:
        bstate = "未连接"

    agg = agent._aggregate(session_id)
    if agg is not None and agg.current_value:
        model_text = agg.current_value
    else:
        raw_choice = agent._store.last_model(canonical, agent._name)
        model_text = join_model(agent._name, raw_choice) if raw_choice else "未知"

    entries, current_mode = mode_entries(agent, sess)
    mode_match = next((e for e in entries if e.mode_id == current_mode), None)
    if mode_match is not None and mode_match.name.lower() != mode_match.mode_id.lower():
        mode_text = f"`{mode_match.mode_id}` ({mode_match.name})"
    else:
        mode_text = f"`{current_mode or 'default'}`"
    if sess.yolo and not _has_native_yolo_session(sess):
        mode_text += " [ACPW 代理放通]"

    turns = max(sess.turn, agent._store.last_turn(canonical))
    compacted = agent._store.latest_completed(canonical) is not None
    turns_text = f"{turns}（含历史压缩摘要）" if compacted else str(turns)

    lines = [
        f"- **会话**: {session_line}",
        f"- **后端**: `{agent._name}`（{bstate}）",
        f"- **模型**: `{model_text}`",
        f"- **模式**: {mode_text}",
        f"- **轮次**: {turns_text}",
        f"- **目录**: `{sess.cwd}`",
    ]
    warn = _format_probe_warnings(agent)
    if warn:
        lines.append(f"- **探测告警**: {warn}")
    await agent._notify(session_id, "\n".join(lines))
    return True


async def handle_usage_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    if arg and not _CMD_ARG_TOKEN_RE.match(arg):
        return False
    sess = agent._get_session(session_id)
    lines = _format_session_usage(sess)

    targets: list[Backend] = []
    if not arg:
        current = agent._backends.get(agent._name)
        if current is not None and current.usage_cmd:
            targets = [current]
        else:
            lines.append(
                f"- **后端配额（`{agent._name}`）**: 未配置用量查询命令（可在终端运行 `acpw backend add` 配置）"
            )
            others = [b.name for b in agent._backends.values() if b.usage_cmd]
            if others:
                other_tags = "、".join(f"`{n}`" for n in others)
                lines.append(
                    f"- **已配置用量查询的后端**: {other_tags}"
                    f"（可发送 `/acpw:usage {others[0]}` 或 `/acpw:usage all`）"
                )
    elif arg.lower() == "all":
        targets = [b for b in agent._backends.values() if b.usage_cmd]
        if not targets:
            lines.append("- **后端配额**: 尚无后端配置用量查询命令（可在终端运行 `acpw backend add` 配置）")
    else:
        matched: Backend | None = agent._backends.get(arg)
        if matched is None:
            ql = arg.lower()
            ci = [b for b in agent._backends.values() if b.name.lower() == ql]
            matched = ci[0] if len(ci) == 1 else None
        if matched is None:
            avail = "、".join(f"`{n}`" for n in agent._backends)
            await agent._notify(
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

    await agent._notify(session_id, "\n".join(lines))
    return True


async def handle_export_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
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
                await agent._notify(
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

    sess = agent._get_session(session_id)
    canonical = sess.canonical_vsid
    exported = agent._store.export_session(canonical, user_only=user_only)
    if exported is None or not exported.messages:
        await agent._notify(session_id, "当前会话暂无可导出的历史消息。")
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
        await agent._notify(session_id, f"导出失败: {exc}")
        return True

    mode_label = "仅用户原话" if user_only else "完整对话"
    fmt_label = "JSON" if as_json else "Markdown"
    size_kb = len(content.encode("utf-8")) / 1024
    await agent._notify(
        session_id,
        "\n".join(
            [
                f"已导出当前会话 `{canonical}`（{mode_label} · {fmt_label} · {len(exported.messages)} 条）",
                f"- **文件**: `{target}`（{size_kb:.1f} KB）",
            ]
        ),
    )
    return True


async def handle_reload_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    stripped = arg.strip()
    if stripped:
        if not _CMD_ARG_TOKEN_RE.match(stripped):
            return False
        await agent._notify(
            session_id,
            "用法: `/acpw:reload`（无需参数，原地重启当前后端并重建会话）",
        )
        return True

    if any(s.busy for s in agent._sessions.values()):
        await agent._notify(session_id, "当前有会话正在执行中，暂不重启后端进程。")
        return True

    prev_backends = dict(agent._backends)
    prev_cmd = agent._cmd
    new_backends: dict[str, Backend] | None = None
    cfg_notes: list[str] = []
    if agent._config_loader is not None:
        try:
            loaded = agent._config_loader()
        except Exception as exc:
            await agent._notify(session_id, f"重读配置失败，已保持当前后端运行：{exc}")
            return True
        if not loaded:
            await agent._notify(session_id, "配置中没有任何后端，已保持当前后端运行。")
            return True
        candidate = {b.name: b for b in loaded}
        if agent._name not in candidate:
            await agent._notify(
                session_id,
                f"当前后端 `{agent._name}` 已从配置中移除，未执行重启；请用 `/acpw:model` 切换或重开会话。",
            )
            return True
        added = sorted(set(candidate) - set(prev_backends))
        removed = sorted(set(prev_backends) - set(candidate))
        updated = sorted(
            n for n in (set(candidate) & set(prev_backends)) if candidate[n] != prev_backends[n]
        )
        if added:
            cfg_notes.append(f"新增 {', '.join(added)}")
        if removed:
            cfg_notes.append(f"移除 {', '.join(removed)}")
        if updated:
            cfg_notes.append(f"更新 {', '.join(updated)}")
        new_backends = candidate

    sess = agent._get_session(session_id)
    sess.busy = True
    t0 = time.monotonic()
    try:
        if new_backends is not None:
            agent._backends = new_backends
            agent._cmd = agent._backends[agent._name].cmd
            for name in list(agent._probe_failed):
                if name not in agent._backends:
                    agent._probe_failed.pop(name, None)
                    agent._probe_errors.pop(name, None)
            for name in list(agent._probe_errors):
                if name not in agent._backends:
                    agent._probe_errors.pop(name, None)
            for name in list(agent._probe_pending):
                if name not in agent._backends:
                    agent._probe_pending.pop(name, None)
        spawned = False
        try:
            async with agent._backend_lock:
                await agent._spawn_backend_locked()
                spawned = True
            await agent._ensure_session(session_id)
        except RequestError as exc:
            if new_backends is not None:
                agent._backends = prev_backends
                agent._cmd = prev_cmd
                if spawned:
                    async with agent._backend_lock:
                        await agent._stop_backend_locked()
            await agent._notify(session_id, f"重载后端 `{agent._name}` 失败：{exc}")
            return True
        except Exception as exc:
            if new_backends is not None:
                agent._backends = prev_backends
                agent._cmd = prev_cmd
                if spawned:
                    async with agent._backend_lock:
                        await agent._stop_backend_locked()
            await agent._notify(session_id, f"重载后端 `{agent._name}` 失败：{exc}")
            return True
    finally:
        sess.busy = False

    sess.last_usage = None
    sess.last_prompt_usage = None
    elapsed = time.monotonic() - t0
    if agent._client is not None and not agent._closed:
        with contextlib.suppress(Exception):
            await agent._client.session_update(
                session_id,
                ConfigOptionUpdate(config_options=agent._synth_options(session_id, sess.native_config_options)),
            )

    agent._probe_failed.clear()
    agent._probe_errors.clear()
    others = {n: b for n, b in agent._backends.items() if n != agent._name}
    if others:
        agent._schedule_stale_probe(others, sess.cwd)

    backend = agent._backend
    init_resp = getattr(backend, "init_response", None) if backend is not None else None
    agent_info = getattr(init_resp, "agent_info", None)
    version = getattr(agent_info, "version", None) if agent_info is not None else None
    ver_str = f" `{version}`" if version else ""
    active_model = model_option(sess.native_config_options)
    current_raw = (
        active_model.current_value
        if active_model is not None and active_model.current_value
        else agent._store.model_choice(sess.canonical_vsid, agent._name)
    )
    model_display = f"{agent._name}/{current_raw}" if current_raw else agent._name
    lines = [f"已重载后端 `{agent._name}`{ver_str}（耗时 `{elapsed:.1f}s`）"]
    lines.append(f"- 当前模型：`{model_display}`")
    lines.append(f"- 当前模式：`{agent._synth_modes(sess).current_mode_id}`")
    if cfg_notes:
        lines.append(f"- 配置变更：{'；'.join(cfg_notes)}")
    if sess.pending_handoff and agent._store.last_turn(sess.canonical_vsid) > 0:
        lines.append("- 上下文将在下次发消息时自动交接（本次未消耗 Token）。")
    else:
        lines.append("- 已重新加载后端进程、本地 MCP / Skill、模型目录与系统指令（本次未消耗 Token）。")
    if others:
        lines.append("- 其余后端模型目录正在后台异步刷新。")
    await agent._notify(session_id, "\n".join(lines))
    return True


async def handle_sync_command(agent: ProxyAgent, session_id: str, arg: str) -> bool:
    is_token = bool(arg) and bool(_CMD_ARG_TOKEN_RE.match(arg))
    sess = agent._get_session(session_id)

    if not arg or arg.lower() == "all":
        show_all = arg.lower() == "all"
        rows = agent._store.list_syncable_sessions(
            exclude_canonical=sess.canonical_vsid,
            cwd=None if show_all else sess.cwd,
            limit=20,
        )
        fell_back = False
        if not show_all and not rows:
            rows = agent._store.list_syncable_sessions(
                exclude_canonical=sess.canonical_vsid,
                cwd=None,
                limit=20,
            )
            fell_back = bool(rows)
        if not rows:
            await agent._notify(session_id, "当前没有可同步的历史会话。")
            return True
        sess.last_sync_list = [r[0] for r in rows]
        if show_all:
            header = "可同步的历史会话（全部目录）："
        elif fell_back:
            header = f"当前目录 `{sess.cwd}` 暂无历史会话，以下为全部目录的最近会话："
        else:
            header = f"可同步的历史会话（当前目录 `{sess.cwd}`）："
        await agent._notify(session_id, format_sync_list(agent, rows, header=header, show_cwd=show_all or fell_back))
        return True

    target_id: str | None = None
    if arg.isdigit():
        idx = int(arg)
        pool = sess.last_sync_list
        if not pool:
            rows = agent._store.list_syncable_sessions(
                exclude_canonical=sess.canonical_vsid, cwd=sess.cwd, limit=20
            ) or agent._store.list_syncable_sessions(exclude_canonical=sess.canonical_vsid, cwd=None, limit=20)
            pool = [r[0] for r in rows]
            sess.last_sync_list = pool
        if 1 <= idx <= len(pool):
            target_id = pool[idx - 1]
        else:
            if not pool:
                await agent._notify(session_id, "当前没有可同步的历史会话。")
            else:
                await agent._notify(
                    session_id, f"序号超出范围（可选 1..{len(pool)}）。发送 `/acpw:sync` 查看列表。"
                )
            return True
    else:
        exact = agent._store.find_vsid_ci(arg)
        if exact is not None:
            target_id = exact
        else:
            ql = arg.lower()
            all_rows = agent._store.list_syncable_sessions(
                exclude_canonical=sess.canonical_vsid, cwd=None, limit=50
            )
            matched = [
                r
                for r in all_rows
                if ql in r[0].lower()
                or ql in (r[2] or "").lower()
                or ql in (agent._store.first_user_text(r[0]) or "").lower()
            ]
            if len(matched) == 1:
                target_id = matched[0][0]
            elif len(matched) > 1:
                sess.last_sync_list = [r[0] for r in matched]
                await agent._notify(
                    session_id,
                    format_sync_list(
                        agent, matched, header=f"匹配到多个会话（{arg}），请用 ID 或序号指定：", show_cwd=True
                    ),
                )
                return True
            else:
                if not is_token:
                    return False
                await agent._notify(
                    session_id, f"未找到匹配的会话: `{arg}`\n\n发送 `/acpw:sync` 查看可同步会话列表。"
                )
                return True

    assert target_id is not None
    try:
        canonical = agent._store.bind_alias(
            session_id,
            target_id,
            client_name=agent._client_name,
            backend=agent._name,
            pid=os.getpid(),
        )
    except ValueError as exc:
        await agent._notify(session_id, str(exc))
        return True

    sess.canonical_vsid = canonical
    sess.turn = agent._store.last_turn(canonical)
    sess.assistant_buf.clear()
    sess.pending_break = False
    sess.yolo = False
    await agent._reset_remote_session(sess, delete_remote=False)
    agent._store.clear_backend_session(canonical, agent._name)
    sess.needs_rebuild = True

    prev_backend = agent._name
    switch_err: str | None = None
    try:
        await agent._align_backend_for_restore(session_id, force=True)
        await agent._ensure_session(session_id)
        agent._touch(session_id)
        await agent._probe_missing(sess.cwd)
    except Exception as exc:
        switch_err = str(exc)
        agent._touch(session_id)

    title = agent._store.get_title(canonical)
    if agent._client is not None:
        with contextlib.suppress(Exception):
            await agent._client.session_update(
                session_id,
                ConfigOptionUpdate(config_options=agent._synth_options(session_id, sess.native_config_options)),
            )
        await agent._notify_mode(session_id, agent._synth_modes(sess).current_mode_id)
        if title is not None:
            with contextlib.suppress(Exception):
                await agent._client.session_update(session_id, SessionInfoUpdate(title=title))
        if agent._name != prev_backend or (sess.bsid is not None and sess.bsid in agent._pending_commands):
            pending = agent._pending_commands.pop(sess.bsid, None) if sess.bsid is not None else None
            await agent._push_commands(sess, pending)

    agg = agent._aggregate(session_id)
    raw_choice = agent._store.last_model(canonical, agent._name)
    model_text = (
        agg.current_value
        if agg is not None and agg.current_value
        else (join_model(agent._name, raw_choice) if raw_choice else agent._name)
    )
    turns = agent._store.last_turn(canonical)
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

    recent = agent._store.recent_messages(canonical, limit=5)
    if recent:
        lines.append(f"\n### 最近 {len(recent)} 条消息\n")
        for idx, (role, text) in enumerate(recent, start=1):
            who = "用户" if role == "user" else "助手"
            snippet = _preview_text(text, 240)
            lines.append(f"- `{idx}` **{who}**: {snippet}")
    else:
        lines.append("\n（该会话暂无历史消息）")

    await agent._notify(session_id, "\n".join(lines))
    return True


async def prepare_retry(
    agent: ProxyAgent, session_id: str, arg: str
) -> list[Any] | Literal["handled", "passthrough"]:
    if arg and not _CMD_ARG_TOKEN_RE.match(arg):
        return "passthrough"
    if arg:
        await agent._notify(session_id, "用法: `/acpw:retry`（无需参数，回退上一轮并重发最后一条用户消息）")
        return "handled"
    sess = agent._get_session(session_id)
    canonical = sess.canonical_vsid
    try:
        rolled = agent._store.rollback_last_user_turn(canonical)
    except ValueError as exc:
        await agent._notify(session_id, str(exc))
        return "handled"
    if rolled is None:
        await agent._notify(session_id, "当前会话还没有可重试的用户消息。")
        return "handled"
    retry_text, _rolled_turn = rolled
    sess.turn = agent._store.last_turn(canonical)
    sess.assistant_buf.clear()
    sess.pending_break = False
    await agent._reset_remote_session(sess, delete_remote=False)
    agent._store.clear_backend_session(canonical, agent._name)
    sess.needs_rebuild = True
    preview = " ".join(retry_text.split())
    if len(preview) > 60:
        preview = preview[:59] + "…"
    await agent._notify(session_id, f"正在重试上一轮：`{preview}`\n\n")
    return [TextContentBlock(text=retry_text)]
