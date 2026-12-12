from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from acpw.store import ExportSession, Store


@dataclass(frozen=True)
class ExportMeta:
    """导出区间与生成信息，保证 `--json` 输出可被脚本稳定消费。"""

    since: float | None = None
    until: float | None = None
    timezone: str = "local"
    label: str | None = None
    generated_at: float = 0.0
    schema_version: int = 1


def local_timezone_label() -> str:
    """返回可读的本地时区：优先 TZ，其次 /etc/timezone、/etc/localtime 链接。"""
    tz = (os.environ.get("TZ") or "").strip()
    if tz:
        return tz
    try:
        name = Path("/etc/timezone").read_text(encoding="utf-8").strip()
        if name:
            return name
    except OSError:
        pass
    try:
        target = os.readlink("/etc/localtime")
        marker = "zoneinfo/"
        if marker in target:
            return target.split(marker, 1)[1]
    except OSError:
        pass
    return time.strftime("%z") or "local"


def format_range_label(since: float | None, until: float | None) -> str:
    """把 [since, until) 渲染成适合人读的日期标签。"""
    if since is None and until is None:
        return "all messages"

    def day(ts: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(ts))

    if since is not None and until is not None:
        end = until - 1 if until > since else until
        return day(since) if day(since) == day(end) else f"{day(since)} ~ {day(end)}"
    if since is not None:
        return f"since {day(since)}"
    assert until is not None
    return f"until {day(until)}"


def _ancestor_pids(start_pid: int | None = None, *, proc_root: Path = Path("/proc"), max_depth: int = 16) -> list[int]:
    """沿父进程链向上收集祖先 PID（Linux 读 /proc/<pid>/stat，非 Linux 至少包含 ppid）。"""
    pids: list[int] = []
    seen: set[int] = set()
    cur = os.getppid() if start_pid is None else start_pid
    for _ in range(max_depth):
        if cur <= 1 or cur in seen:
            break
        seen.add(cur)
        pids.append(cur)
        stat_file = proc_root / str(cur) / "stat"
        if not stat_file.is_file():
            break
        try:
            raw = stat_file.read_text(errors="replace")
            _, sep, rest = raw.rpartition(")")
            if not sep:
                break
            fields = rest.split()
            if len(fields) < 2:
                break
            cur = int(fields[1])
        except (OSError, ValueError):
            break
    return pids


def detect_current_session(
    store: Store,
    *,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
    proc_root: Path = Path("/proc"),
    start_ppid: int | None = None,
) -> str | None:
    """识别当前正在运行的 ACPW 会话：先查 ACPW_PID 环境变量，再沿父进程链兜底回溯。"""
    source = os.environ if env is None else env
    raw_pid = (source.get("ACPW_PID") or "").strip()
    if raw_pid.isdigit():
        found = store.find_session_by_pids([int(raw_pid)], cwd=cwd)
        if found is not None:
            return found

    ancestors = _ancestor_pids(start_ppid, proc_root=proc_root)
    if ancestors:
        return store.find_session_by_pids(ancestors, cwd=cwd)
    return None


def _fmt_time(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _truncate_assistant(text: str, limit: int | None) -> tuple[str, bool]:
    """按字符数轻量截断 assistant 回复，保留总字符数提示。"""
    if limit is None or len(text) <= limit:
        return text, False
    head = text[:limit].rstrip()
    note = f"… [truncated, {len(text)} chars total]"
    return (f"{head}{note}" if head else note), True


def render_markdown(
    sessions: Sequence[ExportSession],
    *,
    user_only: bool = False,
    assistant_chars: int | None = None,
    meta: ExportMeta | None = None,
) -> str:
    """将一条或多条会话渲染为紧凑的 Markdown 文本。"""
    if not sessions:
        return ""

    multi = len(sessions) > 1
    total_msgs = sum(len(s.messages) for s in sessions)
    range_label = meta.label if meta is not None and meta.label else None
    lines: list[str] = []

    if multi:
        cwds = sorted({s.cwd for s in sessions})
        heading = f"ACPW Export ({cwds[0]})" if len(cwds) == 1 else "ACPW Export"
        lines.append(f"# {heading}")
        lines.append("")
        lines.append(f"- sessions: {len(sessions)}")
        lines.append(f"- {'prompts' if user_only else 'messages'}: {total_msgs}")
        if range_label:
            lines.append(f"- range: `{range_label}`")
    else:
        s = sessions[0]
        heading = f"{s.vsid} — {s.title}" if s.title else s.vsid
        lines.append(f"# {heading}")
        lines.append("")
        lines.append(f"- session: `{s.vsid}`")
        lines.append(f"- cwd: `{s.cwd}`")
        if s.backend:
            lines.append(f"- backend: `{s.backend}`")
        lines.append(f"- {'prompts' if user_only else 'messages'}: {len(s.messages)}")
        if range_label:
            lines.append(f"- range: `{range_label}`")

    index = 0
    for s in sessions:
        if multi:
            lines.append("")
            sub = f"{s.vsid} — {s.title}" if s.title else s.vsid
            backend_note = f" · `{s.backend}`" if s.backend else ""
            lines.append(f"## {sub}{backend_note}")
        if not s.messages:
            lines.append("")
            lines.append("(无消息)")
            continue
        if user_only:
            lines.append("")
            for msg in s.messages:
                index += 1
                text = msg.text.strip()
                stamp = _fmt_time(msg.ts)
                tag = f" [{msg.stop_reason}]" if msg.stop_reason and msg.stop_reason != "end_turn" else ""
                if "\n" in text:
                    lines.append(f"#{index} [{stamp}]{tag}")
                    lines.append(text)
                else:
                    lines.append(f"#{index} [{stamp}]{tag} {text}")
        else:
            turns_with_assistant = {m.turn for m in s.messages if m.role == "assistant"}
            for msg in s.messages:
                index += 1
                role_label = "User" if msg.role == "user" else "Assistant"
                show_reason = bool(msg.stop_reason and msg.stop_reason != "end_turn") and (
                    msg.role == "assistant" or msg.turn not in turns_with_assistant
                )
                tag = f" [{msg.stop_reason}]" if show_reason else ""
                body = msg.text.strip()
                if msg.role == "assistant":
                    body, _ = _truncate_assistant(body, assistant_chars)
                lines.append("")
                lines.append(f"### #{msg.turn} {role_label} · {_fmt_time(msg.ts)}{tag}")
                lines.append("")
                lines.append(body)

    return "\n".join(lines).rstrip() + "\n"


def render_json(
    sessions: Sequence[ExportSession], *, assistant_chars: int | None = None, meta: ExportMeta | None = None
) -> str:
    """将会话历史渲染为结构化 JSON（保留精确时间戳与 turn stop_reason）。"""
    index = 0
    payload_sessions: list[dict[str, object]] = []
    for s in sessions:
        msgs: list[dict[str, object]] = []
        for m in s.messages:
            index += 1
            text = m.text
            truncated = False
            if m.role == "assistant":
                text, truncated = _truncate_assistant(text, assistant_chars)
            item: dict[str, object] = {
                "n": index,
                "turn": m.turn,
                "role": m.role,
                "ts": m.ts,
                "time": _fmt_time(m.ts),
                "stop_reason": m.stop_reason,
                "text": text,
            }
            if truncated:
                item["truncated"] = True
                item["total_chars"] = len(m.text)
            msgs.append(item)
        payload_sessions.append(
            {
                "vsid": s.vsid,
                "title": s.title,
                "cwd": s.cwd,
                "backend": s.backend,
                "created_at": s.created_at,
                "updated_at": s.updated_at,
                "messages": msgs,
            }
        )
    effective = meta if meta is not None else ExportMeta(generated_at=time.time(), label=format_range_label(None, None))
    payload = {
        "schema_version": effective.schema_version,
        "generated_at": effective.generated_at,
        "range": {
            "since": effective.since,
            "until": effective.until,
            "timezone": effective.timezone,
            "label": effective.label,
        },
        "sessions": payload_sessions,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def format_export(
    sessions: Sequence[ExportSession],
    *,
    user_only: bool = False,
    as_json: bool = False,
    assistant_chars: int | None = None,
    meta: ExportMeta | None = None,
) -> str:
    if as_json:
        return render_json(sessions, assistant_chars=assistant_chars, meta=meta)
    return render_markdown(sessions, user_only=user_only, assistant_chars=assistant_chars, meta=meta)
