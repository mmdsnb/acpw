from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from acpw.store import ExportSession, Store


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
    sessions: Sequence[ExportSession], *, user_only: bool = False, assistant_chars: int | None = None
) -> str:
    """将一条或多条会话渲染为紧凑的 Markdown 文本。"""
    if not sessions:
        return ""

    multi = len(sessions) > 1
    total_msgs = sum(len(s.messages) for s in sessions)
    lines: list[str] = []

    if multi:
        cwds = sorted({s.cwd for s in sessions})
        heading = f"ACPW Export ({cwds[0]})" if len(cwds) == 1 else "ACPW Export"
        lines.append(f"# {heading}")
        lines.append("")
        lines.append(f"- sessions: {len(sessions)}")
        lines.append(f"- {'prompts' if user_only else 'messages'}: {total_msgs}")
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

    index = 0
    for s in sessions:
        if multi:
            lines.append("")
            sub = f"{s.vsid} — {s.title}" if s.title else s.vsid
            meta = f" · `{s.backend}`" if s.backend else ""
            lines.append(f"## {sub}{meta}")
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


def render_json(sessions: Sequence[ExportSession], *, assistant_chars: int | None = None) -> str:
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
    return json.dumps({"sessions": payload_sessions}, ensure_ascii=False, indent=2) + "\n"


def format_export(
    sessions: Sequence[ExportSession],
    *,
    user_only: bool = False,
    as_json: bool = False,
    assistant_chars: int | None = None,
) -> str:
    if as_json:
        return render_json(sessions, assistant_chars=assistant_chars)
    return render_markdown(sessions, user_only=user_only, assistant_chars=assistant_chars)
