from __future__ import annotations

import os
import sys
from pathlib import Path

from acpw.store import SessionEndpoint


def _use_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE"):
        return True
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _ansi(text: str, code: str, color: bool) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if color else text


def _pad(colored: str, plain_len: int, width: int) -> str:
    return colored + (" " * max(0, width - plain_len))


def _preview(text: str, limit: int = 48) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _shorten_home(path: Path) -> str:
    try:
        home = Path.home()
    except RuntimeError:
        return str(path)
    try:
        rel = path.relative_to(home)
        return f"~/{rel}" if str(rel) != "." else "~"
    except ValueError:
        return str(path)


def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    kb = n / 1024
    if kb < 1024:
        return f"{kb:.0f} KB" if kb >= 100 else f"{kb:.1f} KB"
    mb = kb / 1024
    if mb < 1024:
        return f"{mb:.0f} MB" if mb >= 100 else f"{mb:.1f} MB"
    return f"{mb / 1024:.2f} GB"


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h{m:02d}m" if m else f"{h}h"
    d, h = divmod(h, 24)
    return f"{d}d{h}h" if h else f"{d}d"


def _bar(value: float, maximum: float, width: int = 12, *, code: str = "36", color: bool = False) -> tuple[str, int]:
    if value > 0 and maximum > 0:
        filled = max(1, min(width, round(value / maximum * width)))
    else:
        filled = 0
    full = "█" * filled
    empty = "░" * (width - filled)
    colored = (_ansi(full, code, color) if full else "") + (_ansi(empty, "2", color) if empty else "")
    return colored, width


def _rss_bar_color(rss_bytes: int, *, is_root: bool) -> str:
    if is_root:
        return "36"
    mb = rss_bytes / (1024 * 1024)
    if mb >= 600:
        return "31"
    if mb >= 300:
        return "33"
    return "32"


def _format_session_ids_cell(
    canonical: str, endpoints: list[SessionEndpoint], *, color: bool, max_shown: int = 3
) -> tuple[str, int]:
    """格式化 status 列表中的 session 列：最后活跃 ID 放首位并以特别颜色高亮。"""
    ids = [ep.vsid for ep in endpoints] if endpoints else [canonical]
    if len(ids) == 1:
        only = ids[0]
        return only, len(only)
    shown = ids[:max_shown]
    extra = len(ids) - len(shown)
    head = shown[0]
    tail_parts = shown[1:]
    if extra > 0:
        tail_parts.append(f"+{extra}")
    tail = ", " + ", ".join(tail_parts)
    plain_len = len(head) + len(tail)
    colored = _ansi(head, "1;36", color) + _ansi(tail, "2", color)
    return colored, plain_len


def _format_state_cell(is_alive: bool, is_empty: bool, *, color: bool) -> tuple[str, int]:
    """格式化 sessions 列表中的 state 列：空会话追加 [empty] 标识。"""
    base = "alive" if is_alive else "exited"
    plain = f"{base}[empty]" if is_empty else base
    colored = _ansi(base, "32" if is_alive else "2", color)
    if is_empty:
        colored += _ansi("[empty]", "33", color)
    return colored, len(plain)
