from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import unicodedata
from dataclasses import dataclass

from acpw.config import Backend, build_backend_env

DEFAULT_USAGE_TIMEOUT = 20.0
_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


@dataclass(frozen=True)
class UsageResult:
    backend: str
    cmd: str
    ok: bool
    output: str
    error: str | None = None
    returncode: int | None = None


def usage_timeout() -> float:
    raw = os.environ.get("ACPW_USAGE_TIMEOUT")
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_USAGE_TIMEOUT


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return width


def _align_tsv_block(lines: list[str]) -> list[str]:
    rows = [[cell.strip() for cell in line.split("\t")] for line in lines]
    max_cols = max(len(r) for r in rows)
    widths = [0] * max_cols
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _display_width(cell))
    formatted: list[str] = []
    for row in rows:
        parts: list[str] = []
        for i, cell in enumerate(row):
            if i == len(row) - 1:
                parts.append(cell)
            else:
                pad = max(0, widths[i] - _display_width(cell))
                parts.append(cell + (" " * pad))
        formatted.append("  ".join(parts).rstrip())
    return formatted


def clean_usage_output(raw: str) -> str:
    """清理 ANSI 转义码、回车进度动画，并对制表符分列输出做可见宽度对齐。"""
    text = _ANSI_RE.sub("", raw).replace("\r\n", "\n")
    lines = [line.rsplit("\r", 1)[-1].rstrip() for line in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    out: list[str] = []
    tsv_buf: list[str] = []

    def _flush_tsv() -> None:
        if not tsv_buf:
            return
        if len(tsv_buf) >= 2:
            out.extend(_align_tsv_block(tsv_buf))
        else:
            out.append("  ".join(cell.strip() for cell in tsv_buf[0].split("\t")).rstrip())
        tsv_buf.clear()

    for line in lines:
        if "\t" in line:
            tsv_buf.append(line)
        else:
            _flush_tsv()
            out.append(line)
    _flush_tsv()
    return "\n".join(out)


async def run_usage_command(
    backend: Backend,
    *,
    cwd: str | None = None,
    timeout: float | None = None,
) -> UsageResult:
    """通过 sh -c 并继承后端自身的 proxy 与 env 执行其配置的用量查询命令。"""
    cmd = (backend.usage_cmd or "").strip()
    if not cmd:
        return UsageResult(
            backend=backend.name,
            cmd="",
            ok=False,
            output="",
            error="no usage command configured",
        )

    eff_timeout = usage_timeout() if timeout is None else timeout
    env = build_backend_env(backend)
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=os.name == "posix",
        )
    except OSError as exc:
        return UsageResult(
            backend=backend.name,
            cmd=cmd,
            ok=False,
            output="",
            error=str(exc),
        )

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=eff_timeout)
    except TimeoutError:
        if os.name == "posix" and proc.pid:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.communicate()
        return UsageResult(
            backend=backend.name,
            cmd=cmd,
            ok=False,
            output="",
            error=f"timeout after {eff_timeout:.0f}s",
        )

    stdout = clean_usage_output(stdout_b.decode("utf-8", errors="replace"))
    stderr = clean_usage_output(stderr_b.decode("utf-8", errors="replace"))
    if proc.returncode == 0:
        return UsageResult(
            backend=backend.name,
            cmd=cmd,
            ok=True,
            output=stdout or stderr,
            returncode=0,
        )
    err = stderr or stdout or f"exit code {proc.returncode}"
    return UsageResult(
        backend=backend.name,
        cmd=cmd,
        ok=False,
        output=stdout,
        error=err,
        returncode=proc.returncode,
    )
