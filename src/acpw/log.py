from __future__ import annotations

import sys


def log(msg: str) -> None:
    """日志一律走 stderr：stdout 是 ACP 协议通道。"""
    sys.stderr.write(f"[acpw] {msg}\n")
    sys.stderr.flush()
