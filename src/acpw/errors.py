from __future__ import annotations


class BackendGone(RuntimeError):
    """后端进程在 turn 中途退出。"""
