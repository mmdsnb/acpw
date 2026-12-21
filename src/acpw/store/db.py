from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 模型使用频次指数衰减半衰期（14 天）：兼顾长期常用与近期新换主力模型
MODEL_USAGE_HALF_LIFE_SECONDS = 14.0 * 86400.0
# 跨进程后台模型探测租约时长（秒），防止多 tab 同时缓存过期触发惊群探测
PROBE_LEASE_TTL = 30.0


@dataclass(frozen=True)
class SessionEndpoint:
    """规范会话关联的单个客户端会话 ID（本体或别名）及其最近活动状态。"""

    vsid: str
    canonical_vsid: str
    parent_vsid: str | None  # None 表示本体（root），否则表示同步绑定时的目标 ID
    client_name: str
    backend: str
    pid: int
    ts: float
    created_at: float


@dataclass(frozen=True)
class ExportMessage:
    """导出用的单条历史消息。"""

    id: int
    turn: int
    role: str
    text: str
    ts: float
    stop_reason: str | None = None


@dataclass(frozen=True)
class ExportSession:
    """导出用的完整会话记录（不含工具细节）。"""

    vsid: str
    cwd: str
    title: str | None
    backend: str | None
    created_at: float
    updated_at: float
    messages: list[ExportMessage]


def default_home() -> Path:
    base = os.environ.get("ACPW_HOME")
    if base:
        return Path(base)
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "acpw"


class Store:
    """会话事件落库。只存交接所需的文本，不存工具内部细节。"""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(path)
        self._closed = False
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions(
                vsid TEXT PRIMARY KEY,
                cwd TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vsid TEXT NOT NULL,
                turn INTEGER NOT NULL,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS turns(
                vsid TEXT NOT NULL,
                turn INTEGER NOT NULL,
                stop_reason TEXT NOT NULL,
                ts REAL NOT NULL,
                PRIMARY KEY (vsid, turn)
            );
            CREATE TABLE IF NOT EXISTS compactions(
                vsid TEXT NOT NULL,
                cid TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                anchor INTEGER NOT NULL,
                ts REAL NOT NULL,
                PRIMARY KEY (vsid, cid)
            );
            CREATE TABLE IF NOT EXISTS settings(
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS activity(
                vsid TEXT PRIMARY KEY,
                backend TEXT NOT NULL,
                pid INTEGER NOT NULL,
                ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_choices(
                vsid TEXT NOT NULL,
                backend TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (vsid, backend)
            );
            CREATE TABLE IF NOT EXISTS model_usage(
                backend TEXT NOT NULL,
                value TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0.0,
                use_count INTEGER NOT NULL DEFAULT 0,
                last_used_at REAL NOT NULL,
                PRIMARY KEY (backend, value)
            );
            CREATE TABLE IF NOT EXISTS thought_choices(
                vsid TEXT NOT NULL,
                backend TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (vsid, backend)
            );
            CREATE TABLE IF NOT EXISTS backend_sessions(
                vsid TEXT NOT NULL,
                backend TEXT NOT NULL,
                bsid TEXT NOT NULL,
                turn INTEGER NOT NULL,
                mcp_names TEXT NOT NULL DEFAULT '[]',
                ts REAL NOT NULL,
                PRIMARY KEY (vsid, backend)
            );
            CREATE TABLE IF NOT EXISTS session_aliases(
                alias_vsid TEXT PRIMARY KEY,
                canonical_vsid TEXT NOT NULL,
                parent_vsid TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS endpoint_activity(
                client_vsid TEXT PRIMARY KEY,
                canonical_vsid TEXT NOT NULL,
                client_name TEXT NOT NULL DEFAULT '',
                backend TEXT NOT NULL,
                pid INTEGER NOT NULL,
                ts REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_vsid_id ON messages(vsid, id);
            CREATE INDEX IF NOT EXISTS idx_messages_vsid_turn ON messages(vsid, turn);
            CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(ts);
            """
        )
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(sessions)")}
        if "title" not in cols:
            self._db.execute("ALTER TABLE sessions ADD COLUMN title TEXT")
        if "mode" not in cols:
            self._db.execute("ALTER TABLE sessions ADD COLUMN mode TEXT")
        self._backfill_model_usage()
        self._db.commit()

    def _backfill_model_usage(self) -> None:
        """首次升级到带 model_usage 的库时，从历史 model_choices 一次性回填初始频次。"""
        done = self._db.execute("SELECT 1 FROM settings WHERE k = 'model_usage_backfilled'").fetchone()
        if done is not None:
            return
        existing = self._db.execute("SELECT 1 FROM model_usage LIMIT 1").fetchone()
        if existing is None:
            now = time.time()
            rows = self._db.execute(
                """
                SELECT mc.backend,
                       mc.value,
                       COUNT(*) AS cnt,
                       MAX(COALESCE(a.ts, s.created_at, ?)) AS last_ts
                FROM model_choices mc
                LEFT JOIN sessions s ON s.vsid = mc.vsid
                LEFT JOIN activity a ON a.vsid = mc.vsid
                GROUP BY mc.backend, mc.value
                """,
                (now,),
            ).fetchall()
            if rows:
                self._db.executemany(
                    "INSERT OR IGNORE INTO model_usage(backend, value, score, use_count, last_used_at)"
                    " VALUES(?,?,?,?,?)",
                    [
                        (str(backend), str(value), float(cnt), int(cnt), float(last_ts))
                        for backend, value, cnt, last_ts in rows
                        if backend and value
                    ],
                )
        self._db.execute("INSERT OR REPLACE INTO settings(k, v) VALUES('model_usage_backfilled', '1')")

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def resolve_vsid(self, vsid: str) -> str:
        """将客户端会话 ID（可能是别名）解析为 DB 中的规范会话 ID。"""
        cur = vsid
        seen: set[str] = set()
        while cur not in seen:
            seen.add(cur)
            row = self._db.execute("SELECT canonical_vsid FROM session_aliases WHERE alias_vsid = ?", (cur,)).fetchone()
            if row is None:
                return cur
            cur = str(row[0])
        return cur

    def is_alias(self, vsid: str) -> bool:
        row = self._db.execute("SELECT 1 FROM session_aliases WHERE alias_vsid = ?", (vsid,)).fetchone()
        return row is not None

    def session_exists(self, vsid: str) -> bool:
        canonical = self.resolve_vsid(vsid)
        row = self._db.execute("SELECT 1 FROM sessions WHERE vsid = ?", (canonical,)).fetchone()
        return row is not None

    def find_vsid_ci(self, raw: str) -> str | None:
        """不区分大小写查找已存在的规范 ID 或别名 ID，返回原始精确字符串。"""
        row = self._db.execute("SELECT vsid FROM sessions WHERE lower(vsid) = lower(?) LIMIT 1", (raw,)).fetchone()
        if row is not None:
            return str(row[0])
        row = self._db.execute(
            "SELECT alias_vsid FROM session_aliases WHERE lower(alias_vsid) = lower(?) LIMIT 1", (raw,)
        ).fetchone()
        return str(row[0]) if row is not None else None

    def add_session(self, vsid: str, cwd: str) -> None:
        canonical = self.resolve_vsid(vsid)
        self._db.execute(
            "INSERT OR IGNORE INTO sessions(vsid, cwd, created_at) VALUES(?,?,?)", (canonical, cwd, time.time())
        )
        self._db.commit()

    def get_cwd(self, vsid: str) -> str | None:
        canonical = self.resolve_vsid(vsid)
        row = self._db.execute("SELECT cwd FROM sessions WHERE vsid = ?", (canonical,)).fetchone()
        return str(row[0]) if row else None

    def claim_vsid(self, cwd: str) -> str:
        """分配全局唯一的虚拟会话 id（多连接/多进程共用同一 DB 且含别名映射也不冲突）。"""
        row = self._db.execute(
            """
            SELECT MAX(num) FROM (
                SELECT CAST(substr(vsid, 6) AS INTEGER) AS num
                FROM sessions WHERE vsid LIKE 'acpw-%'
                UNION ALL
                SELECT CAST(substr(alias_vsid, 6) AS INTEGER) AS num
                FROM session_aliases WHERE alias_vsid LIKE 'acpw-%'
                UNION ALL
                SELECT CAST(substr(client_vsid, 6) AS INTEGER) AS num
                FROM endpoint_activity WHERE client_vsid LIKE 'acpw-%'
            )
            """
        ).fetchone()
        seq_raw = self.get_setting("last_vsid_seq")
        seq = int(seq_raw) if seq_raw and seq_raw.isdigit() else 0
        n = max(int(row[0] or 0), seq) + 1
        while True:
            vsid = f"acpw-{n}"
            if self.is_alias(vsid):
                n += 1
                continue
            cur = self._db.execute(
                "INSERT OR IGNORE INTO sessions(vsid, cwd, created_at) VALUES(?,?,?)", (vsid, cwd, time.time())
            )
            if cur.rowcount:
                self._db.execute("INSERT OR REPLACE INTO settings(k, v) VALUES('last_vsid_seq', ?)", (str(n),))
                self._db.commit()
                return vsid
            self._db.commit()
            n += 1

    def bind_alias(
        self,
        alias_vsid: str,
        target_vsid: str,
        *,
        client_name: str = "",
        backend: str = "",
        pid: int = 0,
    ) -> str:
        """将 alias_vsid 绑定为 target_vsid 所属规范会话的别名，返回规范会话 ID。"""
        canonical = self.resolve_vsid(target_vsid)
        exists = self._db.execute("SELECT 1 FROM sessions WHERE vsid = ?", (canonical,)).fetchone()
        if exists is None:
            raise ValueError(f"未找到会话 `{target_vsid}`。")
        current_canonical = self.resolve_vsid(alias_vsid)
        if alias_vsid == canonical or current_canonical == canonical:
            raise ValueError(f"当前会话已绑定在 `{canonical}`，无需重复同步。")

        old_alias = self._db.execute(
            "SELECT canonical_vsid, parent_vsid FROM session_aliases WHERE alias_vsid = ?", (alias_vsid,)
        ).fetchone()
        if old_alias is None:
            has_msg = self._db.execute(
                "SELECT 1 FROM messages WHERE vsid = ? AND role IN ('user', 'assistant') LIMIT 1", (alias_vsid,)
            ).fetchone()
            has_turn = self._db.execute("SELECT 1 FROM turns WHERE vsid = ? LIMIT 1", (alias_vsid,)).fetchone()
            has_children = self._db.execute(
                "SELECT 1 FROM session_aliases WHERE canonical_vsid = ? LIMIT 1", (alias_vsid,)
            ).fetchone()
            if has_msg is not None or has_turn is not None or has_children is not None:
                raise ValueError(
                    f"当前会话 `{alias_vsid}` 已有对话记录或绑定关系，请新开一个空会话再执行 `/acpw:sync`。"
                )
        else:
            old_parent = str(old_alias[1])
            self._db.execute(
                "UPDATE session_aliases SET parent_vsid = ? WHERE parent_vsid = ?",
                (old_parent, alias_vsid),
            )
            self._db.execute("DELETE FROM session_aliases WHERE alias_vsid = ?", (alias_vsid,))

        ep_row = self._db.execute(
            "SELECT client_name, backend, pid FROM endpoint_activity WHERE client_vsid = ?", (alias_vsid,)
        ).fetchone()
        resolved_client = client_name or (str(ep_row[0]) if ep_row and ep_row[0] else "")
        resolved_backend = backend or (str(ep_row[1]) if ep_row and ep_row[1] else "") or (
            self.session_backend(canonical) or ""
        )
        resolved_pid = pid or (int(ep_row[2]) if ep_row else 0)

        target_known = (
            self._db.execute("SELECT 1 FROM sessions WHERE vsid = ?", (target_vsid,)).fetchone() is not None
            or self._db.execute("SELECT 1 FROM session_aliases WHERE alias_vsid = ?", (target_vsid,)).fetchone()
            is not None
        )
        parent_vsid = target_vsid if target_known else canonical
        now = time.time()

        # 若规范本体尚未写入 endpoint_activity（旧库升级场景），先将其既有 activity 快照落盘，
        # 避免后续别名 touch 覆写 activity.ts 时连带抹掉本体原来的最后活跃时间
        has_root_ep = self._db.execute(
            "SELECT 1 FROM endpoint_activity WHERE client_vsid = ?", (canonical,)
        ).fetchone()
        if has_root_ep is None:
            root_act = self._db.execute(
                "SELECT backend, pid, ts FROM activity WHERE vsid = ?", (canonical,)
            ).fetchone()
            root_created_row = self._db.execute(
                "SELECT created_at FROM sessions WHERE vsid = ?", (canonical,)
            ).fetchone()
            r_backend = str(root_act[0]) if root_act else ""
            r_pid = int(root_act[1]) if root_act else 0
            r_ts = float(root_act[2]) if root_act else (float(root_created_row[0]) if root_created_row else now)
            self._db.execute(
                "INSERT OR IGNORE INTO endpoint_activity(client_vsid, canonical_vsid, client_name, backend, pid, ts)"
                " VALUES(?,?,?,?,?,?)",
                (canonical, canonical, "", r_backend, r_pid, r_ts),
            )

        # 清理新建会话时的空占位行，避免在 sessions/activity 中出现重复会话
        for table in (
            "messages",
            "turns",
            "compactions",
            "model_choices",
            "thought_choices",
            "backend_sessions",
            "activity",
            "sessions",
        ):
            self._db.execute(f"DELETE FROM {table} WHERE vsid = ?", (alias_vsid,))

        self._db.execute(
            "INSERT INTO session_aliases(alias_vsid, canonical_vsid, parent_vsid, created_at) VALUES(?,?,?,?)",
            (alias_vsid, canonical, parent_vsid, now),
        )
        self._db.execute(
            "INSERT OR REPLACE INTO endpoint_activity(client_vsid, canonical_vsid, client_name, backend, pid, ts)"
            " VALUES(?,?,?,?,?,?)",
            (alias_vsid, canonical, resolved_client, resolved_backend, resolved_pid, now),
        )
        self._db.commit()
        return canonical

    def unbind_alias(self, vsid: str) -> str | None:
        """若 vsid 为别名则仅解除绑定（保留本体与历史），返回原规范 ID；否则返回 None。"""
        row = self._db.execute(
            "SELECT canonical_vsid, parent_vsid FROM session_aliases WHERE alias_vsid = ?", (vsid,)
        ).fetchone()
        if row is None:
            return None
        canonical, parent = str(row[0]), str(row[1])
        self._db.execute("UPDATE session_aliases SET parent_vsid = ? WHERE parent_vsid = ?", (parent, vsid))
        self._db.execute("DELETE FROM session_aliases WHERE alias_vsid = ?", (vsid,))
        self._db.execute("DELETE FROM endpoint_activity WHERE client_vsid = ?", (vsid,))
        self._db.commit()
        return canonical

    def session_endpoints(self, vsid: str) -> list[SessionEndpoint]:
        """返回规范会话的所有关联 ID（本体 + 全部别名），按最近活跃时间倒序排列。"""
        canonical = self.resolve_vsid(vsid)
        root_row = self._db.execute("SELECT created_at FROM sessions WHERE vsid = ?", (canonical,)).fetchone()
        if root_row is None:
            return []
        root_created = float(root_row[0])
        act_row = self._db.execute("SELECT backend, pid, ts FROM activity WHERE vsid = ?", (canonical,)).fetchone()
        act_backend = str(act_row[0]) if act_row else ""
        act_pid = int(act_row[1]) if act_row else 0
        act_ts = float(act_row[2]) if act_row else root_created

        ep_rows = {
            str(cid): (str(cname or ""), str(b or ""), int(pid), float(ts))
            for cid, cname, b, pid, ts in self._db.execute(
                "SELECT client_vsid, client_name, backend, pid, ts FROM endpoint_activity WHERE canonical_vsid = ?",
                (canonical,),
            )
        }
        aliases = [
            (str(alias_vsid), str(parent_vsid), float(created_at))
            for alias_vsid, parent_vsid, created_at in self._db.execute(
                "SELECT alias_vsid, parent_vsid, created_at FROM session_aliases WHERE canonical_vsid = ?",
                (canonical,),
            )
        ]

        endpoints: list[SessionEndpoint] = []
        root_ep = ep_rows.get(canonical)
        if root_ep is not None:
            cname, bname, pid, ts = root_ep
        else:
            cname, bname, pid, ts = "", act_backend, act_pid, act_ts
        endpoints.append(
            SessionEndpoint(
                vsid=canonical,
                canonical_vsid=canonical,
                parent_vsid=None,
                client_name=cname,
                backend=bname,
                pid=pid,
                ts=ts,
                created_at=root_created,
            )
        )
        for alias_vsid, parent_vsid, created_at in aliases:
            ep = ep_rows.get(alias_vsid)
            if ep is not None:
                cname, bname, pid, ts = ep
            else:
                cname, bname, pid, ts = "", act_backend, 0, created_at
            endpoints.append(
                SessionEndpoint(
                    vsid=alias_vsid,
                    canonical_vsid=canonical,
                    parent_vsid=parent_vsid,
                    client_name=cname,
                    backend=bname,
                    pid=pid,
                    ts=ts,
                    created_at=created_at,
                )
            )
        endpoints.sort(key=lambda e: (e.ts, e.created_at, e.parent_vsid is None), reverse=True)
        return endpoints

    def recent_messages(self, vsid: str, limit: int = 5) -> list[tuple[str, str]]:
        """返回会话最近 limit 条 user/assistant 消息（按时间正序）。"""
        if limit <= 0:
            return []
        canonical = self.resolve_vsid(vsid)
        rows = self._db.execute(
            "SELECT role, text FROM messages WHERE vsid = ? AND role IN ('user', 'assistant')"
            " ORDER BY id DESC LIMIT ?",
            (canonical, limit),
        ).fetchall()
        rows.reverse()
        return [(str(r), str(t)) for r, t in rows]

    def message_count(self, vsid: str) -> int:
        canonical = self.resolve_vsid(vsid)
        row = self._db.execute(
            "SELECT COUNT(*) FROM messages WHERE vsid = ? AND role IN ('user', 'assistant')", (canonical,)
        ).fetchone()
        return int(row[0]) if row else 0

    def list_syncable_sessions(
        self,
        *,
        exclude_canonical: str | None = None,
        cwd: str | None = None,
        limit: int = 20,
    ) -> list[tuple[str, str, str | None, str | None, int, float]]:
        """列出可同步的非空规范会话：(vsid, cwd, title, backend, turns, updated_at)。"""
        clauses = ["EXISTS (SELECT 1 FROM messages m WHERE m.vsid = s.vsid AND m.role IN ('user', 'assistant'))"]
        params: list[Any] = []
        if exclude_canonical is not None:
            clauses.append("s.vsid != ?")
            params.append(exclude_canonical)
        if cwd is not None:
            clauses.append("s.cwd = ?")
            params.append(cwd)
        where = " WHERE " + " AND ".join(clauses)
        params.append(limit)
        rows = self._db.execute(
            "SELECT s.vsid, s.cwd, s.title, a.backend,"
            " COALESCE((SELECT MAX(m.turn) FROM messages m WHERE m.vsid = s.vsid), 0) AS turns,"
            " COALESCE(a.ts, s.created_at) AS updated_at"
            " FROM sessions s LEFT JOIN activity a ON a.vsid = s.vsid"
            f"{where}"
            " ORDER BY updated_at DESC, s.created_at DESC, s.vsid DESC"
            " LIMIT ?",
            params,
        ).fetchall()
        return [
            (str(vsid), str(row_cwd), title, str(backend) if backend else None, int(turns or 0), float(updated_at))
            for vsid, row_cwd, title, backend, turns, updated_at in rows
        ]

    def add_message(self, vsid: str, turn: int, role: str, text: str) -> None:
        self._db.execute(
            "INSERT INTO messages(vsid, turn, role, text, ts) VALUES(?,?,?,?,?)",
            (vsid, turn, role, text, time.time()),
        )
        self._db.commit()

    def record_turn(self, vsid: str, turn: int, stop_reason: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO turns(vsid, turn, stop_reason, ts) VALUES(?,?,?,?)",
            (vsid, turn, stop_reason, time.time()),
        )
        self._db.commit()

    def delete_turn_messages(self, vsid: str, turn: int) -> None:
        """回滚未落盘完成的单轮悬空消息（如后端直接拒绝 prompt 且未产出任何回复）。"""
        self._db.execute("DELETE FROM messages WHERE vsid=? AND turn=?", (vsid, turn))
        self._db.execute("DELETE FROM turns WHERE vsid=? AND turn=?", (vsid, turn))
        self._db.commit()

    def rollback_last_user_turn(self, vsid: str) -> tuple[str, int] | None:
        """回退最后一个用户轮次：返回 (text, turn) 并删除该轮次起的所有消息/轮次。"""
        row = self._db.execute(
            "SELECT id, turn, text FROM messages WHERE vsid=? AND role='user' ORDER BY id DESC LIMIT 1",
            (vsid,),
        ).fetchone()
        if row is None:
            return None
        msg_id, turn, text = int(row[0]), int(row[1]), str(row[2])
        completed = self.latest_completed(vsid)
        if completed is not None and msg_id <= completed[1]:
            raise ValueError("上一轮已被历史压缩摘要覆盖，无法回退重试。")
        self._db.execute("DELETE FROM messages WHERE vsid=? AND turn >= ?", (vsid, turn))
        self._db.execute("DELETE FROM turns WHERE vsid=? AND turn >= ?", (vsid, turn))
        self._db.execute("DELETE FROM compactions WHERE vsid=? AND anchor >= ?", (vsid, msg_id))
        self._db.commit()
        return text, turn

    def history(self, vsid: str, after_id: int = 0) -> list[tuple[str, str]]:
        rows = self._db.execute(
            "SELECT role, text FROM messages WHERE vsid = ? AND id > ? ORDER BY id", (vsid, after_id)
        ).fetchall()
        return [(r, t) for r, t in rows if r in ("user", "assistant")]

    def find_session_by_pids(self, pids: Sequence[int], *, cwd: str | None = None) -> str | None:
        """按 acpw 进程 PID（优先 endpoint_activity，再查 activity）定位最近活跃的规范会话。"""
        clean_pids = [int(p) for p in pids if p > 0]
        if not clean_pids:
            return None
        placeholders = ",".join("?" for _ in clean_pids)
        norm_cwd = os.path.normpath(cwd) if cwd else None

        candidates: list[tuple[int, int, float, str]] = []
        ep_rows = self._db.execute(
            f"SELECT ea.canonical_vsid, s.cwd, ea.ts FROM endpoint_activity ea"
            f" JOIN sessions s ON s.vsid = ea.canonical_vsid"
            f" WHERE ea.pid IN ({placeholders})",
            clean_pids,
        ).fetchall()
        for canonical, row_cwd, ts in ep_rows:
            cwd_match = 1 if (norm_cwd is not None and os.path.normpath(str(row_cwd)) == norm_cwd) else 0
            candidates.append((cwd_match, 1, float(ts), str(canonical)))

        act_rows = self._db.execute(
            f"SELECT a.vsid, s.cwd, a.ts FROM activity a"
            f" JOIN sessions s ON s.vsid = a.vsid"
            f" WHERE a.pid IN ({placeholders})",
            clean_pids,
        ).fetchall()
        for canonical, row_cwd, ts in act_rows:
            cwd_match = 1 if (norm_cwd is not None and os.path.normpath(str(row_cwd)) == norm_cwd) else 0
            candidates.append((cwd_match, 0, float(ts), str(canonical)))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[2], item[1]), reverse=True)
        return candidates[0][3]

    def list_sessions_for_cwd(self, cwd: str | None, *, include_empty: bool = False) -> list[str]:
        """返回规范会话 ID 列表（按最近活跃倒序）；cwd 为 None 时扫描所有工作目录。"""
        norm_cwd = os.path.normpath(cwd) if cwd is not None else None
        rows = self._db.execute(
            "SELECT s.vsid, s.cwd, COALESCE(a.ts, s.created_at) AS updated_at, s.created_at,"
            " EXISTS (SELECT 1 FROM messages m WHERE m.vsid = s.vsid AND m.role IN ('user', 'assistant')) AS has_msg"
            " FROM sessions s LEFT JOIN activity a ON a.vsid = s.vsid"
            " ORDER BY updated_at DESC, s.created_at DESC, s.vsid DESC"
        ).fetchall()
        result: list[str] = []
        for vsid, row_cwd, _updated, _created, has_msg in rows:
            if norm_cwd is not None and os.path.normpath(str(row_cwd)) != norm_cwd:
                continue
            if not include_empty and not has_msg:
                continue
            result.append(str(vsid))
        return result

    def export_session(
        self,
        vsid: str,
        *,
        user_only: bool = False,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> ExportSession | None:
        """读取单个规范会话的元信息与消息（不裁剪）；时间区间为 [since_ts, until_ts)。"""
        canonical = self.resolve_vsid(vsid)
        row = self._db.execute(
            "SELECT s.vsid, s.cwd, s.title, a.backend, s.created_at, COALESCE(a.ts, s.created_at)"
            " FROM sessions s LEFT JOIN activity a ON a.vsid = s.vsid"
            " WHERE s.vsid = ?",
            (canonical,),
        ).fetchone()
        if row is None:
            return None

        clauses = ["m.vsid = ?"]
        params: list[Any] = [canonical]
        if user_only:
            clauses.append("m.role = 'user'")
        else:
            clauses.append("m.role IN ('user', 'assistant')")
        if since_ts is not None:
            clauses.append("m.ts >= ?")
            params.append(since_ts)
        if until_ts is not None:
            clauses.append("m.ts < ?")
            params.append(until_ts)

        msg_rows = self._db.execute(
            f"SELECT m.id, m.turn, m.role, m.text, m.ts, t.stop_reason"
            f" FROM messages m"
            f" LEFT JOIN turns t ON t.vsid = m.vsid AND t.turn = m.turn"
            f" WHERE {' AND '.join(clauses)} ORDER BY m.id ASC",
            params,
        ).fetchall()
        messages = [
            ExportMessage(
                id=int(mid),
                turn=int(turn),
                role=str(role),
                text=str(text),
                ts=float(ts),
                stop_reason=str(stop_reason) if stop_reason is not None else None,
            )
            for mid, turn, role, text, ts, stop_reason in msg_rows
        ]
        return ExportSession(
            vsid=str(row[0]),
            cwd=str(row[1]),
            title=str(row[2]) if row[2] else None,
            backend=str(row[3]) if row[3] else None,
            created_at=float(row[4]),
            updated_at=float(row[5]),
            messages=messages,
        )

    def apply_compaction(
        self, vsid: str, cid: str, *, status: str | None = None, summary: str | None = None, chunk: str | None = None
    ) -> None:
        """按协议补丁语义落库：首次出现固定 anchor，之后同 cid 就地更新。"""
        row = self._db.execute("SELECT status, summary FROM compactions WHERE vsid=? AND cid=?", (vsid, cid)).fetchone()
        if row is None:
            status = status or "in_progress"
            text = ""
            anchor = int(
                self._db.execute("SELECT COALESCE(MAX(id), 0) FROM messages WHERE vsid=?", (vsid,)).fetchone()[0]
            )
            if summary is not None:
                text = summary
            if chunk:
                text += chunk
            self._db.execute(
                "INSERT INTO compactions(vsid, cid, status, summary, anchor, ts) VALUES(?,?,?,?,?,?)",
                (vsid, cid, status, text, anchor, time.time()),
            )
        else:
            new_status, new_summary = row
            if status is not None:
                new_status = status
            if summary is not None:
                new_summary = summary
            if chunk:
                new_summary += chunk
            self._db.execute(
                "UPDATE compactions SET status=?, summary=? WHERE vsid=? AND cid=?",
                (new_status, new_summary, vsid, cid),
            )
        self._db.commit()

    def latest_completed(self, vsid: str) -> tuple[str, int] | None:
        """最新的、带摘要的已完成压缩：(summary, anchor)。anchor 之前的消息已被摘要覆盖。"""
        row = self._db.execute(
            "SELECT summary, anchor FROM compactions WHERE vsid=? AND status='completed' AND summary != ''"
            " ORDER BY anchor DESC, rowid DESC LIMIT 1",
            (vsid,),
        ).fetchone()
        return (row[0], row[1]) if row else None

    def timeline(self, vsid: str) -> list[tuple[str, Any]]:
        """消息与压缩实体按接收顺序交错：("message", (role, text)) / ("compaction", (cid, status, summary))。"""
        items: list[tuple[tuple[int, int, int], str, Any]] = []
        for mid, role, text in self._db.execute(
            "SELECT id, role, text FROM messages WHERE vsid=? ORDER BY id", (vsid,)
        ):
            if role in ("user", "assistant"):
                items.append(((mid, 0, 0), "message", (role, text)))
        for rowid, cid, status, summary, anchor in self._db.execute(
            "SELECT rowid, cid, status, summary, anchor FROM compactions WHERE vsid=?", (vsid,)
        ):
            items.append(((anchor, 1, rowid), "compaction", (cid, status, summary)))
        items.sort(key=lambda x: x[0])
        return [(kind, payload) for _, kind, payload in items]

    def replay_window(self, vsid: str, max_turns: int = 10) -> tuple[list[tuple[str, Any]], int]:
        """返回前端回放的时间线窗口与被省略的早期轮次数：(items, omitted_turns)。"""
        if max_turns <= 0:
            return self.timeline(vsid), 0

        turn_rows = self._db.execute(
            "SELECT DISTINCT turn FROM messages WHERE vsid=? AND role IN ('user', 'assistant') ORDER BY turn",
            (vsid,),
        ).fetchall()
        turns = [int(r[0]) for r in turn_rows]
        if len(turns) <= max_turns:
            return self.timeline(vsid), 0

        cutoff_turn = turns[-max_turns]
        omitted_turns = len(turns) - max_turns
        cutoff_row = self._db.execute(
            "SELECT MIN(id) FROM messages WHERE vsid=? AND turn >= ? AND role IN ('user', 'assistant')",
            (vsid, cutoff_turn),
        ).fetchone()
        cutoff_id = int(cutoff_row[0]) if cutoff_row and cutoff_row[0] is not None else 0

        items: list[tuple[tuple[int, int, int], str, Any]] = []
        for mid, role, text in self._db.execute(
            "SELECT id, role, text FROM messages WHERE vsid=? AND id >= ? ORDER BY id", (vsid, cutoff_id)
        ):
            if role in ("user", "assistant"):
                items.append(((mid, 0, 0), "message", (role, text)))

        latest_cid_row = self._db.execute(
            "SELECT cid FROM compactions WHERE vsid=? AND status='completed' AND summary != ''"
            " ORDER BY anchor DESC, rowid DESC LIMIT 1",
            (vsid,),
        ).fetchone()
        latest_cid = latest_cid_row[0] if latest_cid_row else None

        for rowid, cid, status, summary, anchor in self._db.execute(
            "SELECT rowid, cid, status, summary, anchor FROM compactions WHERE vsid=?", (vsid,)
        ):
            if anchor >= cutoff_id or cid == latest_cid:
                items.append(((anchor, 1, rowid), "compaction", (cid, status, summary)))

        items.sort(key=lambda x: x[0])
        return [(kind, payload) for _, kind, payload in items], omitted_turns

    def last_turn(self, vsid: str) -> int:
        row = self._db.execute("SELECT MAX(turn) FROM messages WHERE vsid = ?", (vsid,)).fetchone()
        return row[0] or 0

    def get_setting(self, key: str) -> str | None:
        row = self._db.execute("SELECT v FROM settings WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_setting(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO settings(k, v) VALUES(?,?)", (key, value))
        self._db.commit()

    def cache_models(self, backend: str, data: dict[str, Any]) -> None:
        self.set_setting(f"models:{backend}", json.dumps({**data, "ts": time.time()}))

    def cached_models(self, backend: str, ttl: float | None = 600.0) -> dict[str, Any] | None:
        raw = self.get_setting(f"models:{backend}")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if ttl is not None and time.time() - float(data.get("ts", 0)) > ttl:
            return None
        return data

    def cache_backend_init(self, backend: str, cmd: Sequence[str], data: dict[str, Any]) -> None:
        """缓存后端 initialize 响应能力，附带启动命令指纹（命令变更时自动失效）。"""
        payload = {"cmd": [str(x) for x in cmd], "data": data, "ts": time.time()}
        self.set_setting(f"init:{backend}", json.dumps(payload, ensure_ascii=False))

    def cached_backend_init(
        self,
        backend: str,
        *,
        cmd: Sequence[str] | None = None,
        ttl: float | None = None,
    ) -> dict[str, Any] | None:
        raw = self.get_setting(f"init:{backend}")
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            return None
        if cmd is not None and payload.get("cmd") != [str(x) for x in cmd]:
            return None
        if ttl is not None and time.time() - float(payload.get("ts", 0)) > ttl:
            return None
        return payload["data"]

    def acquire_probe_lease(
        self,
        backend: str,
        *,
        owner: str,
        ttl: float = PROBE_LEASE_TTL,
        now: float | None = None,
    ) -> bool:
        """原子抢占某后端的探测租约；若已被其它进程持有且未过期则返回 False。"""
        ts = time.time() if now is None else float(now)
        key = f"probe_lease:{backend}"
        try:
            if self._db.in_transaction:
                self._db.commit()
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT v FROM settings WHERE k = ?", (key,)).fetchone()
            if row is not None:
                try:
                    existing = json.loads(str(row[0]))
                except ValueError:
                    existing = None
                if (
                    isinstance(existing, dict)
                    and existing.get("owner") != owner
                    and float(existing.get("expires_at", 0)) > ts
                ):
                    self._db.commit()
                    return False
            self._db.execute(
                "INSERT OR REPLACE INTO settings(k, v) VALUES(?,?)",
                (key, json.dumps({"owner": owner, "expires_at": ts + max(1.0, ttl)})),
            )
            self._db.commit()
            return True
        except sqlite3.OperationalError:
            if self._db.in_transaction:
                self._db.rollback()
            return False

    def release_probe_lease(self, backend: str, *, owner: str) -> None:
        """释放当前进程持有的探测租约，避免误删其它进程新抢占的租约。"""
        key = f"probe_lease:{backend}"
        try:
            if self._db.in_transaction:
                self._db.commit()
            self._db.execute("BEGIN IMMEDIATE")
            row = self._db.execute("SELECT v FROM settings WHERE k = ?", (key,)).fetchone()
            if row is not None:
                try:
                    existing = json.loads(str(row[0]))
                except ValueError:
                    existing = None
                if not isinstance(existing, dict) or existing.get("owner") == owner:
                    self._db.execute("DELETE FROM settings WHERE k = ?", (key,))
            self._db.commit()
        except sqlite3.OperationalError:
            if self._db.in_transaction:
                self._db.rollback()

    def model_choice(self, vsid: str, backend: str) -> str | None:
        row = self._db.execute("SELECT value FROM model_choices WHERE vsid=? AND backend=?", (vsid, backend)).fetchone()
        return row[0] if row else None

    def last_model(self, vsid: str, backend: str) -> str | None:
        """会话在指定后端上次使用的模型；若无显式记录则回退到该后端的缓存默认模型。"""
        choice = self.model_choice(vsid, backend)
        if choice:
            return choice
        cached = self.cached_models(backend, ttl=None)
        current = cached.get("current") if cached else None
        return str(current) if current else None

    def set_model_choice(self, vsid: str, backend: str, value: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO model_choices(vsid, backend, value) VALUES(?,?,?)", (vsid, backend, value)
        )
        self._db.commit()

    def record_model_usage(
        self,
        backend: str,
        value: str,
        *,
        now: float | None = None,
        half_life: float = MODEL_USAGE_HALF_LIFE_SECONDS,
    ) -> float:
        """按指数半衰期累计模型使用分：S(t) = S(t_last) * 0.5^((t - t_last) / H) + 1。"""
        if not backend or not value:
            return 0.0
        ts = time.time() if now is None else float(now)
        hl = half_life if half_life > 0 else MODEL_USAGE_HALF_LIFE_SECONDS
        row = self._db.execute(
            "SELECT score, use_count, last_used_at FROM model_usage WHERE backend=? AND value=?",
            (backend, value),
        ).fetchone()
        if row is not None:
            old_score, old_count, old_ts = float(row[0]), int(row[1]), float(row[2])
            elapsed = max(0.0, ts - old_ts)
            new_score = old_score * (0.5 ** (elapsed / hl)) + 1.0
            new_count = old_count + 1
            new_ts = max(ts, old_ts)
        else:
            new_score = 1.0
            new_count = 1
            new_ts = ts
        self._db.execute(
            "INSERT OR REPLACE INTO model_usage(backend, value, score, use_count, last_used_at)"
            " VALUES(?,?,?,?,?)",
            (backend, value, new_score, new_count, new_ts),
        )
        self._db.commit()
        return new_score

    def model_usage_scores(
        self,
        *,
        now: float | None = None,
        half_life: float = MODEL_USAGE_HALF_LIFE_SECONDS,
    ) -> dict[tuple[str, str], tuple[float, float]]:
        """返回各 (backend, model) 在当前时刻的衰减分数与最近使用时间。"""
        ts = time.time() if now is None else float(now)
        hl = half_life if half_life > 0 else MODEL_USAGE_HALF_LIFE_SECONDS
        scores: dict[tuple[str, str], tuple[float, float]] = {}
        for backend, value, raw_score, last_used_at in self._db.execute(
            "SELECT backend, value, score, last_used_at FROM model_usage"
        ):
            last_ts = float(last_used_at)
            elapsed = max(0.0, ts - last_ts)
            decayed = float(raw_score) * (0.5 ** (elapsed / hl))
            if decayed > 0.0:
                scores[(str(backend), str(value))] = (decayed, last_ts)
        return scores

    def thought_level(self, vsid: str, backend: str) -> str | None:
        row = self._db.execute(
            "SELECT value FROM thought_choices WHERE vsid=? AND backend=?", (vsid, backend)
        ).fetchone()
        return str(row[0]) if row else None

    def set_thought_level(self, vsid: str, backend: str, value: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO thought_choices(vsid, backend, value) VALUES(?,?,?)", (vsid, backend, value)
        )
        self._db.commit()

    def backend_session(self, vsid: str, backend: str) -> tuple[str, int, list[str]] | None:
        row = self._db.execute(
            "SELECT bsid, turn, mcp_names FROM backend_sessions WHERE vsid=? AND backend=?",
            (vsid, backend),
        ).fetchone()
        if not row:
            return None
        try:
            names = [str(x) for x in json.loads(str(row[2]))]
        except ValueError:
            names = []
        return str(row[0]), int(row[1]), names

    def set_backend_session(
        self,
        vsid: str,
        backend: str,
        bsid: str,
        turn: int,
        mcp_names: Sequence[str] | None = None,
    ) -> None:
        encoded = json.dumps([str(x) for x in (mcp_names or ())], ensure_ascii=False)
        self._db.execute(
            "INSERT OR REPLACE INTO backend_sessions(vsid, backend, bsid, turn, mcp_names, ts) VALUES(?,?,?,?,?,?)",
            (vsid, backend, bsid, turn, encoded, time.time()),
        )
        self._db.commit()

    def clear_backend_session(self, vsid: str, backend: str | None = None) -> None:
        if backend is None:
            self._db.execute("DELETE FROM backend_sessions WHERE vsid=?", (vsid,))
        else:
            self._db.execute("DELETE FROM backend_sessions WHERE vsid=? AND backend=?", (vsid, backend))
        self._db.commit()

    def touch(
        self,
        vsid: str,
        backend: str,
        pid: int,
        *,
        client_vsid: str | None = None,
        client_name: str | None = None,
    ) -> None:
        canonical = self.resolve_vsid(vsid)
        cid = client_vsid or vsid
        now = time.time()
        cname = client_name or ""
        if not cname:
            prev = self._db.execute(
                "SELECT client_name FROM endpoint_activity WHERE client_vsid = ?", (cid,)
            ).fetchone()
            if prev and prev[0]:
                cname = str(prev[0])
        self._db.execute(
            "INSERT OR REPLACE INTO activity(vsid, backend, pid, ts) VALUES(?,?,?,?)", (canonical, backend, pid, now)
        )
        self._db.execute(
            "INSERT OR REPLACE INTO endpoint_activity(client_vsid, canonical_vsid, client_name, backend, pid, ts)"
            " VALUES(?,?,?,?,?,?)",
            (cid, canonical, cname, backend, pid, now),
        )
        self._db.commit()

    def session_backend(self, vsid: str) -> str | None:
        canonical = self.resolve_vsid(vsid)
        row = self._db.execute("SELECT backend FROM activity WHERE vsid = ?", (canonical,)).fetchone()
        return str(row[0]) if row else None

    def activity(self) -> list[tuple[str, str, int, float, str | None]]:
        return [
            (vsid, backend, pid, ts, title)
            for vsid, backend, pid, ts, title in self._db.execute(
                "SELECT a.vsid, a.backend, a.pid, a.ts, s.title"
                " FROM activity a LEFT JOIN sessions s ON s.vsid = a.vsid ORDER BY a.ts DESC"
            )
        ]

    def non_empty_vsids(self) -> set[str]:
        """返回至少含有一条消息、轮次或压缩摘要的会话 ID 集合。"""
        rows = self._db.execute(
            """
            SELECT vsid FROM messages
            UNION
            SELECT vsid FROM turns
            UNION
            SELECT vsid FROM compactions
            """
        ).fetchall()
        return {str(row[0]) for row in rows}

    def total_messages(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM messages WHERE role IN ('user', 'assistant')").fetchone()
        return int(row[0]) if row else 0

    def clean_candidates(self) -> list[tuple[str, int, float, bool]]:
        """返回 (vsid, pid, ts, is_empty) 列表，供 clean 按空会话或过期天数筛选。"""
        non_empty = self.non_empty_vsids()
        rows = self._db.execute(
            """
            SELECT s.vsid,
                   COALESCE(a.pid, 0) AS pid,
                   COALESCE(a.ts, s.created_at) AS ts
            FROM sessions s
            LEFT JOIN activity a ON a.vsid = s.vsid
            ORDER BY ts DESC, s.created_at DESC
            """
        ).fetchall()
        return [(str(vsid), int(pid), float(ts), str(vsid) not in non_empty) for vsid, pid, ts in rows]

    def list_sessions(
        self, cwd: str | None = None, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[tuple[str, str, str | None, float]], bool]:
        """按最近活跃时间倒序列出虚拟会话，返回 (rows, has_more)。"""
        params: list[Any] = []
        where = ""
        if cwd is not None:
            where = " WHERE s.cwd = ?"
            params.append(cwd)
        params.extend([limit + 1, offset])
        rows = self._db.execute(
            "SELECT s.vsid, s.cwd, s.title, COALESCE(a.ts, s.created_at) AS updated_at"
            " FROM sessions s LEFT JOIN activity a ON a.vsid = s.vsid"
            f"{where}"
            " ORDER BY updated_at DESC, s.created_at DESC, s.vsid DESC"
            " LIMIT ? OFFSET ?",
            params,
        ).fetchall()
        has_more = len(rows) > limit
        items = [
            (str(vsid), str(row_cwd), title, float(updated_at)) for vsid, row_cwd, title, updated_at in rows[:limit]
        ]
        return items, has_more

    def set_title(self, vsid: str, title: str) -> None:
        self._db.execute("UPDATE sessions SET title = ? WHERE vsid = ?", (title, vsid))
        self._db.commit()

    def get_title(self, vsid: str) -> str | None:
        row = self._db.execute("SELECT title FROM sessions WHERE vsid = ?", (vsid,)).fetchone()
        return row[0] if row else None

    def set_mode(self, vsid: str, mode_id: str | None) -> None:
        self._db.execute("UPDATE sessions SET mode = ? WHERE vsid = ?", (mode_id, vsid))
        self._db.commit()

    def get_mode(self, vsid: str) -> str | None:
        row = self._db.execute("SELECT mode FROM sessions WHERE vsid = ?", (vsid,)).fetchone()
        return str(row[0]) if row and row[0] is not None else None

    def first_user_text(self, vsid: str) -> str | None:
        row = self._db.execute(
            "SELECT text FROM messages WHERE vsid = ? AND role = 'user' ORDER BY id LIMIT 1", (vsid,)
        ).fetchone()
        return row[0] if row else None

    def purge(self, vsids: list[str]) -> None:
        for vsid in vsids:
            for table in (
                "messages",
                "turns",
                "compactions",
                "model_choices",
                "thought_choices",
                "backend_sessions",
                "activity",
            ):
                self._db.execute(f"DELETE FROM {table} WHERE vsid = ?", (vsid,))
            self._db.execute("DELETE FROM session_aliases WHERE canonical_vsid = ? OR alias_vsid = ?", (vsid, vsid))
            self._db.execute("DELETE FROM endpoint_activity WHERE canonical_vsid = ? OR client_vsid = ?", (vsid, vsid))
            self._db.execute("DELETE FROM sessions WHERE vsid = ?", (vsid,))
        self._db.commit()

    def vacuum(self) -> bool:
        """删除后压缩文件；有并发进程占用时失败返回 False。"""
        try:
            self._db.execute("VACUUM")
            return True
        except sqlite3.OperationalError:
            return False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._db.close()
