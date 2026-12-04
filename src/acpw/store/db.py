from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any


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
            """
        )
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(sessions)")}
        if "title" not in cols:
            self._db.execute("ALTER TABLE sessions ADD COLUMN title TEXT")
        if "mode" not in cols:
            self._db.execute("ALTER TABLE sessions ADD COLUMN mode TEXT")
        self._db.commit()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def add_session(self, vsid: str, cwd: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO sessions(vsid, cwd, created_at) VALUES(?,?,?)", (vsid, cwd, time.time())
        )
        self._db.commit()

    def get_cwd(self, vsid: str) -> str | None:
        row = self._db.execute("SELECT cwd FROM sessions WHERE vsid = ?", (vsid,)).fetchone()
        return str(row[0]) if row else None

    def claim_vsid(self, cwd: str) -> str:
        """分配全局唯一的虚拟会话 id（多连接/多进程共用同一 DB 也不冲突）。"""
        row = self._db.execute(
            "SELECT MAX(CAST(substr(vsid, 6) AS INTEGER)) FROM sessions WHERE vsid LIKE 'acpw-%'"
        ).fetchone()
        n = (row[0] or 0) + 1
        while True:
            vsid = f"acpw-{n}"
            cur = self._db.execute(
                "INSERT OR IGNORE INTO sessions(vsid, cwd, created_at) VALUES(?,?,?)", (vsid, cwd, time.time())
            )
            self._db.commit()
            if cur.rowcount:
                return vsid
            n += 1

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

    def touch(self, vsid: str, backend: str, pid: int) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO activity(vsid, backend, pid, ts) VALUES(?,?,?,?)", (vsid, backend, pid, time.time())
        )
        self._db.commit()

    def session_backend(self, vsid: str) -> str | None:
        row = self._db.execute("SELECT backend FROM activity WHERE vsid = ?", (vsid,)).fetchone()
        return str(row[0]) if row else None

    def activity(self) -> list[tuple[str, str, int, float, str | None]]:
        return [
            (vsid, backend, pid, ts, title)
            for vsid, backend, pid, ts, title in self._db.execute(
                "SELECT a.vsid, a.backend, a.pid, a.ts, s.title"
                " FROM activity a LEFT JOIN sessions s ON s.vsid = a.vsid ORDER BY a.ts DESC"
            )
        ]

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
            for table in ("messages", "turns", "compactions", "model_choices", "activity"):
                self._db.execute(f"DELETE FROM {table} WHERE vsid = ?", (vsid,))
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
