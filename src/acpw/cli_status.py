from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from acpw import __version__
from acpw.cli_fmt import (
    _ansi,
    _bar,
    _fmt_bytes,
    _fmt_duration,
    _format_session_ids_cell,
    _format_state_cell,
    _pad,
    _preview,
    _rss_bar_color,
    _shorten_home,
    _use_color,
)
from acpw.config import config_path, load_backends
from acpw.store import SessionEndpoint, Store, default_home


@dataclass(frozen=True)
class _ProcInfo:
    pid: int
    ppid: int
    rss_bytes: int
    elapsed_sec: float | None
    argv: list[str]


def _alive(pid: int, *, proc_root: Path = Path("/proc")) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    status = proc_root / str(pid) / "status"
    if status.is_file():
        try:
            for line in status.read_text(errors="replace").splitlines():
                if line.startswith("State:") and line.split(":", 1)[1].lstrip().startswith("Z"):
                    return False
                if line.startswith("Tgid:") and int(line.split(":", 1)[1].strip()) != pid:
                    return False
        except OSError:
            return False
        except ValueError:
            pass
    return True


def _parse_ps_etime(raw: str) -> float | None:
    """解析 ps etime 字段：[[dd-]hh:]mm:ss。"""
    raw = raw.strip()
    if not raw:
        return None
    days = 0
    if "-" in raw:
        d_part, raw = raw.split("-", 1)
        if not d_part.isdigit():
            return None
        days = int(d_part)
    parts = raw.split(":")
    if not all(p.isdigit() for p in parts):
        return None
    if len(parts) == 2:
        h, m, s = 0, int(parts[0]), int(parts[1])
    elif len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    else:
        return None
    return float(days * 86400 + h * 3600 + m * 60 + s)


def _read_proc_snapshot(*, proc_root: Path = Path("/proc")) -> dict[int, _ProcInfo]:
    """读取本机进程表快照（Linux 读 /proc，其他 POSIX 退化调用 ps）。"""
    if proc_root.is_dir():
        uptime: float | None = None
        uptime_file = proc_root / "uptime"
        if uptime_file.is_file():
            try:
                uptime = float(uptime_file.read_text(errors="replace").split()[0])
            except (OSError, ValueError, IndexError):
                uptime = None
        try:
            hz = int(os.sysconf("SC_CLK_TCK"))
        except (AttributeError, ValueError, OSError):
            hz = 100
        out: dict[int, _ProcInfo] = {}
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return out
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            status_file = entry / "status"
            try:
                status_text = status_file.read_text(errors="replace")
            except OSError:
                continue
            ppid = 0
            tgid = pid
            rss_bytes = 0
            zombie = False
            for line in status_text.splitlines():
                if line.startswith("State:") and line.split(":", 1)[1].lstrip().startswith("Z"):
                    zombie = True
                    break
                if line.startswith("Tgid:"):
                    try:
                        tgid = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("PPid:"):
                    try:
                        ppid = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        pass
                elif line.startswith("VmRSS:"):
                    fields = line.split(":", 1)[1].split()
                    if fields and fields[0].isdigit():
                        rss_bytes = int(fields[0]) * 1024
            if zombie or tgid != pid:
                continue
            argv: list[str] = []
            try:
                raw_cmd = (entry / "cmdline").read_bytes()
                if raw_cmd:
                    argv = [part.decode("utf-8", errors="replace") for part in raw_cmd.split(b"\x00") if part]
            except OSError:
                pass
            elapsed: float | None = None
            if uptime is not None and hz > 0:
                try:
                    stat_text = (entry / "stat").read_text(errors="replace")
                    idx = stat_text.rfind(")")
                    if idx != -1:
                        rest = stat_text[idx + 2 :].split()
                        if len(rest) > 19:
                            elapsed = max(0.0, uptime - int(rest[19]) / hz)
                except (OSError, ValueError):
                    pass
            out[pid] = _ProcInfo(pid=pid, ppid=ppid, rss_bytes=rss_bytes, elapsed_sec=elapsed, argv=argv)
        return out

    try:
        res = subprocess.run(
            ["ps", "-axo", "pid=,ppid=,rss=,etime=,args="],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if res.returncode != 0:
        return {}
    out = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            rss_bytes = int(parts[2]) * 1024
        except ValueError:
            continue
        elapsed = _parse_ps_etime(parts[3])
        cmd_str = parts[4] if len(parts) > 4 else ""
        try:
            argv = shlex.split(cmd_str) if cmd_str else []
        except ValueError:
            argv = cmd_str.split()
        out[pid] = _ProcInfo(pid=pid, ppid=ppid, rss_bytes=rss_bytes, elapsed_sec=elapsed, argv=argv)
    return out


def _short_cmd(argv: list[str], limit: int = 28) -> str:
    if not argv:
        return "?"
    exe = Path(argv[0]).name
    rest = argv[1:]
    if exe.startswith("python") and rest:
        if rest[0] == "-m" and len(rest) >= 2:
            parts = [rest[1], *rest[2:]]
        elif Path(rest[0]).name == "acpw":
            parts = ["acpw", *rest[1:]]
        else:
            parts = [exe, Path(rest[0]).name, *rest[1:]]
    else:
        parts = [exe, *rest]
    return _preview(" ".join(parts), limit)


def _is_acpw_proxy_argv(argv: list[str]) -> bool:
    """判断进程命令行是否为运行中的 `acpw acp` 或 `acpw http`。"""
    if not argv:
        return False
    exe = Path(argv[0]).name
    args: list[str] = []
    if exe == "acpw":
        args = argv[1:]
    elif exe.startswith("python") and len(argv) >= 2:
        if argv[1] == "-m" and len(argv) >= 3 and argv[2] == "acpw":
            args = argv[3:]
        elif Path(argv[1]).name == "acpw":
            args = argv[2:]
    else:
        return False
    return bool(args and args[0] in ("acp", "http"))


def _argv_home(argv: list[str]) -> str | None:
    for i, tok in enumerate(argv):
        if tok == "--home" and i + 1 < len(argv):
            return str(Path(argv[i + 1]).expanduser().resolve())
        if tok.startswith("--home="):
            return str(Path(tok.split("=", 1)[1]).expanduser().resolve())
    return None


def _db_disk_usage(db: Path) -> tuple[bool, int, int, int]:
    """返回 (exists, total_bytes, db_bytes, wal_bytes)。"""
    if not db.exists():
        return False, 0, 0, 0
    db_bytes = db.stat().st_size
    wal_path = db.with_name(db.name + "-wal")
    shm_path = db.with_name(db.name + "-shm")
    wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0
    shm_bytes = shm_path.stat().st_size if shm_path.exists() else 0
    return True, db_bytes + wal_bytes + shm_bytes, db_bytes, wal_bytes


def _status_detail(store: Store, raw_id: str, *, color: bool) -> int:
    matched = store.find_vsid_ci(raw_id)
    if matched is None:
        sys.stderr.write(f"session not found: {raw_id}\n")
        return 1
    canonical = store.resolve_vsid(matched)
    endpoints = store.session_endpoints(canonical)
    active_vsid = endpoints[0].vsid if endpoints else canonical
    backend = store.session_backend(canonical) or "-"
    model = (store.last_model(canonical, backend) if backend != "-" else None) or "-"
    mode = store.get_mode(canonical) or "default"
    title = store.get_title(canonical)
    cwd = store.get_cwd(canonical) or "-"
    turns = store.last_turn(canonical)
    msg_count = store.message_count(canonical)
    compacted = store.latest_completed(canonical) is not None

    header_title = f"  ({title})" if title else ""
    via_note = f"  [via alias {matched}]" if matched != canonical else ""
    print(f"{_ansi(f'Session {canonical}', '1', color)}{header_title}{_ansi(via_note, '33', color)}")
    print(f"  backend : {backend}")
    print(f"  model   : {model}")
    print(f"  mode    : {mode}")
    turns_extra = f"{turns} ({msg_count} messages, compacted)" if compacted else f"{turns} ({msg_count} messages)"
    print(f"  turns   : {turns_extra}")
    print(f"  cwd     : {cwd}")
    if not title:
        first = store.first_user_text(canonical)
        if first:
            print(f"  preview : {_preview(first, 64)}")

    print()
    count = len(endpoints)
    if count > 1:
        print(f"Session IDs ({count} linked, {_ansi('*', '1;36', color)} = last active):")
    else:
        print(f"Session IDs (1, {_ansi('*', '1;36', color)} = last active):")

    ep_by_id = {ep.vsid: ep for ep in endpoints}
    root = ep_by_id.get(canonical) or (endpoints[0] if endpoints else None)
    if root is None:
        return 0
    children: dict[str, list[SessionEndpoint]] = {}
    for ep in endpoints:
        if ep.vsid == root.vsid:
            continue
        parent = ep.parent_vsid if ep.parent_vsid in ep_by_id else root.vsid
        children.setdefault(parent, []).append(ep)
    for group in children.values():
        group.sort(key=lambda e: (e.created_at, e.vsid))

    tree_rows: list[tuple[str, str, SessionEndpoint]] = []

    def walk(node: SessionEndpoint, line_prefix: str, connector: str, child_base: str) -> None:
        tree_rows.append((line_prefix, connector, node))
        kids = children.get(node.vsid, [])
        for i, child in enumerate(kids):
            is_last = i == len(kids) - 1
            child_conn = "└─" if is_last else "├─"
            next_base = child_base + ("  " if is_last else "│ ")
            walk(child, child_base, child_conn, next_base)

    walk(root, "  ", "", "  ")

    rendered: list[tuple[str, int, str, str, str, str, str]] = []
    for prefix, connector, ep in tree_rows:
        is_active = ep.vsid == active_vsid
        is_root = ep.vsid == canonical
        bullet = _ansi("●", "1;36" if is_active else ("33" if is_root else "2"), color)
        id_plain = ep.vsid
        id_col = _ansi(id_plain, "1;36", color) if is_active else id_plain

        badges_plain: list[str] = []
        badges_col: list[str] = []
        if is_active:
            badges_plain.append("*")
            badges_col.append(_ansi("*", "1;36", color))
        if is_root:
            badges_plain.append("[root]")
            badges_col.append(_ansi("[root]", "33", color))

        badge_plain_str = (" " + " ".join(badges_plain)) if badges_plain else ""
        badge_col_str = (" " + " ".join(badges_col)) if badges_col else ""

        branch_plain = f"{prefix}{connector}● {id_plain}{badge_plain_str}"
        branch_col = f"{_ansi(prefix + connector, '2', color)}{bullet} {id_col}{badge_col_str}"

        client = ep.client_name or "-"
        alive = ep.pid > 0 and _alive(ep.pid)
        state = "alive" if alive else "exited"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ep.ts))
        pid_text = f"pid {ep.pid}" if ep.pid > 0 else "pid -"
        tail_badge = _ansi("(active)", "36", color) if is_active and count > 1 else ""
        rendered.append((branch_col, len(branch_plain), client, state, stamp, pid_text, tail_badge))

    w_branch = max(r[1] for r in rendered)
    w_client = max(len(r[2]) for r in rendered)
    w_pid = max(len(r[5]) for r in rendered)
    for branch_col, branch_len, client, state, stamp, pid_text, tail_badge in rendered:
        state_col = _ansi(f"{state:<6}", "32" if state == "alive" else "2", color)
        client_col = _ansi(f"{client:<{w_client}}", "0" if client != "-" else "2", color)
        pid_col = _ansi(f"{pid_text:<{w_pid}}", "2", color)
        suffix = f"  {tail_badge}" if tail_badge else ""
        print(f"{_pad(branch_col, branch_len, w_branch)}  {client_col}  {state_col}  {stamp:<19}  {pid_col}{suffix}")

    if count == 1:
        hint = f"Tip: run `/acpw:sync {canonical}` in another ACP client (e.g. Zed/Toad) to share this session."
        print(f"\n  {_ansi(hint, '2', color)}")
    return 0


def _sessions(db: Path, *, show_all: bool = False, session_id: str | None = None) -> int:
    color = _use_color()
    with Store(db) as store:
        if session_id is not None:
            return _status_detail(store, session_id, color=color)
        rows = store.activity()
        if not rows:
            print(f"no active sessions in {db}")
            print("sessions appear here once a client connects through `acpw acp`")
            return 0
        non_empty = store.non_empty_vsids()
        items: list[tuple[str, int, str, str, str, int, str, str, str]] = []
        for vsid, backend, pid, ts, title in rows:
            endpoints = store.session_endpoints(vsid)
            sess_col, sess_len = _format_session_ids_cell(vsid, endpoints, color=color)
            model = store.last_model(vsid, backend) or "-"
            is_alive = any(_alive(ep.pid) for ep in endpoints if ep.pid > 0) or _alive(pid)
            state_col, state_len = _format_state_cell(is_alive, vsid not in non_empty, color=color)
            latest_ts = max([ts, *(ep.ts for ep in endpoints)])
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(latest_ts))
            cwd = (store.get_cwd(vsid) or "-") if show_all else ""
            label = _preview(title or store.first_user_text(vsid) or "-")
            items.append((sess_col, sess_len, backend, model, state_col, state_len, stamp, cwd, label))
        w_sess = max(len("session"), *(r[1] for r in items))
        w_back = max(len("backend"), *(len(r[2]) for r in items))
        w_model = max(len("model"), *(len(r[3]) for r in items))
        w_state = max(len("state"), *(r[5] for r in items))
        w_cwd = max(len("cwd"), *(len(r[7]) for r in items)) if show_all else 0
        cwd_hdr = f"  {'cwd':<{w_cwd}}" if show_all else ""
        print(
            f"{'session':<{w_sess}}  {'backend':<{w_back}}  {'model':<{w_model}}  "
            f"{'state':<{w_state}}  {'last seen':<19}{cwd_hdr}  title"
        )
        for sess_col, sess_len, backend, model, state_col, state_len, stamp, cwd, label in items:
            cwd_col = f"  {cwd:<{w_cwd}}" if show_all else ""
            print(
                f"{_pad(sess_col, sess_len, w_sess)}  {backend:<{w_back}}  {model:<{w_model}}  "
                f"{_pad(state_col, state_len, w_state)}  {stamp:<19}{cwd_col}  {label}"
            )
    return 0


def _status_overview(
    home: str | None,
    db: Path,
    *,
    session_id: str | None = None,
    snapshot: dict[int, _ProcInfo] | None = None,
    snapshot_fn: Callable[[], dict[int, _ProcInfo]] | None = None,
    alive_fn: Callable[..., bool] | None = None,
) -> int:
    if session_id is not None:
        return _sessions(db, show_all=False, session_id=session_id)

    is_alive_pid = alive_fn if alive_fn is not None else _alive

    color = _use_color()
    db_exists, total_bytes, db_bytes, wal_bytes = _db_disk_usage(db)
    cfg = config_path()
    backends = load_backends(cfg)

    total_sessions = 0
    alive_sessions = 0
    empty_sessions = 0
    total_msgs = 0
    backend_counts: Counter[str] = Counter()
    db_pid_sessions: dict[int, list[str]] = {}

    if db_exists:
        with Store(db) as store:
            rows = store.activity()
            non_empty = store.non_empty_vsids()
            total_msgs = store.total_messages()
            for vsid, backend, pid, _ts, _title in rows:
                total_sessions += 1
                backend_counts[backend] += 1
                if vsid not in non_empty:
                    empty_sessions += 1
                endpoints = store.session_endpoints(vsid)
                live_by_pid: dict[int, list[str]] = {}
                for ep in endpoints:
                    if ep.pid > 0 and is_alive_pid(ep.pid):
                        ep_bucket = live_by_pid.setdefault(ep.pid, [])
                        if ep.vsid not in ep_bucket:
                            ep_bucket.append(ep.vsid)
                if pid > 0 and is_alive_pid(pid) and pid not in live_by_pid:
                    fallback_id = endpoints[0].vsid if endpoints else vsid
                    live_by_pid[pid] = [fallback_id]
                if live_by_pid:
                    alive_sessions += 1
                    for lp, ep_ids in live_by_pid.items():
                        bucket = db_pid_sessions.setdefault(lp, [])
                        for eid in ep_ids:
                            if eid not in bucket:
                                bucket.append(eid)

    print(_ansi(f"ACPW {__version__}", "1", color))
    if db_exists:
        size_str = _fmt_bytes(total_bytes)
        if wal_bytes > 0:
            size_detail = f"({size_str}: db {_fmt_bytes(db_bytes)}, wal {_fmt_bytes(wal_bytes)})"
        else:
            size_detail = f"({size_str})"
    else:
        size_detail = "(not created yet)"
    print(f"  {'db':<8}  {_shorten_home(db)}  {_ansi(size_detail, '2', color)}")

    if backends:
        be_names = ", ".join(b.name for b in backends)
        be_info = f"({len(backends)} configured: {be_names})"
    else:
        be_info = "(none configured)"
    print(f"  {'config':<8}  {_shorten_home(cfg)}  {_ansi(be_info, '2', color)}")

    print()
    exited_sessions = total_sessions - alive_sessions
    if total_sessions == 0:
        summary = "0 total"
    else:
        parts = [f"{alive_sessions} alive", f"{exited_sessions} exited"]
        if empty_sessions:
            parts.append(f"{empty_sessions} empty")
        if total_msgs:
            parts.append(f"{total_msgs} msgs")
        summary = f"{total_sessions} total  ({_ansi(' · '.join(parts), '2', color)})"
    print(f"{_ansi('Sessions', '1', color)}  {summary}")
    if backend_counts:
        ranked = backend_counts.most_common()
        max_cnt = ranked[0][1]
        w_be = max(len(name) for name, _ in ranked)
        w_cnt = max(len(str(cnt)) for _, cnt in ranked)
        for name, cnt in ranked:
            bar_col, _ = _bar(cnt, max_cnt, width=12, code="36", color=color)
            pct = round(cnt / total_sessions * 100)
            print(f"  {name:<{w_be}}  {bar_col}  {cnt:>{w_cnt}}  {_ansi(f'({pct}%)', '2', color)}")

    print()
    proc_map = (snapshot_fn() if snapshot_fn is not None else _read_proc_snapshot()) if snapshot is None else snapshot
    target_home = str((Path(home) if home else default_home()).expanduser().resolve())
    my_pid = os.getpid()

    root_pids: list[int] = []
    seen_roots: set[int] = set()
    for pid in db_pid_sessions:
        if pid in proc_map:
            root_pids.append(pid)
            seen_roots.add(pid)
    for pid, info in proc_map.items():
        if pid == my_pid or pid in seen_roots:
            continue
        if not _is_acpw_proxy_argv(info.argv):
            continue
        p_home = _argv_home(info.argv)
        if home is not None:
            if p_home != target_home:
                continue
        elif p_home is not None and p_home != target_home:
            continue
        root_pids.append(pid)
        seen_roots.add(pid)

    children_by_ppid: dict[int, list[int]] = {}
    for pid, info in proc_map.items():
        if info.ppid > 0 and pid != info.ppid:
            children_by_ppid.setdefault(info.ppid, []).append(pid)

    def walk_tree(
        pid: int,
        line_prefix: str,
        connector: str,
        child_base: str,
        is_root: bool,
        out_rows: list[tuple[str, str, _ProcInfo, bool]],
        visited: set[int],
    ) -> None:
        if pid in visited or pid not in proc_map:
            return
        visited.add(pid)
        out_rows.append((line_prefix, connector, proc_map[pid], is_root))
        kids = [k for k in children_by_ppid.get(pid, []) if k != my_pid and k not in seen_roots and k not in visited]
        kids.sort(key=lambda k: (-proc_map[k].rss_bytes, k))
        for i, kid in enumerate(kids):
            is_last = i == len(kids) - 1
            conn = "└─ " if is_last else "├─ "
            next_base = child_base + ("   " if is_last else "│  ")
            walk_tree(kid, child_base, conn, next_base, False, out_rows, visited)

    tree_groups: list[tuple[int, int, list[tuple[str, str, _ProcInfo, bool]]]] = []
    for rpid in root_pids:
        rinfo = proc_map[rpid]
        rows_for_root: list[tuple[str, str, _ProcInfo, bool]] = []
        walk_tree(rpid, "  ", "", "    ", True, rows_for_root, set())
        group_rss = sum(item[2].rss_bytes for item in rows_for_root)
        tree_groups.append((group_rss, rinfo.pid, rows_for_root))

    tree_groups.sort(key=lambda g: (-g[0], g[1]))
    flat_rows = [row for _, _, group in tree_groups for row in group]

    if not flat_rows:
        print(f"{_ansi('Processes', '1', color)}  {_ansi('none running', '2', color)}")
    else:
        total_rss = sum(r[2].rss_bytes for r in flat_rows)
        n_roots = len(tree_groups)
        n_spawned = len(flat_rows) - n_roots
        proc_meta = f"{n_roots} acpw · {n_spawned} spawned · {_fmt_bytes(total_rss)} RSS"
        print(f"{_ansi('Processes', '1', color)}  {_ansi(proc_meta, '2', color)}")

        max_rss = max((r[2].rss_bytes for r in flat_rows), default=0)
        rendered: list[tuple[str, int, str, str, str, str, str]] = []
        for prefix, connector, info, is_root in flat_rows:
            cmd_label = _short_cmd(info.argv)
            if is_root:
                bullet = _ansi("●", "1;36", color)
                label_plain = f"{prefix}● {cmd_label}"
                label_col = f"{prefix}{bullet} {_ansi(cmd_label, '1', color)}"
            else:
                label_plain = f"{prefix}{connector}{cmd_label}"
                label_col = f"{_ansi(prefix + connector, '2', color)}{cmd_label}"
            rss_text = _fmt_bytes(info.rss_bytes) if info.rss_bytes > 0 else "-"
            bar_col, _ = _bar(
                info.rss_bytes,
                max_rss,
                width=12,
                code=_rss_bar_color(info.rss_bytes, is_root=is_root),
                color=color,
            )
            dur_text = _fmt_duration(info.elapsed_sec)
            pid_text = f"pid {info.pid}"
            sess_ids = db_pid_sessions.get(info.pid, []) if is_root else []
            if len(sess_ids) > 3:
                sess_text = f"({', '.join(sess_ids[:3])}, +{len(sess_ids) - 3})"
            elif sess_ids:
                sess_text = f"({', '.join(sess_ids)})"
            else:
                sess_text = ""
            rendered.append((label_col, len(label_plain), rss_text, bar_col, dur_text, pid_text, sess_text))

        w_lbl = max(r[1] for r in rendered)
        w_rss = max(len(r[2]) for r in rendered)
        w_dur = max(len(r[4]) for r in rendered)
        w_pid = max(len(r[5]) for r in rendered)
        for label_col, label_len, rss_text, bar_col, dur_text, pid_text, sess_text in rendered:
            rss_col = f"{rss_text:>{w_rss}}"
            dur_col = _ansi(f"{dur_text:>{w_dur}}", "2", color)
            pid_col = _ansi(f"{pid_text:<{w_pid}}", "2", color)
            tail = f"  {_ansi(sess_text, '36', color)}" if sess_text else ""
            print(f"{_pad(label_col, label_len, w_lbl)}  {rss_col}  {bar_col}  {dur_col}  {pid_col}{tail}")

    print()
    tip = "Tip: `acpw sessions` (or `acpw ls`) lists sessions; `acpw sessions <id>` shows the ID tree."
    print(_ansi(tip, "2", color))
    return 0
