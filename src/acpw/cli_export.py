from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from acpw.cli_status import _alive
from acpw.export import ExportMeta, format_export, format_range_label, local_timezone_label
from acpw.store import ExportSession, Store


def _clean(args: argparse.Namespace, db: Path) -> int:
    days: int | None = args.days
    if days is not None and days < 0:
        raise SystemExit("-d/--days must be >= 0")
    with Store(db) as store:
        cutoff = (time.time() - days * 86400) if days is not None else None
        gone: list[str] = []
        for vsid, pid, ts, is_empty in store.clean_candidates():
            endpoints = store.session_endpoints(vsid)
            alias_ts = [ep.ts for ep in endpoints if ep.vsid != vsid]
            latest_ts = max([ts, *alias_ts])
            is_alive = any(_alive(ep.pid) for ep in endpoints if ep.pid > 0) or _alive(pid)
            if is_alive:
                continue
            if cutoff is None:
                if is_empty:
                    gone.append(vsid)
            elif latest_ts < cutoff:
                gone.append(vsid)
        if gone:
            store.purge(gone)
            note = "" if store.vacuum() else " (vacuum skipped: database busy)"
            if days is None:
                print(f"removed {len(gone)} empty exited session(s){note}")
            else:
                print(f"removed {len(gone)} exited session(s) inactive for more than {days} day(s){note}")
        else:
            if days is None:
                print("nothing to clean: no empty exited sessions")
            else:
                print(f"nothing to clean: no exited sessions older than {days} day(s)")
    return 0


def _parse_when(raw: str, *, option: str) -> float:
    """解析 --since/--until 的本地时间；支持相对日、日期、日期时间与 ISO 8601。"""
    value = raw.strip()
    if not value:
        raise ValueError(f"{option} must not be empty")
    now = datetime.now()
    midnight = datetime(now.year, now.month, now.day)
    lowered = value.lower()
    if lowered == "now":
        return time.time()
    if lowered == "today":
        return midnight.timestamp()
    if lowered == "yesterday":
        return (midnight - timedelta(days=1)).timestamp()
    if lowered == "tomorrow":
        return (midnight + timedelta(days=1)).timestamp()
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"invalid {option} value: {raw!r} "
            "(use today, yesterday, tomorrow, now, YYYY-MM-DD, 'YYYY-MM-DD HH:MM', or ISO 8601)"
        ) from exc
    return parsed.timestamp()


def _export_meta(since: float | None, until: float | None, days: int | None) -> ExportMeta:
    if days is not None:
        label = f"last {days} day(s)" if days > 0 else "all messages"
    else:
        label = format_range_label(since, until)
    return ExportMeta(
        since=since,
        until=until,
        timezone=local_timezone_label(),
        label=label,
        generated_at=time.time(),
    )


def _emit_export(exported: list[ExportSession], args: argparse.Namespace, meta: ExportMeta) -> int:
    rendered = format_export(
        exported,
        user_only=args.user_only,
        as_json=args.as_json,
        assistant_chars=args.assistant_chars,
        meta=meta,
    )
    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        total = sum(len(s.messages) for s in exported)
        kind = "prompt(s)" if args.user_only else "message(s)"
        print(f"exported {len(exported)} session(s) ({total} {kind}) -> {out_path}")
    else:
        sys.stdout.write(rendered)
    return 0


def _export(
    args: argparse.Namespace,
    db: Path,
    *,
    detect_fn: Callable[..., str | None],
) -> int:
    if args.session_id and args.all:
        sys.stderr.write("acpw: cannot combine SESSION_ID with --all\n")
        return 2
    if args.days is not None and (args.since is not None or args.until is not None):
        sys.stderr.write("acpw: cannot combine --days with --since/--until\n")
        return 2
    if args.days is not None and args.days < 0:
        sys.stderr.write("acpw: --days must be a non-negative integer\n")
        return 2
    if args.assistant_chars is not None and args.assistant_chars <= 0:
        sys.stderr.write("acpw: --assistant-chars must be a positive integer\n")
        return 2
    if args.assistant_chars is not None and args.user_only:
        sys.stderr.write("acpw: cannot combine --user-only with --assistant-chars\n")
        return 2

    since_ts: float | None = None
    until_ts: float | None = None
    if args.since is not None:
        try:
            since_ts = _parse_when(args.since, option="--since")
        except ValueError as exc:
            sys.stderr.write(f"acpw: {exc}\n")
            return 2
    if args.until is not None:
        try:
            until_ts = _parse_when(args.until, option="--until")
        except ValueError as exc:
            sys.stderr.write(f"acpw: {exc}\n")
            return 2
    if since_ts is None and args.days is not None and args.days > 0:
        since_ts = time.time() - args.days * 86400.0
    if since_ts is not None and until_ts is not None and since_ts >= until_ts:
        sys.stderr.write("acpw: --since must be earlier than --until\n")
        return 2

    if not db.exists():
        sys.stderr.write("acpw: no sessions yet\n")
        return 1

    default_cwd = str(Path(".").resolve())
    scope_cwd = str(Path(args.cwd).expanduser().resolve()) if args.cwd is not None else None
    meta = _export_meta(since_ts, until_ts, args.days)

    with Store(db) as store:
        vsids: list[str]
        if args.session_id:
            matched = store.find_vsid_ci(args.session_id)
            if matched is None:
                sys.stderr.write(f"acpw: unknown session: {args.session_id}\n")
                return 1
            vsids = [matched]
        elif args.all:
            vsids = store.list_sessions_for_cwd(scope_cwd, include_empty=False)
            if not vsids and not args.as_json:
                where = scope_cwd if scope_cwd is not None else "any project"
                sys.stderr.write(f"acpw: no sessions with messages found for {where}\n")
                return 1
        else:
            active_cwd = scope_cwd if scope_cwd is not None else default_cwd
            detected = detect_fn(store, cwd=default_cwd) if args.cwd is None else None
            if detected is not None:
                vsids = [detected]
            else:
                cwd_vsids = store.list_sessions_for_cwd(active_cwd, include_empty=False)
                if not cwd_vsids:
                    sys.stderr.write(f"acpw: no sessions with messages found for {active_cwd}\n")
                    return 1
                vsids = [cwd_vsids[0]]

        exported: list[ExportSession] = []
        for vsid in vsids:
            item = store.export_session(vsid, user_only=args.user_only, since_ts=since_ts, until_ts=until_ts)
            if item is not None and item.messages:
                exported.append(item)

        if args.all:
            exported.sort(key=lambda s: (s.created_at, s.vsid))

        if not exported:
            if args.as_json:
                return _emit_export([], args, meta)
            if since_ts is not None or until_ts is not None:
                label = meta.label or "the requested range"
                sys.stderr.write(f"acpw: no messages found in {label}\n")
            elif args.days:
                sys.stderr.write(f"acpw: no messages found in the last {args.days} day(s)\n")
            else:
                sys.stderr.write("acpw: no messages to export\n")
            return 1

    return _emit_export(exported, args, meta)
