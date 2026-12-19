from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any, cast

from acp import run_agent
from acp.interfaces import Agent

from acpw import __version__
from acpw.cli_backend import _backend, _check, _usage
from acpw.cli_export import _clean, _export
from acpw.cli_status import _alive, _ProcInfo, _read_proc_snapshot, _sessions, _status_overview
from acpw.config import Backend, config_path, load_backends
from acpw.export import detect_current_session
from acpw.log import log
from acpw.proxy import ProxyAgent
from acpw.store import Store, default_home

__all__ = [
    "ProxyAgent",
    "_ProcInfo",
    "_alive",
    "_http_agent_factory",
    "_read_append_system_prompt",
    "_read_proc_snapshot",
    "detect_current_session",
    "main",
]

MAIN_EXAMPLES = """\
examples:
  acpw backend add                           # interactive wizard to add/edit a backend
  acpw backend add opencode -c "opencode acp"
  acpw check                                 # verify configured backends speak ACP
  acpw usage                                 # query quota/usage for configured backends
  acpw acp                                   # run the proxy over stdio
  acpw http --port 8000                      # or over Streamable HTTP
  acpw status                                # runtime overview (processes, memory, db)
  acpw sessions                              # list sessions (alias: acpw ls)
  acpw export                                # export current session (or latest in cwd)
  acpw clean                                 # delete empty exited sessions
  acpw clean -d 30                           # delete exited sessions older than 30 days
"""

BACKEND_EXAMPLES = """\
examples:
  acpw backend add                           # interactive wizard (TTY, checks before saving)
  acpw backend add opencode -c "opencode acp"
  acpw backend add qoder -c "qoder --acp"
  acpw backend add agy -c "agy acp" -x 7890 -u "agy usage"
  acpw backend list
  acpw backend remove qoder
"""

ADD_EXAMPLES = """\
examples:
  acpw backend add                           # interactive wizard (add or edit, checks before saving)
  acpw backend add opencode -c "opencode acp"
  acpw backend add qoder -c "qoder --acp"
  acpw backend add agy -c "agy acp" -x http://127.0.0.1:7890
                                             # set HTTP/SOCKS proxy just for this backend
                                             # (shorthand like `-x 7890` also works)
  acpw backend add agy -c "agy acp" -x 7890 -u "agy usage"
                                             # also configure a quota/usage shell command (sh -c)
                                             # (inherits this backend's proxy and env)
  acpw backend add opencode -c "opencode acp" -e DEBUG=1
                                             # set extra env vars (repeatable)
"""

USAGE_EXAMPLES = """\
examples:
  acpw usage                                 # query all backends with a usage command
  acpw usage agy                             # query one backend (uses its proxy/env)
"""

CHECK_EXAMPLES = """\
examples:
  acpw check                                 # check all configured backends
  acpw check agy                             # check one configured backend
  acpw check --cwd /repo qoder               # probe in a specific working directory
"""

EXPORT_EXAMPLES = """\
examples:
  acpw export
      # export the active acpw session; outside acpw, the latest session in cwd
  acpw export acpw-24
      # export one session (ID or alias)
  acpw export --user-only
      # export only user prompts, numbered #n with local timestamps
  acpw export --assistant-chars 400
      # keep user prompts intact, truncate each assistant reply to 400 chars
  acpw export --since today --until tomorrow --user-only
      # today's user prompts in the current project (local time, until exclusive)
  acpw export --all --since today --until tomorrow --json
      # today's messages across every project, as machine-readable JSON
  acpw export --all --cwd /repo --since 2026-12-01 --until 2026-12-08
      # narrow --all to one project and an absolute date range
  acpw export --all --days 7 --assistant-chars 300 -o weekly.md
      # rolling 7-day window, with assistant context
  acpw export acpw-24 --json -o chat.json
      # export one session to a file

time formats for --since / --until:
  today | yesterday | tomorrow | now
  YYYY-MM-DD                      # local midnight
  YYYY-MM-DD HH:MM[:SS]           # local time
  ISO 8601, e.g. 2026-12-11T09:30:00+08:00

notes:
  --since/--until use the local timezone and form a half-open range [since, until).
  Use --until tomorrow to include all of today.
  --days is a rolling window and cannot be combined with --since/--until.
  --all scans every project; add --cwd DIR to narrow it.
  --json always emits a stable schema (schema_version, generated_at, range,
  sessions) and exits 0 with an empty sessions list when nothing matches.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="acpw",
        description="ACP session-keeping proxy",
        epilog=MAIN_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"acpw {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    acp = sub.add_parser("acp", help="run as an ACP agent over stdio, proxying to a backend")
    acp.add_argument("--backend", default=None, help="backend for this run (default: last used)")
    acp.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")
    acp.add_argument(
        "--append-system-prompt-file",
        default=None,
        metavar="PATH",
        help="read PATH and append it to every backend session's system prompt (client tools such as Orca pass this)",
    )

    http = sub.add_parser("http", help="serve as an ACP agent over Streamable HTTP")
    http.add_argument("--host", default="127.0.0.1")
    http.add_argument("--port", type=int, default=8000)
    http.add_argument("--backend", default=None, help="backend for this run (default: last used)")
    http.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")

    be = sub.add_parser(
        "backend",
        help="manage backend configuration",
        epilog=BACKEND_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    bsub = be.add_subparsers(dest="action", required=True)
    bsub.add_parser("list", help="list backends")
    badd = bsub.add_parser(
        "add",
        help="add or update a backend",
        epilog=ADD_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    badd.add_argument(
        "name",
        nargs="?",
        default=None,
        help="backend name (omit all arguments in a TTY for the interactive wizard)",
    )
    badd.add_argument(
        "-c",
        "--cmd",
        default=None,
        metavar="CMD",
        help="launch command string (required in non-interactive mode, e.g. 'agy acp')",
    )
    badd.add_argument(
        "-x",
        "--proxy",
        default=None,
        metavar="URL",
        help="HTTP/SOCKS proxy URL for this backend (e.g. http://127.0.0.1:7890 or 7890)",
    )
    badd.add_argument(
        "-e",
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="extra environment variable for this backend (repeatable)",
    )
    badd.add_argument(
        "-u",
        "--usage",
        default=None,
        metavar="CMD",
        help="optional shell command to query quota/usage (executed via sh -c, e.g. 'agy usage')",
    )
    brm = bsub.add_parser("remove", help="remove a backend")
    brm.add_argument("name")

    sessions = sub.add_parser(
        "sessions",
        aliases=["ls"],
        help="list sessions or inspect one session (alias: ls)",
    )
    sessions.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="optional session ID (canonical or alias) to inspect its linked ID tree",
    )
    sessions.add_argument("-a", "--all", action="store_true", help="include working directory (cwd)")
    sessions.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")

    status = sub.add_parser("status", help="show runtime overview (processes, memory, sessions, db)")
    status.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="optional session ID to inspect (shortcut for `acpw sessions <id>`)",
    )
    status.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")

    clean = sub.add_parser(
        "clean",
        help="delete empty exited sessions, or exited sessions older than N days (-d)",
    )
    clean.add_argument(
        "-d",
        "--days",
        type=int,
        default=None,
        help="delete exited sessions inactive for more than N days (instead of empty sessions)",
    )
    clean.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")

    check = sub.add_parser(
        "check",
        help="check whether configured backends can serve as ACP agents",
        epilog=CHECK_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument(
        "backend",
        nargs="?",
        default=None,
        help="backend name (default: all configured backends)",
    )
    check.add_argument("--cwd", default=".", help="working directory for the probe session (default: current dir)")

    usage = sub.add_parser(
        "usage",
        help="query quota/usage for configured backends",
        epilog=USAGE_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    usage.add_argument(
        "backend",
        nargs="?",
        default=None,
        help="backend name (default: all backends with a usage command configured)",
    )

    export = sub.add_parser(
        "export",
        help="export session history from acpw.db",
        description="Export session history as Markdown or stable JSON.",
        epilog=EXPORT_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    export.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="session ID or alias (default: current active acpw session, or latest session in --cwd)",
    )
    export.add_argument(
        "--cwd",
        metavar="DIR",
        default=None,
        help=(
            "only include sessions from DIR (default: current directory for a single session; "
            "with --all, no cwd filter unless this option is given)"
        ),
    )
    export.add_argument(
        "--all",
        action="store_true",
        help="export all non-empty sessions across every project (use --cwd to narrow)",
    )
    export.add_argument(
        "--user-only",
        action="store_true",
        help="export only user messages (numbered #n with local timestamps)",
    )
    export.add_argument(
        "--assistant-chars",
        type=int,
        default=None,
        metavar="N",
        help="truncate each assistant reply to N characters (default: no truncation)",
    )
    export.add_argument(
        "--since",
        "--after",
        dest="since",
        metavar="WHEN",
        default=None,
        help=(
            "include messages at or after WHEN, in local time: today, yesterday, tomorrow, now, "
            "YYYY-MM-DD, 'YYYY-MM-DD HH:MM[:SS]', or ISO 8601"
        ),
    )
    export.add_argument(
        "--until",
        "--before",
        dest="until",
        metavar="WHEN",
        default=None,
        help=(
            "exclude messages at or after WHEN (half-open range); same formats as --since; "
            "use --until tomorrow to include all of today"
        ),
    )
    export.add_argument(
        "--days",
        type=int,
        default=None,
        metavar="N",
        help="only include messages from the last N days (rolling; cannot combine with --since/--until)",
    )
    export.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "output stable JSON with schema_version, generated_at, range and sessions; "
            "emits an empty sessions list (exit 0) when nothing matches"
        ),
    )
    export.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="FILE",
        help="write exported output to FILE instead of stdout",
    )
    export.add_argument("--home", default=None, help="data directory (default: $ACPW_HOME or XDG)")

    args, unknown = parser.parse_known_args(argv)
    if unknown:
        # 客户端（如 Orca）可能追加我们尚未支持的启动参数：忽略而不是让进程起不来
        sys.stderr.write(f"[acpw] ignoring unknown arguments: {' '.join(unknown)}\n")
    if args.command == "acp":
        return _acp(args.backend, args.home, args.append_system_prompt_file)
    if args.command == "http":
        return _http(args)
    if args.command == "backend":
        return _backend(args, _db_path(None))
    if args.command == "check":
        return _check(args)
    if args.command == "usage":
        return _usage(args)
    if args.command == "export":
        return _export(args, _db_path(args.home), detect_fn=detect_current_session)
    if args.command == "clean":
        return _clean(args, _db_path(args.home))
    if args.command in ("sessions", "ls"):
        return _sessions(_db_path(args.home), show_all=args.all, session_id=args.session_id)
    return _status_overview(
        args.home,
        _db_path(args.home),
        session_id=args.session_id,
        snapshot_fn=_read_proc_snapshot,
        alive_fn=_alive,
    )


def _db_path(home: str | None) -> Path:
    return (Path(home) if home else default_home()) / "acpw.db"


def _read_append_system_prompt(path: str | None) -> str | None:
    """读取客户端（如 Orca）通过 `--append-system-prompt-file` 传入的指令；读不到只告警，不阻止启动。"""
    if not path:
        return None
    try:
        text = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError as exc:
        sys.stderr.write(f"[acpw] cannot read --append-system-prompt-file {path}: {exc}\n")
        return None
    return text or None


def _acp(explicit: str | None, home: str | None, append_system_prompt_file: str | None = None) -> int:
    if os.environ.get("ACPW_DEBUG"):
        logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)
    store = Store(_db_path(home))
    backends = load_backends(config_path())
    backend = _pick_backend(backends, explicit, store.get_setting("last_backend"))
    store.set_setting("last_backend", backend.name)
    append_system_prompt = _read_append_system_prompt(append_system_prompt_file)
    log(f"acp start: backend {backend.name}: {' '.join(backend.cmd)}")
    agent = ProxyAgent(
        backends,
        store,
        backend_name=backend.name,
        unstable=True,
        explicit_backend=explicit is not None,
        append_system_prompt=append_system_prompt,
        config_loader=lambda: load_backends(config_path()),
    )

    async def run() -> None:
        try:
            await run_agent(cast(Agent, agent), use_unstable_protocol=True)
        finally:
            await agent.shutdown()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        sys.stderr.write(f"[acpw] fatal: {exc!r}\n")
        return 1
    return 0


def _http_agent_factory(
    backends: list[Backend],
    db_path: Path,
    backend_name: str,
    active: set[ProxyAgent],
    *,
    explicit_backend: bool = False,
) -> Any:
    """为每个 HTTP/WebSocket 连接创建独立 ProxyAgent，并把连接关闭绑定到 agent.shutdown() 防止泄漏。"""

    def factory(conn: Any) -> Agent:
        agent = ProxyAgent(
            backends,
            Store(db_path),
            backend_name=backend_name,
            explicit_backend=explicit_backend,
            config_loader=lambda: load_backends(config_path()),
        )
        active.add(agent)
        orig_close = conn.close

        async def close_and_shutdown() -> None:
            try:
                await orig_close()
            finally:
                active.discard(agent)
                try:
                    await agent.shutdown()
                except Exception as exc:
                    log(f"http connection shutdown failed: {exc!r}")

        conn.close = close_and_shutdown
        return cast(Agent, agent)

    return factory


def _http(args: argparse.Namespace) -> int:
    import uvicorn
    from acp.http.asgi import create_asgi_app

    if os.environ.get("ACPW_DEBUG"):
        logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)
    db = _db_path(args.home)
    with Store(db) as meta:
        backends = load_backends(config_path())
        backend = _pick_backend(backends, args.backend, meta.get_setting("last_backend"))
        meta.set_setting("last_backend", backend.name)
    log(f"http start: backend {backend.name}: {' '.join(backend.cmd)} on {args.host}:{args.port}")

    active: set[ProxyAgent] = set()
    app = create_asgi_app(
        _http_agent_factory(backends, db, backend.name, active, explicit_backend=args.backend is not None)
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except KeyboardInterrupt:
        return 130
    finally:
        for agent in list(active):
            active.discard(agent)
            try:
                asyncio.run(agent.shutdown())
            except Exception as exc:  # 关闭阶段尽力而为，不让残留进程阻塞退出
                log(f"shutdown failed: {exc!r}")
    return 0


def _pick_backend(backends: list[Backend], explicit: str | None, last: str | None) -> Backend:
    if not backends:
        raise SystemExit("no backends configured. Run: acpw backend add")
    names = [b.name for b in backends]
    want = explicit or last
    if want:
        for b in backends:
            if b.name == want:
                return b
        if explicit:
            raise SystemExit(f"unknown backend {explicit}. Available: {', '.join(names)}")
    return backends[0]

