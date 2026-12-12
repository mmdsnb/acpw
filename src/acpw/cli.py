from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from acp import run_agent
from acp.interfaces import Agent

from acpw import __version__
from acpw.check import check_command
from acpw.config import (
    Backend,
    build_backend_env,
    config_path,
    load_backends,
    normalize_proxy,
    parse_env_item,
    save_backends,
)
from acpw.export import (
    ExportMeta,
    detect_current_session,
    format_export,
    format_range_label,
    local_timezone_label,
)
from acpw.log import log
from acpw.proxy import ProxyAgent
from acpw.store import ExportSession, SessionEndpoint, Store, default_home
from acpw.usage import UsageResult, run_usage_command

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
        return _backend(args)
    if args.command == "check":
        return _check(args)
    if args.command == "usage":
        return _usage(args)
    if args.command == "export":
        return _export(args)
    if args.command == "clean":
        return _clean(args)
    if args.command in ("sessions", "ls"):
        return _sessions(args.home, show_all=args.all, session_id=args.session_id)
    return _status_overview(args.home, session_id=args.session_id)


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
        agent = ProxyAgent(backends, Store(db_path), backend_name=backend_name, explicit_backend=explicit_backend)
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


def _parse_launch_cmd(raw: str) -> list[str]:
    try:
        cmd = shlex.split(raw)
    except ValueError as exc:
        raise SystemExit(f"invalid launch command: {exc}") from exc
    if not cmd:
        raise SystemExit("backend launch command is empty")
    return cmd


def _parse_proxy(raw: str | None) -> str | None:
    if raw is None:
        return None
    try:
        return normalize_proxy(raw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _parse_env_list(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        try:
            key, val = parse_env_item(item)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        parsed[key] = val
    return parsed


def _backend_add_interactive(backends: list[Backend]) -> Backend | None:
    """TTY 无参运行 `acpw backend add` 时的交互向导；输入已有后端名时带出旧值，并在保存前自动探活。"""
    if backends:
        print(f"Configured backends: {', '.join(b.name for b in backends)}")
    try:
        while True:
            name = input("Backend name (e.g. agy, opencode): ").strip()
            if not name:
                print("  name is required")
                continue
            if "/" in name or any(ch.isspace() for ch in name):
                print('  name must not contain "/" or whitespace')
                continue
            break

        draft = next((b for b in backends if b.name == name), None)
        if draft is not None:
            print(f"Updating existing backend '{name}' (Enter keeps current, '-' clears optional fields).")

        while True:
            cmd_default = shlex.join(draft.cmd) if draft is not None else ""
            while True:
                prompt = f"Launch command [{cmd_default}]: " if cmd_default else "Launch command (e.g. agy acp): "
                raw_cmd = input(prompt).strip()
                if not raw_cmd:
                    if draft is not None:
                        cmd = list(draft.cmd)
                        break
                    print("  launch command is required")
                    continue
                try:
                    cmd = shlex.split(raw_cmd)
                except ValueError as exc:
                    print(f"  invalid command syntax: {exc}")
                    continue
                if not cmd:
                    print("  launch command is required")
                    continue
                break

            proxy_default = draft.proxy if draft is not None else None
            while True:
                prompt = (
                    f"Proxy [{proxy_default}]: "
                    if proxy_default
                    else "Proxy (optional, e.g. 7890 or http://127.0.0.1:7890): "
                )
                raw_proxy = input(prompt).strip()
                if not raw_proxy:
                    proxy = proxy_default
                    break
                if raw_proxy == "-":
                    proxy = None
                    break
                try:
                    proxy = normalize_proxy(raw_proxy)
                    break
                except ValueError as exc:
                    print(f"  {exc}")

            env_default = dict(draft.env) if draft is not None else {}
            env_default_str = shlex.join(f"{k}={v}" for k, v in env_default.items()) if env_default else ""
            while True:
                prompt = (
                    f"Extra env [{env_default_str}]: "
                    if env_default_str
                    else "Extra env (optional, KEY=VAL space-separated): "
                )
                raw_env = input(prompt).strip()
                if not raw_env:
                    env = env_default
                    break
                if raw_env == "-":
                    env = {}
                    break
                try:
                    tokens = shlex.split(raw_env)
                    parsed_env: dict[str, str] = {}
                    for token in tokens:
                        key, val = parse_env_item(token)
                        parsed_env[key] = val
                    env = parsed_env
                    break
                except ValueError as exc:
                    print(f"  {exc}")

            usage_default = draft.usage_cmd if draft is not None else None
            prompt = (
                f"Usage command [{usage_default}]: "
                if usage_default
                else "Usage command (optional shell cmd, e.g. agy usage): "
            )
            raw_usage = input(prompt).strip()
            if not raw_usage:
                usage_cmd = usage_default
            elif raw_usage == "-":
                usage_cmd = None
            else:
                usage_cmd = raw_usage

            candidate = Backend(name=name, cmd=cmd, proxy=proxy, env=env, usage_cmd=usage_cmd)
            print(f"Checking {name}...")
            if _check_backend(candidate):
                return candidate

            while True:
                action = input("Check failed. [e]dit / [s]ave anyway / [c]ancel [e]: ").strip().lower()
                if action in ("", "e", "edit"):
                    draft = candidate
                    break
                if action in ("s", "save", "y", "yes"):
                    return candidate
                if action in ("c", "cancel", "n", "no"):
                    print("cancelled")
                    return None
                print("  please enter e, s, or c")
    except (KeyboardInterrupt, EOFError):
        print("\ncancelled")
        return None


def _check_backend(backend: Backend, *, cwd: str = ".", indent: str = "") -> bool:
    """对单个后端执行 ACP 探活并打印检查结果，返回是否可用。"""
    env = build_backend_env(backend)
    report = asyncio.run(check_command(backend.cmd, cwd=cwd, env=env))
    if backend.proxy:
        print(f"{indent}✓ proxy: {backend.proxy}")
    if backend.env:
        print(f"{indent}✓ env: {', '.join(backend.env)}")
    if report.agent:
        print(f"{indent}✓ handshake: {report.agent}, protocol v{report.protocol_version}")
    if report.session_id:
        print(f"{indent}✓ session/new: {report.session_id}")
        if report.has_model_option:
            print(f"{indent}✓ model picker: {report.model_count} models")
        else:
            print(
                f"{indent}- model picker: no category=model option; "
                "model switching unavailable (single backend still works)"
            )
        if report.can_delete:
            print(f"{indent}✓ session/delete: supported (probe session removed)")
        elif report.can_close:
            print(
                f"{indent}- session/delete: unsupported; session/close used "
                "(probe may linger on backend storage; harmless)"
            )
        else:
            print(f"{indent}- session/delete: unsupported (probe session may linger; harmless)")
    if report.ok:
        print(f"{indent}verdict: usable as an ACP backend")
        return True
    print(f"{indent}✗ error: {report.error}")
    if report.kind == "protocol":
        print(f'{indent}  hint: a backend must speak ACP on stdin/stdout, e.g. "opencode acp"')
    elif report.kind == "timeout":
        print(f"{indent}  hint: the command started but never answered the ACP handshake; is it really an ACP agent?")
    print(f"{indent}verdict: not usable as an ACP backend")
    return False


def _check(args: argparse.Namespace) -> int:
    backends = load_backends(config_path())
    if not backends:
        raise SystemExit("no backends configured. Run: acpw backend add")

    if args.backend:
        target = _find_backend_by_name(backends, args.backend)
        if target is None:
            names = ", ".join(b.name for b in backends)
            raise SystemExit(f"unknown backend {args.backend}. Available: {names}")
        return 0 if _check_backend(target, cwd=args.cwd) else 1

    color = _use_color()
    all_ok = True
    for idx, backend in enumerate(backends):
        if idx > 0:
            print()
        header_cmd = _ansi(f"({shlex.join(backend.cmd)})", "2", color)
        print(f"{_ansi('●', '36', color)} {_ansi(backend.name, '1;36', color)}  {header_cmd}")
        if not _check_backend(backend, cwd=args.cwd, indent="  "):
            all_ok = False
    return 0 if all_ok else 1


def _backend(args: argparse.Namespace) -> int:
    path = config_path()
    backends = load_backends(path)
    if args.action == "list":
        db = _db_path(None)
        last = None
        if db.exists():
            with Store(db) as store:
                last = store.get_setting("last_backend")
        if not backends:
            print(f"(empty) config: {path}")
            return 0
        width = max(len(b.name) for b in backends)
        print(f"{'name':<{width}}  command")
        for b in backends:
            mark = "  (last used)" if b.name == last else ""
            print(f"{b.name:<{width}}  {' '.join(b.cmd)}{mark}")
            if b.proxy:
                print(f"{'':<{width}}  proxy: {b.proxy}")
            if b.env:
                pairs = ", ".join(f"{k}={v}" for k, v in b.env.items())
                print(f"{'':<{width}}  env: {pairs}")
            if b.usage_cmd:
                print(f"{'':<{width}}  usage: {b.usage_cmd}")
        return 0
    if args.action == "add":
        no_args = (
            args.name is None
            and args.cmd is None
            and args.proxy is None
            and not args.env
            and args.usage is None
        )
        if no_args and getattr(sys.stdin, "isatty", lambda: False)():
            entry = _backend_add_interactive(backends)
            if entry is None:
                return 130
        else:
            if args.name is None or args.cmd is None:
                raise SystemExit(
                    "usage: acpw backend add NAME -c CMD [-x URL] [-e KEY=VAL] [-u CMD]\n"
                    '       e.g. acpw backend add opencode -c "opencode acp"'
                )
            name = args.name.strip()
            if not name or "/" in name or any(ch.isspace() for ch in name):
                raise SystemExit('backend name must be non-empty and must not contain "/" or whitespace')
            cmd = _parse_launch_cmd(args.cmd)
            proxy = _parse_proxy(args.proxy)
            env = _parse_env_list(args.env)
            usage_cmd = (args.usage.strip() or None) if args.usage is not None else None
            entry = Backend(name, cmd, proxy=proxy, env=env, usage_cmd=usage_cmd)
        for i, b in enumerate(backends):
            if b.name == entry.name:
                backends[i] = entry
                break
        else:
            backends.append(entry)
        save_backends(path, backends)
        notes: list[str] = []
        if entry.proxy:
            notes.append(f"proxy {entry.proxy}")
        if entry.env:
            notes.append(f"env {', '.join(entry.env)}")
        if entry.usage_cmd:
            notes.append(f"usage `{entry.usage_cmd}`")
        suffix = f" ({', '.join(notes)})" if notes else ""
        print(f"saved backend {entry.name} -> {path}{suffix}")
        return 0
    # remove
    kept = [b for b in backends if b.name != args.name]
    if len(kept) == len(backends):
        raise SystemExit(f"no backend named {args.name}")
    save_backends(path, kept)
    print(f"removed backend {args.name}")
    return 0


def _find_backend_by_name(backends: list[Backend], raw: str) -> Backend | None:
    for b in backends:
        if b.name == raw:
            return b
    lower = raw.lower()
    ci = [b for b in backends if b.name.lower() == lower]
    return ci[0] if len(ci) == 1 else None


async def _run_usage_batch(targets: list[Backend]) -> list[UsageResult]:
    return list(await asyncio.gather(*(run_usage_command(b) for b in targets)))


def _usage(args: argparse.Namespace) -> int:
    backends = load_backends(config_path())
    if not backends:
        raise SystemExit("no backends configured. Run: acpw backend add")

    if args.backend:
        target = _find_backend_by_name(backends, args.backend)
        if target is None:
            names = ", ".join(b.name for b in backends)
            raise SystemExit(f"unknown backend {args.backend}. Available: {names}")
        if not target.usage_cmd:
            sys.stderr.write(
                f"backend {target.name} has no usage command configured. "
                "Run 'acpw backend add' (interactive) or pass '-u CMD' to set one.\n"
            )
            return 1
        targets = [target]
    else:
        targets = [b for b in backends if b.usage_cmd]
        if not targets:
            print("no backends have a usage command configured. Run 'acpw backend add' to set one.")
            return 0

    results = asyncio.run(_run_usage_batch(targets))
    color = _use_color()
    by_name = {b.name: b for b in targets}
    all_ok = True
    for idx, res in enumerate(results):
        if idx > 0:
            print()
        cfg = by_name[res.backend]
        dot = _ansi("●", "32" if res.ok else "31", color)
        meta_parts = [res.cmd]
        if cfg.proxy:
            meta_parts.append(f"via {cfg.proxy}")
        meta = _ansi(f"({' · '.join(meta_parts)})", "2", color)
        print(f"{dot} {_ansi(res.backend, '1;36', color)}  {meta}")
        if res.ok:
            if res.output:
                for line in res.output.splitlines():
                    print(f"  {line}")
            else:
                print(_ansi("  (no output)", "2", color))
        else:
            all_ok = False
            err_text = res.error or "command failed"
            for line in err_text.splitlines():
                print(f"  {_ansi('✗', '31', color)} {line}")
    return 0 if all_ok else 1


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

    # 展开树节点以便对齐各列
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


def _format_state_cell(is_alive: bool, is_empty: bool, *, color: bool) -> tuple[str, int]:
    """格式化 sessions 列表中的 state 列：空会话追加 [empty] 标识。"""
    base = "alive" if is_alive else "exited"
    plain = f"{base}[empty]" if is_empty else base
    colored = _ansi(base, "32" if is_alive else "2", color)
    if is_empty:
        colored += _ansi("[empty]", "33", color)
    return colored, len(plain)


def _sessions(home: str | None, *, show_all: bool = False, session_id: str | None = None) -> int:
    db = _db_path(home)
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


@dataclass(frozen=True)
class _ProcInfo:
    pid: int
    ppid: int
    rss_bytes: int
    elapsed_sec: float | None
    argv: list[str]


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

    # 非 Linux（如 macOS）退化调用一次 ps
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


def _rss_bar_color(rss_bytes: int, *, is_root: bool) -> str:
    if is_root:
        return "36"
    mb = rss_bytes / (1024 * 1024)
    if mb >= 600:
        return "31"
    if mb >= 300:
        return "33"
    return "32"


def _status_overview(
    home: str | None,
    *,
    session_id: str | None = None,
    snapshot: dict[int, _ProcInfo] | None = None,
) -> int:
    if session_id is not None:
        return _sessions(home, show_all=False, session_id=session_id)

    db = _db_path(home)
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
                    if ep.pid > 0 and _alive(ep.pid):
                        ep_bucket = live_by_pid.setdefault(ep.pid, [])
                        if ep.vsid not in ep_bucket:
                            ep_bucket.append(ep.vsid)
                if pid > 0 and _alive(pid) and pid not in live_by_pid:
                    fallback_id = endpoints[0].vsid if endpoints else vsid
                    live_by_pid[pid] = [fallback_id]
                if live_by_pid:
                    alive_sessions += 1
                    for lp, ep_ids in live_by_pid.items():
                        bucket = db_pid_sessions.setdefault(lp, [])
                        for eid in ep_ids:
                            if eid not in bucket:
                                bucket.append(eid)

    # 1) 头部：版本、数据库与配置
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

    # 2) 会话统计与按后端分布图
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

    # 3) 存活进程树与内存条形图
    print()
    proc_map = _read_proc_snapshot() if snapshot is None else snapshot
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

    # 展开每个 acpw 根进程及其子孙进程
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


def _preview(text: str, limit: int = 48) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _clean(args: argparse.Namespace) -> int:
    days: int | None = args.days
    if days is not None and days < 0:
        raise SystemExit("-d/--days must be >= 0")
    with Store(_db_path(args.home)) as store:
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


def _export(args: argparse.Namespace) -> int:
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

    db = _db_path(args.home)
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
            detected = detect_current_session(store, cwd=default_cwd) if args.cwd is None else None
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
            # 多会话复盘按创建时间正序排列；时间窗口内无消息的会话已在上一步跳过
            exported.sort(key=lambda s: (s.created_at, s.vsid))

        if not exported:
            if args.as_json:
                # JSON 是给脚本/skill 消费的：空结果也必须是合法结构且退出码为 0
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
