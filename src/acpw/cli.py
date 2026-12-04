from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, cast

from acp import run_agent
from acp.interfaces import Agent

from acpw import __version__
from acpw.bridge import Bridge
from acpw.check import check_command
from acpw.config import (
    Backend,
    BridgeConfig,
    build_backend_env,
    config_path,
    load_backends,
    normalize_proxy,
    parse_env_item,
    save_backends,
)
from acpw.log import log
from acpw.proxy import ProxyAgent
from acpw.store import SessionEndpoint, Store, default_home

MAIN_EXAMPLES = """\
examples:
  acpw backend add opencode opencode acp     # register a backend (name + command)
  acpw check opencode                        # verify it speaks ACP
  acpw acp                                   # run the proxy over stdio
  acpw http --port 8000                      # or over Streamable HTTP
  acpw clean                                 # delete empty exited sessions
  acpw clean -d 30                           # delete exited sessions older than 30 days
"""

BACKEND_EXAMPLES = """\
examples:
  acpw backend add opencode opencode acp     # name + command, passed through as-is
  acpw backend add qoder qoder --acp
  acpw backend add "opencode acp"            # name derived from the executable
  acpw backend list
  acpw backend remove qoder
"""

ADD_EXAMPLES = """\
examples:
  acpw backend add opencode opencode acp
  acpw backend add qoder qoder --acp
  acpw backend add "opencode acp"            # derive the name from the executable
  acpw backend add -x http://localhost:7890 agy agy acp
                                             # set HTTP/SOCKS proxy just for this backend
                                             # (shorthand like `-x 7890` also works)
  acpw backend add -e DEBUG=1 opencode opencode acp
                                             # set extra env vars (repeatable)
  acpw backend add -r agy ssh user@host "bash -lc 'agy acp'"
                                             # remote backend: remote command as ONE argv
                                             # (ssh does not re-quote); also bridges this
                                             # machine's fs/shell via an ssh -R tunnel
"""

CHECK_EXAMPLES = """\
examples:
  acpw check opencode                        # a configured backend, by name (uses its proxy/env)
  acpw check opencode acp                    # a raw command, args passed through as-is
  acpw check qoder --acp                     # backend flags pass through untouched
  acpw check -x http://localhost:7890 agy acp
                                             # probe with an HTTP/SOCKS proxy (or `-x 7890`)
  acpw check --no-proxy agy                  # ignore configured and inherited proxy vars
  acpw check --cwd /repo qoder --acp         # check options must come before the command
  acpw check -r agy                          # remote backend: also verify the fs/shell bridge
  acpw check -r ssh user@host "bash -lc 'agy acp'"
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
        "-r",
        "--remote",
        action="store_true",
        help="backend runs on a remote host: also expose this machine's fs/shell to it "
        "through an ssh -R MCP tunnel (host inferred from `ssh HOST ...`)",
    )
    badd.add_argument(
        "-x",
        "--proxy",
        default=None,
        metavar="URL",
        help="HTTP/SOCKS proxy URL for this backend (e.g. http://localhost:7890 or 7890)",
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
        "rest",
        nargs=argparse.REMAINDER,
        metavar="NAME [COMMAND [ARGS...]]",
        help="backend name followed by its launch command (passed through as-is); "
        "a single quoted command string derives the name from the executable",
    )
    brm = bsub.add_parser("remove", help="remove a backend")
    brm.add_argument("name")

    status = sub.add_parser("status", help="show active sessions or inspect one session")
    status.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="optional session ID (canonical or alias) to inspect its linked ID tree",
    )
    status.add_argument("-a", "--all", action="store_true", help="include working directory (cwd)")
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
        help="check whether a command can serve as an ACP backend",
        epilog=CHECK_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument(
        "-r",
        "--remote",
        action="store_true",
        help="also start the fs/shell bridge and pass it to session/new "
        "(uses the backend's configured bridge, or infers it from `ssh ...`)",
    )
    proxy_grp = check.add_mutually_exclusive_group()
    proxy_grp.add_argument(
        "-x",
        "--proxy",
        default=None,
        metavar="URL",
        help="HTTP/SOCKS proxy URL for the probe (overrides configured proxy)",
    )
    proxy_grp.add_argument(
        "--no-proxy",
        action="store_true",
        help="ignore configured and inherited proxy variables for this probe",
    )
    check.add_argument(
        "-e",
        "--env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="extra environment variable for the probe (repeatable)",
    )
    check.add_argument("--cwd", default=".", help="working directory for the probe session (default: current dir)")
    check.add_argument(
        "target",
        nargs=argparse.REMAINDER,
        metavar="TARGET",
        help="configured backend name, or a launch command with arguments; "
        "check's own options (-r, -x, --no-proxy, -e, --cwd) must come before it",
    )

    args = parser.parse_args(argv)
    if args.command == "acp":
        return _acp(args.backend, args.home)
    if args.command == "http":
        return _http(args)
    if args.command == "backend":
        return _backend(args)
    if args.command == "check":
        return _check(args)
    if args.command == "clean":
        return _clean(args)
    return _status(args.home, show_all=args.all, session_id=args.session_id)


def _db_path(home: str | None) -> Path:
    return (Path(home) if home else default_home()) / "acpw.db"


def _acp(explicit: str | None, home: str | None) -> int:
    if os.environ.get("ACPW_DEBUG"):
        logging.basicConfig(level=logging.DEBUG, stream=sys.stderr)
    store = Store(_db_path(home))
    backends = load_backends(config_path())
    backend = _pick_backend(backends, explicit, store.get_setting("last_backend"))
    store.set_setting("last_backend", backend.name)
    log(f"acp start: backend {backend.name}: {' '.join(backend.cmd)}")
    agent = ProxyAgent(
        backends, store, backend_name=backend.name, unstable=True, explicit_backend=explicit is not None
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
        raise SystemExit("no backends configured. Run: acpw backend add <name> <command...>")
    names = [b.name for b in backends]
    want = explicit or last
    if want:
        for b in backends:
            if b.name == want:
                return b
        if explicit:
            raise SystemExit(f"unknown backend {explicit}. Available: {', '.join(names)}")
    return backends[0]


def _parse_backend_args(rest: list[str]) -> tuple[str, list[str]]:
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if not rest:
        raise SystemExit(
            "usage: acpw backend add NAME COMMAND [ARGS...]\n       e.g. acpw backend add opencode opencode acp"
        )
    if len(rest) > 1:
        return rest[0], rest[1:]
    cmd = shlex.split(rest[0])
    if not cmd:
        raise SystemExit("backend command is empty")
    return Path(cmd[0]).name, cmd


_SSH_VALUED = {
    "-b", "-c", "-D", "-E", "-F", "-i", "-J", "-L", "-l", "-m",
    "-O", "-o", "-p", "-Q", "-R", "-S", "-W", "-w",
}  # fmt: skip


def _ssh_conn(cmd: list[str]) -> tuple[str, list[str]] | None:
    """从 `ssh [OPTIONS] HOST ...` 推断 (主机, 主机级选项)；选项会一并写进桥配置。"""
    if not cmd or Path(cmd[0]).name != "ssh":
        return None
    options: list[str] = []
    skip = False
    for token in cmd[1:]:
        if skip:
            options.append(token)
            skip = False
            continue
        if token.startswith("-"):
            options.append(token)
            if len(token) == 2 and token in _SSH_VALUED:
                skip = True
            continue
        return token, options
    return None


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


def _find_backend(tokens: list[str]) -> Backend | None:
    if len(tokens) == 1:
        token = tokens[0]
        for backend in load_backends(config_path()):
            if backend.name == token:
                return backend
    return None


def _resolve_cmd(tokens: list[str], configured: Backend | None) -> list[str]:
    if configured is not None:
        return configured.cmd
    if len(tokens) == 1:
        cmd = shlex.split(tokens[0])
        if not cmd:
            raise SystemExit("backend command is empty")
        return cmd
    return tokens


def _check_bridge(configured: Backend | None, cmd: list[str]) -> Bridge:
    if configured is not None and configured.bridge is not None:
        return Bridge(configured.bridge)
    conn = _ssh_conn(cmd)
    if conn is None:
        raise SystemExit(
            "-r needs an ssh command like `ssh [OPTIONS] HOST ...`, "
            "or a configured backend that already has a bridge"
        )
    host, options = conn
    return Bridge(BridgeConfig(name="front", host=host, options=options))


def _check(args: argparse.Namespace) -> int:
    tokens = args.target
    if tokens[:1] == ["--"]:
        tokens = tokens[1:]
    if not tokens:
        raise SystemExit("usage: acpw check TARGET [ARGS...]")
    configured = _find_backend(tokens)
    cmd = _resolve_cmd(tokens, configured)
    bridge = _check_bridge(configured, cmd) if args.remote else None
    proxy = None if args.no_proxy else (_parse_proxy(args.proxy) or (configured.proxy if configured else None))
    extra_env = _parse_env_list(args.env)
    env = build_backend_env(configured, proxy=proxy, extra_env=extra_env, clear_proxy=args.no_proxy)
    report = asyncio.run(check_command(cmd, cwd=args.cwd, bridge=bridge, env=env))
    if proxy:
        print(f"✓ proxy: {proxy}")
    elif args.no_proxy:
        print("- proxy: disabled (--no-proxy)")
    env_keys = list({**(configured.env if configured else {}), **extra_env})
    if env_keys:
        print(f"✓ env: {', '.join(env_keys)}")
    if report.agent:
        print(f"✓ handshake: {report.agent}, protocol v{report.protocol_version}")
    if report.session_id:
        print(f"✓ session/new: {report.session_id}")
        if report.has_model_option:
            print(f"✓ model picker: {report.model_count} models")
        else:
            print("- model picker: no category=model option; model switching unavailable (single backend still works)")
        if report.can_delete:
            print("✓ session/delete: supported (probe session removed)")
        elif report.can_close:
            print("- session/delete: unsupported; session/close used (probe may linger on backend storage; harmless)")
        else:
            print("- session/delete: unsupported (probe session may linger; harmless)")
        if report.bridge is not None and report.bridge.startswith("up"):
            print(f"✓ bridge: {report.bridge}")
        elif report.bridge is not None:
            print(f"- bridge: {report.bridge} (session created without it)")
    if report.ok:
        print("verdict: usable as an ACP backend")
        return 0
    print(f"✗ error: {report.error}")
    if report.kind == "protocol":
        print('  hint: a backend must speak ACP on stdin/stdout, e.g. "opencode acp"')
    elif report.kind == "timeout":
        print("  hint: the command started but never answered the ACP handshake; is it really an ACP agent?")
    print("verdict: not usable as an ACP backend")
    return 1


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
            if b.bridge is not None:
                print(f"{'':<{width}}  bridge: MCP {b.bridge.name} -> {b.bridge.host} (this machine's fs/shell)")
        return 0
    if args.action == "add":
        name, cmd = _parse_backend_args(args.rest)
        if "/" in name:
            raise SystemExit('backend name must not contain "/" (it separates backend and model)')
        proxy = _parse_proxy(args.proxy)
        env = _parse_env_list(args.env)
        bridge = None
        if args.remote:
            conn = _ssh_conn(cmd)
            if conn is None:
                raise SystemExit(
                    "-r infers the ssh connection from a command like `ssh HOST ...`; "
                    "for other launchers add `bridge = { host = ... }` to config.toml by hand"
                )
            host, options = conn
            bridge = BridgeConfig(name="front", host=host, options=options)
        entry = Backend(name, cmd, bridge=bridge, proxy=proxy, env=env)
        for i, b in enumerate(backends):
            if b.name == name:
                backends[i] = entry
                break
        else:
            backends.append(entry)
        save_backends(path, backends)
        notes: list[str] = []
        if bridge is not None:
            notes.append(f"bridge {bridge.name} -> {bridge.host}")
        if proxy:
            notes.append(f"proxy {proxy}")
        if env:
            notes.append(f"env {', '.join(env)}")
        suffix = f" ({', '.join(notes)})" if notes else ""
        print(f"saved backend {name} -> {path}{suffix}")
        return 0
    # remove
    kept = [b for b in backends if b.name != args.name]
    if len(kept) == len(backends):
        raise SystemExit(f"no backend named {args.name}")
    save_backends(path, kept)
    print(f"removed backend {args.name}")
    return 0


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
    """格式化 status 列表中的 state 列：空会话追加 [empty] 标识。"""
    base = "alive" if is_alive else "exited"
    plain = f"{base}[empty]" if is_empty else base
    colored = _ansi(base, "32" if is_alive else "2", color)
    if is_empty:
        colored += _ansi("[empty]", "33", color)
    return colored, len(plain)


def _status(home: str | None, *, show_all: bool = False, session_id: str | None = None) -> int:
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
