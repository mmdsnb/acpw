from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
from pathlib import Path

from acpw.check import CheckReport, check_command
from acpw.cli_fmt import _ansi, _use_color
from acpw.config import (
    Backend,
    build_backend_env,
    config_path,
    load_backends,
    normalize_proxy,
    parse_env_item,
    save_backends,
)
from acpw.store import Store, default_home
from acpw.usage import UsageResult, run_usage_command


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


def _find_backend_by_name(backends: list[Backend], raw: str) -> Backend | None:
    for b in backends:
        if b.name == raw:
            return b
    lower = raw.lower()
    ci = [b for b in backends if b.name.lower() == lower]
    return ci[0] if len(ci) == 1 else None


def _persist_check_cache(backend: Backend, report: CheckReport) -> None:
    """check 探活成功时顺手把模型目录与握手能力写入 acpw.db，配完新后端客户端立即可见。"""
    if not report.ok:
        return
    try:
        db_path = default_home() / "acpw.db"
        with Store(db_path) as store:
            if report.model_catalog is not None:
                store.cache_models(backend.name, report.model_catalog)
            if report.init_data is not None:
                store.cache_backend_init(backend.name, backend.cmd, report.init_data)
    except Exception:
        pass


def _print_check_report(backend: Backend, report: CheckReport, *, indent: str = "") -> bool:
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
        if report.protocol_version is None:
            print(f'{indent}  hint: a backend must speak ACP on stdin/stdout, e.g. "opencode acp"')
        else:
            print(f"{indent}  hint: the backend exited or closed stdio after handshake; check its stderr/network")
    elif report.kind == "timeout":
        if report.protocol_version is None:
            print(
                f"{indent}  hint: the command started but never answered the ACP handshake; "
                "is it really an ACP agent?"
            )
        elif report.session_id is None:
            print(
                f"{indent}  hint: handshake succeeded, but session/new did not finish in time; "
                "check backend network, auth, or proxy"
            )
        else:
            print(f"{indent}  hint: session/new succeeded, but probe session cleanup timed out")
    print(f"{indent}verdict: not usable as an ACP backend")
    return False


def _check_backend(backend: Backend, *, cwd: str = ".", indent: str = "") -> bool:
    """对单个后端执行 ACP 探活并打印检查结果，返回是否可用。"""
    env = build_backend_env(backend)
    report = asyncio.run(check_command(backend.cmd, cwd=cwd, env=env))
    _persist_check_cache(backend, report)
    return _print_check_report(backend, report, indent=indent)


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


async def _check_many(backends: list[Backend], *, cwd: str) -> list[CheckReport]:
    quiet = len(backends) > 1
    return list(
        await asyncio.gather(
            *(check_command(b.cmd, cwd=cwd, env=build_backend_env(b), quiet_stderr=quiet) for b in backends)
        )
    )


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
    reports = asyncio.run(_check_many(backends, cwd=args.cwd))
    all_ok = True
    for idx, (backend, report) in enumerate(zip(backends, reports, strict=True)):
        if idx > 0:
            print()
        header_cmd = _ansi(f"({shlex.join(backend.cmd)})", "2", color)
        print(f"{_ansi('●', '36', color)} {_ansi(backend.name, '1;36', color)}  {header_cmd}")
        _persist_check_cache(backend, report)
        if not _print_check_report(backend, report, indent="  "):
            all_ok = False
    return 0 if all_ok else 1


def _backend(args: argparse.Namespace, db_path: Path) -> int:
    path = config_path()
    backends = load_backends(path)
    if args.action == "list":
        last = None
        if db_path.exists():
            with Store(db_path) as store:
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
    kept = [b for b in backends if b.name != args.name]
    if len(kept) == len(backends):
        raise SystemExit(f"no backend named {args.name}")
    save_backends(path, kept)
    print(f"removed backend {args.name}")
    return 0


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
