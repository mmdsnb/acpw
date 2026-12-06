from __future__ import annotations

import json
import os
import shlex
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

_PROXY_SCHEMES = {"http", "https", "socks4", "socks4a", "socks5", "socks5h"}
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_LOCAL_NO_PROXY = ("127.0.0.1", "localhost", "::1")


@dataclass
class BridgeConfig:
    name: str
    host: str
    options: list[str] = field(default_factory=list)  # ssh 主机级选项，如 -p/-l/-i/-J，隧道复用


@dataclass
class Backend:
    name: str
    cmd: list[str]
    bridge: BridgeConfig | None = None
    proxy: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    usage_cmd: str | None = None


def normalize_proxy(raw: str) -> str:
    """规范化代理地址：支持纯端口（7890）、host:port 简写与完整 URL。"""
    text = raw.strip()
    if not text or any(ch.isspace() for ch in text):
        raise ValueError(f"invalid proxy URL: {raw!r}")
    if "://" not in text:
        port_str = text[1:] if text.startswith(":") else text
        if port_str.isdigit():
            port = int(port_str)
            if not 1 <= port <= 65535:
                raise ValueError(f"invalid proxy port: {raw!r}")
            return f"http://127.0.0.1:{port}"
        text = f"http://{text}"
    parsed = urlsplit(text)
    if parsed.scheme.lower() not in _PROXY_SCHEMES or not parsed.netloc:
        raise ValueError(f"unsupported or malformed proxy URL: {raw!r}")
    if parsed.path == "/" and not parsed.query and not parsed.fragment:
        return text.rstrip("/")
    return text


def parse_env_item(raw: str) -> tuple[str, str]:
    """解析 KEY=VALUE 形式的环境变量条目。"""
    key, sep, value = raw.partition("=")
    if not sep or not key or any(ch.isspace() for ch in key):
        raise ValueError(f"invalid env entry {raw!r}: expected KEY=VALUE")
    return key, value


def _merge_no_proxy(*values: str | None) -> str:
    seen: list[str] = []
    for raw in values:
        if not raw:
            continue
        for item in raw.split(","):
            entry = item.strip()
            if entry and entry not in seen:
                seen.append(entry)
    for local in _LOCAL_NO_PROXY:
        if local not in seen:
            seen.append(local)
    return ",".join(seen)


def build_backend_env(
    backend: Backend | None = None,
    *,
    proxy: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    clear_proxy: bool = False,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """构造后端子进程环境变量：先注入代理，再叠加自定义 env，不污染当前进程。"""
    merged = dict(os.environ if base is None else base)
    eff_proxy = None if clear_proxy else (proxy if proxy is not None else (backend.proxy if backend else None))
    if eff_proxy:
        for key in _PROXY_ENV_KEYS:
            merged[key] = eff_proxy
        no_proxy = _merge_no_proxy(merged.get("NO_PROXY"), merged.get("no_proxy"))
        merged["NO_PROXY"] = no_proxy
        merged["no_proxy"] = no_proxy
    if backend is not None and backend.env:
        merged.update(backend.env)
    if clear_proxy:
        for key in _PROXY_ENV_KEYS:
            merged.pop(key, None)
    if extra_env:
        merged.update(extra_env)
    return merged


def config_path() -> Path:
    override = os.environ.get("ACPW_CONFIG")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / ".acpw" / "config.toml"


def load_backends(path: Path) -> list[Backend]:
    if not path.exists():
        return []
    data = tomllib.loads(path.read_text())
    backends = []
    for b in data.get("backend", []):
        raw = b.get("bridge")
        bridge = None
        if isinstance(raw, dict) and raw.get("name") and raw.get("host"):
            options = [str(o) for o in raw.get("options", [])]
            bridge = BridgeConfig(name=str(raw["name"]), host=str(raw["host"]), options=options)
        raw_proxy = b.get("proxy")
        proxy = str(raw_proxy).strip() if raw_proxy is not None and str(raw_proxy).strip() else None
        raw_env = b.get("env")
        env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        raw_usage = b.get("usage_cmd")
        if isinstance(raw_usage, str) and raw_usage.strip():
            usage_cmd: str | None = raw_usage.strip()
        elif isinstance(raw_usage, list):
            parts = [str(x) for x in raw_usage if str(x)]
            usage_cmd = shlex.join(parts) if parts else None
        else:
            usage_cmd = None
        backends.append(
            Backend(name=b["name"], cmd=list(b["cmd"]), bridge=bridge, proxy=proxy, env=env, usage_cmd=usage_cmd)
        )
    return backends


def save_backends(path: Path, backends: list[Backend]) -> None:
    lines: list[str] = []
    for b in backends:
        lines.append("[[backend]]")
        lines.append(f"name = {json.dumps(b.name)}")
        lines.append("cmd = [" + ", ".join(json.dumps(c) for c in b.cmd) + "]")
        if b.proxy:
            lines.append(f"proxy = {json.dumps(b.proxy)}")
        if b.env:
            env_parts = [f"{json.dumps(k)} = {json.dumps(v)}" for k, v in b.env.items()]
            lines.append("env = { " + ", ".join(env_parts) + " }")
        if b.usage_cmd:
            lines.append(f"usage_cmd = {json.dumps(b.usage_cmd)}")
        if b.bridge is not None:
            parts = [f"name = {json.dumps(b.bridge.name)}", f"host = {json.dumps(b.bridge.host)}"]
            if b.bridge.options:
                parts.append("options = [" + ", ".join(json.dumps(o) for o in b.bridge.options) + "]")
            lines.append("bridge = { " + ", ".join(parts) + " }")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
