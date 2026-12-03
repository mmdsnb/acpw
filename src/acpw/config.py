from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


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
        backends.append(Backend(name=b["name"], cmd=list(b["cmd"]), bridge=bridge))
    return backends


def save_backends(path: Path, backends: list[Backend]) -> None:
    lines: list[str] = []
    for b in backends:
        lines.append("[[backend]]")
        lines.append(f"name = {json.dumps(b.name)}")
        lines.append("cmd = [" + ", ".join(json.dumps(c) for c in b.cmd) + "]")
        if b.bridge is not None:
            parts = [f"name = {json.dumps(b.bridge.name)}", f"host = {json.dumps(b.bridge.host)}"]
            if b.bridge.options:
                parts.append("options = [" + ", ".join(json.dumps(o) for o in b.bridge.options) + "]")
            lines.append("bridge = { " + ", ".join(parts) + " }")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
