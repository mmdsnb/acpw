from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Backend:
    name: str
    cmd: list[str]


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
    return [Backend(name=b["name"], cmd=list(b["cmd"])) for b in data.get("backend", [])]


def save_backends(path: Path, backends: list[Backend]) -> None:
    lines: list[str] = []
    for b in backends:
        lines.append("[[backend]]")
        lines.append(f"name = {json.dumps(b.name)}")
        lines.append("cmd = [" + ", ".join(json.dumps(c) for c in b.cmd) + "]")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
