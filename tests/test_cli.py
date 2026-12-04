from __future__ import annotations

import os
import shlex
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from acpw import cli
from acpw.config import BridgeConfig, load_backends
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


def test_backend_add_list_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "opencode", "opencode", "acp"]) == 0
    assert cli.main(["backend", "add", "qoder", "qoder", "acp", "--fast"]) == 0
    capsys.readouterr()

    assert cli.main(["backend", "list"]) == 0
    out = capsys.readouterr().out
    assert "name      command" in out
    assert "opencode  opencode acp" in out
    assert "qoder     qoder acp --fast" in out

    assert cli.main(["backend", "remove", "qoder"]) == 0
    assert [b.name for b in load_backends(cfg)] == ["opencode"]


def test_backend_add_updates_existing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "a", "old", "acp"]) == 0
    assert cli.main(["backend", "add", "a", "new", "acp", "--flag", "x y"]) == 0
    assert [b.cmd for b in load_backends(cfg)] == [["new", "acp", "--flag", "x y"]]


def test_backend_add_derives_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "opencode acp --flag 'x y'"]) == 0
    [backend] = load_backends(cfg)
    assert backend.name == "opencode"
    assert backend.cmd == ["opencode", "acp", "--flag", "x y"]


def test_backend_add_with_double_dash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "--", "agent", "acp", "--verbose"]) == 0
    [backend] = load_backends(cfg)
    assert backend.name == "agent"
    assert backend.cmd == ["acp", "--verbose"]


def test_backend_add_remote_infers_ssh_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "-r", "agy", "ssh", "cai", "/root/.local/bin/agy", "acp"]) == 0
    [backend] = load_backends(cfg)
    assert backend.cmd == ["ssh", "cai", "/root/.local/bin/agy", "acp"]
    assert backend.bridge == BridgeConfig(name="front", host="cai")

    assert cli.main(["backend", "list"]) == 0
    assert "bridge: MCP front -> cai" in capsys.readouterr().out


def test_backend_add_remote_keeps_ssh_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    cmd = ["ssh", "-p", "2222", "-oBatchMode=yes", "-l", "root", "box", "agent", "acp"]
    assert cli.main(["backend", "add", "-r", "x", *cmd]) == 0
    [backend] = load_backends(cfg)
    assert backend.bridge == BridgeConfig(
        name="front", host="box", options=["-p", "2222", "-oBatchMode=yes", "-l", "root"]
    )


def test_backend_add_remote_without_host_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACPW_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "-r", "x", "agent", "acp"])


def test_status_shows_activity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = Store(tmp_path / "acpw.db")
    store.touch("acpw-1", "plain", 999999999)
    store.add_session("acpw-2", str(tmp_path))
    store.add_message("acpw-2", 1, "user", "帮我排查超时问题")
    store.set_model_choice("acpw-2", "test", "claude-sonnet-4")
    store.touch("acpw-2", "test", 999999999)
    store.add_session("acpw-3", str(tmp_path))
    store.set_title("acpw-3", "Fix login")
    store.cache_models("cached-be", {"option_id": "model", "current": "gemini-2.5-pro", "options": []})
    store.touch("acpw-3", "cached-be", 999999999)
    store.close()

    assert cli.main(["status", "--home", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "model" in out.splitlines()[0]
    assert "acpw-1" in out
    assert "test" in out
    assert "claude-sonnet-4" in out  # 显式记录的模型
    assert "gemini-2.5-pro" in out  # 无显式记录时回退后端缓存默认模型
    assert "exited" in out
    assert "帮我排查超时问题" in out  # 无标题时回退首条用户消息
    assert "Fix login" in out
    assert "cwd" not in out.splitlines()[0]

    assert cli.main(["status", "-a", "--home", str(tmp_path)]) == 0
    out_all = capsys.readouterr().out
    assert "cwd" in out_all.splitlines()[0]
    assert str(tmp_path) in out_all


def test_clean_removes_only_old_exited_sessions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "acpw.db"
    store = Store(db)
    for vsid in ("acpw-old", "acpw-new", "acpw-live"):
        store.add_session(vsid, str(tmp_path))
    store.add_message("acpw-old", 1, "user", "old prompt")
    store.touch("acpw-old", "test", 999999999)  # 不存在的 pid
    store.touch("acpw-new", "test", 999999999)
    store.touch("acpw-live", "test", os.getpid())
    store.close()

    old_ts = time.time() - 40 * 86400
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE activity SET ts = ? WHERE vsid IN ('acpw-old', 'acpw-live')", (old_ts,))

    assert cli.main(["clean", "--home", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "removed 1 exited session(s)" in out

    store = Store(db)
    assert {row[0] for row in store.activity()} == {"acpw-new", "acpw-live"}
    assert store.history("acpw-old") == []
    store.close()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE vsid = 'acpw-old'").fetchone()[0] == 0


def test_clean_nothing_to_do(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["clean", "--home", str(tmp_path)]) == 0
    assert "nothing to clean" in capsys.readouterr().out


def test_acp_without_backends_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACPW_CONFIG", str(tmp_path / "missing.toml"))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    with pytest.raises(SystemExit):
        cli.main(["acp"])


def test_check_working_backend(capsys: pytest.CaptureFixture[str]) -> None:
    cmd = shlex.join([sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"])

    assert cli.main(["check", cmd]) == 0
    out = capsys.readouterr().out
    assert "echo-agent" in out
    assert "2 models" in out
    assert "usable as an ACP backend" in out


def test_check_broken_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check", "acpw-no-such-agent-xyz"]) == 1
    out = capsys.readouterr().out
    assert "command not found" in out
    assert "not usable as an ACP backend" in out


def test_check_non_acp_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["check", sys.executable, "-c", "pass"]) == 1
    out = capsys.readouterr().out
    assert "before completing the ACP handshake" in out
    assert "must speak ACP" in out


def test_check_multi_token_command() -> None:
    assert cli.main(["check", "--", sys.executable, str(FIXTURES / "echo_agent.py")]) == 0


def test_check_remote_requires_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACPW_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    with pytest.raises(SystemExit):
        cli.main(["check", "-r", sys.executable, str(FIXTURES / "echo_agent.py")])


def test_check_passes_backend_flags(tmp_path: Path) -> None:
    argv = ["check", "--cwd", str(tmp_path), sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"]
    assert cli.main(argv) == 0


def test_check_by_backend_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ACPW_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))
    fixture = [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"]

    assert cli.main(["backend", "add", "echo", *fixture]) == 0
    capsys.readouterr()
    assert cli.main(["check", "echo"]) == 0
    out = capsys.readouterr().out
    assert "echo-agent" in out
    assert "2 models" in out


def test_alive_rejects_thread_tid_and_zombie(tmp_path: Path) -> None:
    """Linux /proc/<pid>/status 中 Tgid != pid（复用为他进程线程 TID）或僵尸态应判为已退出。"""
    pid = os.getpid()
    tid_proc = tmp_path / "tid"
    (tid_proc / str(pid)).mkdir(parents=True)
    (tid_proc / str(pid) / "status").write_text(f"State:\tS (sleeping)\nTgid:\t{pid + 1}\nPid:\t{pid}\n")
    assert cli._alive(pid, proc_root=tid_proc) is False

    zombie_proc = tmp_path / "zombie"
    (zombie_proc / str(pid)).mkdir(parents=True)
    (zombie_proc / str(pid) / "status").write_text(f"State:\tZ (zombie)\nTgid:\t{pid}\nPid:\t{pid}\n")
    assert cli._alive(pid, proc_root=zombie_proc) is False

    live_proc = tmp_path / "live"
    (live_proc / str(pid)).mkdir(parents=True)
    (live_proc / str(pid) / "status").write_text(f"State:\tS (sleeping)\nTgid:\t{pid}\nPid:\t{pid}\n")
    assert cli._alive(pid, proc_root=live_proc) is True
