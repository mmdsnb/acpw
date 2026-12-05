from __future__ import annotations

import os
import shlex
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from acpw import cli
from acpw.config import Backend, BridgeConfig, build_backend_env, load_backends, normalize_proxy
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


def test_sessions_and_ls_show_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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
    store.add_session("acpw-4", str(tmp_path))
    store.touch("acpw-4", "plain", os.getpid())
    store.close()

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli.main(["sessions", "--home", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "model" in lines[0]
    row_by_id = {line.split()[0]: line for line in lines[1:]}
    assert "exited[empty]" in row_by_id["acpw-1"]
    assert "claude-sonnet-4" in row_by_id["acpw-2"]  # 显式记录的模型
    assert "帮我排查超时问题" in row_by_id["acpw-2"]  # 无标题时回退首条用户消息
    assert "exited " in row_by_id["acpw-2"] and "exited[empty]" not in row_by_id["acpw-2"]
    assert "gemini-2.5-pro" in row_by_id["acpw-3"]  # 无显式记录时回退后端缓存默认模型
    assert "Fix login" in row_by_id["acpw-3"]
    assert "exited[empty]" in row_by_id["acpw-3"]  # 仅标题无内容仍为空会话
    assert "alive[empty]" in row_by_id["acpw-4"]
    assert "cwd" not in lines[0]

    # `acpw ls` 与 `acpw sessions` 输出一致
    assert cli.main(["ls", "--home", str(tmp_path)]) == 0
    assert capsys.readouterr().out == out

    assert cli.main(["sessions", "-a", "--home", str(tmp_path)]) == 0
    out_all = capsys.readouterr().out
    assert "cwd" in out_all.splitlines()[0]
    assert str(tmp_path) in out_all

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli.main(["ls", "--home", str(tmp_path)]) == 0
    out_color = capsys.readouterr().out
    assert "\x1b[32malive\x1b[0m\x1b[33m[empty]\x1b[0m" in out_color
    assert "\x1b[2mexited\x1b[0m\x1b[33m[empty]\x1b[0m" in out_color


def test_clean_default_removes_only_empty_exited_sessions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "acpw.db"
    dead_pid = 999999999
    with Store(db) as store:
        for vsid in (
            "acpw-empty-dead",
            "acpw-empty-titled",
            "acpw-empty-orphan",
            "acpw-empty-live",
            "acpw-with-msg",
            "acpw-with-turn",
            "acpw-with-compaction",
        ):
            store.add_session(vsid, str(tmp_path))

        store.touch("acpw-empty-dead", "test", dead_pid)
        store.set_title("acpw-empty-titled", "only title")
        store.touch("acpw-empty-titled", "test", dead_pid)
        # acpw-empty-orphan intentionally has no activity row
        store.touch("acpw-empty-live", "test", os.getpid())

        store.add_message("acpw-with-msg", 1, "user", "hello")
        store.touch("acpw-with-msg", "test", dead_pid)

        store.record_turn("acpw-with-turn", 1, "end_turn")
        store.touch("acpw-with-turn", "test", dead_pid)

        store.apply_compaction("acpw-with-compaction", "c1", status="completed", summary="summary")
        store.touch("acpw-with-compaction", "test", dead_pid)

    assert cli.main(["clean", "--home", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "removed 3 empty exited session(s)" in out

    with Store(db) as store:
        assert {row[0] for row in store.activity()} == {
            "acpw-empty-live",
            "acpw-with-msg",
            "acpw-with-turn",
            "acpw-with-compaction",
        }
        remaining = {row[0] for row in store._db.execute("SELECT vsid FROM sessions")}
        assert remaining == {
            "acpw-empty-live",
            "acpw-with-msg",
            "acpw-with-turn",
            "acpw-with-compaction",
        }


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

    assert cli.main(["clean", "--home", str(tmp_path), "-d", "30"]) == 0
    out = capsys.readouterr().out
    assert "removed 1 exited session(s) inactive for more than 30 day(s)" in out

    store = Store(db)
    assert {row[0] for row in store.activity()} == {"acpw-new", "acpw-live"}
    assert store.history("acpw-old") == []
    store.close()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE vsid = 'acpw-old'").fetchone()[0] == 0


def test_clean_nothing_to_do(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["clean", "--home", str(tmp_path)]) == 0
    assert "nothing to clean: no empty exited sessions" in capsys.readouterr().out
    assert cli.main(["clean", "--home", str(tmp_path), "-d", "30"]) == 0
    assert "nothing to clean: no exited sessions older than 30 day(s)" in capsys.readouterr().out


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


def test_normalize_proxy_and_build_backend_env() -> None:
    assert normalize_proxy("7890") == "http://127.0.0.1:7890"
    assert normalize_proxy(":7890") == "http://127.0.0.1:7890"
    assert normalize_proxy("localhost:7890") == "http://localhost:7890"
    assert normalize_proxy("http://localhost:7890/") == "http://localhost:7890"
    assert normalize_proxy("socks5://127.0.0.1:7891") == "socks5://127.0.0.1:7891"
    for bad in ("", "0", "70000", "ftp://127.0.0.1:21", "http://bad host:7890"):
        with pytest.raises(ValueError):
            normalize_proxy(bad)

    backend = Backend(
        name="agy",
        cmd=["agy", "acp"],
        proxy="http://localhost:7890",
        env={"HTTPS_PROXY": "http://override:8080", "CUSTOM_KEY": "secret"},
    )
    env = build_backend_env(
        backend,
        extra_env={"EXTRA": "1"},
        base={"PATH": "/bin", "NO_PROXY": "10.0.0.0/8,localhost"},
    )
    assert env["HTTP_PROXY"] == "http://localhost:7890"
    assert env["http_proxy"] == "http://localhost:7890"
    assert env["ALL_PROXY"] == "http://localhost:7890"
    assert env["HTTPS_PROXY"] == "http://override:8080"  # 显式 env 优先级高于 proxy 展开
    assert env["NO_PROXY"] == "10.0.0.0/8,localhost,127.0.0.1,::1"
    assert env["no_proxy"] == env["NO_PROXY"]
    assert env["CUSTOM_KEY"] == "secret"
    assert env["EXTRA"] == "1"

    cleared = build_backend_env(backend, clear_proxy=True, base={"HTTPS_PROXY": "http://shell:1", "KEEP": "yes"})
    assert "HTTPS_PROXY" not in cleared
    assert "HTTP_PROXY" not in cleared
    assert cleared["KEEP"] == "yes"


def test_backend_add_proxy_and_env_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "-x", "7890", "-e", "FOO=bar", "-e", "BAZ=a=b", "agy", "agy", "acp"]) == 0
    saved_note = capsys.readouterr().out
    assert "proxy http://127.0.0.1:7890" in saved_note
    assert "env FOO, BAZ" in saved_note

    [backend] = load_backends(cfg)
    assert backend.proxy == "http://127.0.0.1:7890"
    assert backend.env == {"FOO": "bar", "BAZ": "a=b"}

    assert cli.main(["backend", "list"]) == 0
    out = capsys.readouterr().out
    assert "proxy: http://127.0.0.1:7890" in out
    assert "env: FOO=bar, BAZ=a=b" in out

    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "-e", "INVALID", "agy", "agy", "acp"])


def test_check_passes_proxy_and_env_to_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    # 包装 echo_agent，顺便把子进程真实看到的环境变量写到文件供断言
    dump_file = tmp_path / "seen_env.txt"
    wrapper = tmp_path / "wrap_agent.py"
    wrapper.write_text(
        "import json, os, runpy, sys\n"
        f"open({str(dump_file)!r}, 'w').write(json.dumps({{k: os.environ.get(k) for k in "
        "('HTTPS_PROXY', 'HTTP_PROXY', 'NO_PROXY', 'CUSTOM_VAR')}))\n"
        f"sys.argv = [{str(FIXTURES / 'echo_agent.py')!r}, *sys.argv[1:]]\n"
        f"runpy.run_path({str(FIXTURES / 'echo_agent.py')!r}, run_name='__main__')\n"
    )

    rc = cli.main(
        ["backend", "add", "-x", "localhost:7890", "-e", "CUSTOM_VAR=hello", "wrap", sys.executable, str(wrapper)]
    )
    assert rc == 0
    capsys.readouterr()

    assert cli.main(["check", "wrap"]) == 0
    out = capsys.readouterr().out
    assert "✓ proxy: http://localhost:7890" in out
    assert "✓ env: CUSTOM_VAR" in out
    import json

    seen = json.loads(dump_file.read_text())
    assert seen == {
        "HTTPS_PROXY": "http://localhost:7890",
        "HTTP_PROXY": "http://localhost:7890",
        "NO_PROXY": "127.0.0.1,localhost,::1",
        "CUSTOM_VAR": "hello",
    }

    # --no-proxy 同时剥离配置和继承的代理变量
    monkeypatch.setenv("HTTPS_PROXY", "http://inherited:9999")
    assert cli.main(["check", "--no-proxy", "-e", "CUSTOM_VAR=override", "wrap"]) == 0
    out_np = capsys.readouterr().out
    assert "proxy: disabled (--no-proxy)" in out_np
    seen_np = json.loads(dump_file.read_text())
    assert seen_np["HTTPS_PROXY"] is None
    assert seen_np["HTTP_PROXY"] is None
    assert seen_np["CUSTOM_VAR"] == "override"


def test_sessions_multi_id_and_branch_detail_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 sessions/ls 多 ID 高亮、sessions/status <id> 分支树及 clean 活跃端保护。"""
    home = tmp_path / "data"
    db = home / "acpw.db"
    now = time.time()
    dead_pid = 99999999

    with Store(db) as store:
        root = store.claim_vsid("/repo/app")
        store.set_title(root, "跨端续聊")
        store.add_message(root, 1, "user", "你好")
        store.add_message(root, 1, "assistant", "在的")
        store.set_model_choice(root, "agy", "gemini-4-neon")
        store.set_mode(root, "bypassPermissions")
        store.touch(root, "agy", dead_pid, client_vsid=root, client_name="toad")

        # 第一个别名（Zed），绑定到 root，当前进程存活且最近活跃
        alias1 = store.claim_vsid("/repo/app")
        store.touch(alias1, "opencode", os.getpid(), client_vsid=alias1, client_name="zed")
        assert store.bind_alias(alias1, root, client_name="zed", backend="agy", pid=os.getpid()) == root
        # 第二个别名，链式绑定到 alias1（已退出且时间更早于 alias1）
        alias2 = store.claim_vsid("/repo/app")
        assert store.bind_alias(alias2, alias1, client_name="toad", backend="agy", pid=dead_pid) == root
        # 让 alias1 成为最后活跃 ID
        store._db.execute("UPDATE endpoint_activity SET ts = ? WHERE client_vsid = ?", (now - 100, root))
        store._db.execute("UPDATE endpoint_activity SET ts = ? WHERE client_vsid = ?", (now - 50, alias2))
        store._db.execute("UPDATE endpoint_activity SET ts = ? WHERE client_vsid = ?", (now, alias1))
        store._db.execute("UPDATE activity SET ts = ?, pid = ? WHERE vsid = ?", (now, os.getpid(), root))
        store._db.commit()

    # 1) 总览列表（无颜色模式）：最后活跃 ID (alias1) 排首位，合并为一行，且因 alias1 存活状态为 alive
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli.main(["sessions", "--home", str(home)]) == 0
    out_plain = capsys.readouterr().out
    lines = [line for line in out_plain.splitlines() if line.strip()]
    assert len(lines) == 2  # header + 1 条规范会话（无重复行）
    row = lines[1]
    assert row.startswith(f"{alias1}, {alias2}, {root}")
    assert "agy" in row and "gemini-4-neon" in row and "alive" in row and "跨端续聊" in row
    assert "\x1b[" not in out_plain

    # 2) 总览列表（开启颜色）：最后活跃 ID (alias1) 带高亮 ANSI 颜色
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli.main(["sessions", "--home", str(home)]) == 0
    out_color = capsys.readouterr().out
    assert f"\x1b[1;36m{alias1}\x1b[0m" in out_color

    # 3) 单会话详情（sessions <id> 与兼容入口 status <id> 输出一致）
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli.main(["sessions", "--home", str(home), alias1]) == 0
    detail = capsys.readouterr().out
    assert f"Session {root}  (跨端续聊)  [via alias {alias1}]" in detail
    assert "Session IDs (3 linked, * = last active):" in detail
    assert f"  ● {root} [root]" in detail
    assert f"  └─● {alias1} *" in detail
    assert f"    └─● {alias2}" in detail
    assert "zed" in detail and "toad" in detail and "(active)" in detail

    assert cli.main(["status", "--home", str(home), alias1]) == 0
    assert capsys.readouterr().out == detail

    # 4) 未知会话 ID 返回 1
    assert cli.main(["sessions", "--home", str(home), "acpw-9999"]) == 1
    assert "session not found" in capsys.readouterr().err

    # 5) clean 不清理仍有关联活跃端的规范会话
    assert cli.main(["clean", "--home", str(home), "--days", "0"]) == 0
    assert "nothing to clean" in capsys.readouterr().out


def test_status_overview_shows_db_sessions_backends_and_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """acpw status 展示数据库大小、配置后端、会话统计分布条以及 acpw 与子后端进程树内存图。"""
    cfg = tmp_path / "config.toml"
    home = tmp_path / "data"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)

    # DB 尚未创建时运行 status 不应产生空库文件
    monkeypatch.setattr(cli, "_read_proc_snapshot", lambda: {})
    assert cli.main(["status", "--home", str(home)]) == 0
    out_empty = capsys.readouterr().out
    assert "(not created yet)" in out_empty
    assert "Sessions  0 total" in out_empty
    assert "Processes  none running" in out_empty
    assert not (home / "acpw.db").exists()

    # 注册后端并写入会话数据
    assert cli.main(["backend", "add", "agy", "agy", "acp"]) == 0
    assert cli.main(["backend", "add", "opencode", "opencode", "acp"]) == 0
    capsys.readouterr()

    live_acpw_pid = 41000
    live_child_pid = 41001
    dead_pid = 99999999
    with Store(home / "acpw.db") as store:
        store.add_session("acpw-1", "/repo/a")
        store.add_message("acpw-1", 1, "user", "hi")
        store.add_message("acpw-1", 1, "assistant", "hello")
        store.touch("acpw-1", "agy", live_acpw_pid, client_vsid="acpw-1", client_name="toad")

        store.add_session("acpw-2", "/repo/b")
        store.touch("acpw-2", "agy", dead_pid)

        store.add_session("acpw-3", "/repo/c")
        store.add_message("acpw-3", 1, "user", "question")
        store.touch("acpw-3", "opencode", dead_pid)

    fake_snapshot = {
        live_acpw_pid: cli._ProcInfo(
            pid=live_acpw_pid,
            ppid=1,
            rss_bytes=60 * 1024 * 1024,
            elapsed_sec=1500.0,
            argv=["/usr/bin/python3", "/usr/local/bin/acpw", "acp"],
        ),
        live_child_pid: cli._ProcInfo(
            pid=live_child_pid,
            ppid=live_acpw_pid,
            rss_bytes=260 * 1024 * 1024,
            elapsed_sec=1490.0,
            argv=["/home/user/.local/bin/agy", "acp"],
        ),
    }
    monkeypatch.setattr(cli, "_read_proc_snapshot", lambda: fake_snapshot)
    monkeypatch.setattr(cli, "_alive", lambda pid, **kw: pid in fake_snapshot)

    assert cli.main(["status", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    assert "2 configured: agy, opencode" in out
    assert "3 total  (1 alive · 2 exited · 1 empty · 3 msgs)" in out
    assert "agy" in out and "67%" in out
    assert "opencode" in out and "33%" in out
    assert "1 acpw · 1 spawned · 320 MB RSS" in out
    assert "● acpw acp" in out and "60.0 MB" in out and "(acpw-1)" in out
    assert "└─ agy acp" in out and "260 MB" in out and f"pid {live_child_pid}" in out
    assert "████████████" in out


def test_read_proc_snapshot_parses_synthetic_proc(tmp_path: Path) -> None:
    """_read_proc_snapshot 正确解析 /proc 内存/父子关系/时长，并过滤线程 TID 与僵尸进程。"""
    proc = tmp_path / "proc"
    proc.mkdir()
    hz = int(os.sysconf("SC_CLK_TCK"))
    (proc / "uptime").write_text("1000.00 500.00\n")

    def make_proc(
        pid: int, ppid: int, tgid: int, state: str, rss_kb: int, cmd: bytes, elapsed_sec: int
    ) -> None:
        d = proc / str(pid)
        d.mkdir()
        (d / "status").write_text(f"State:\t{state}\nTgid:\t{tgid}\nPid:\t{pid}\nPPid:\t{ppid}\nVmRSS:\t{rss_kb} kB\n")
        (d / "cmdline").write_bytes(cmd)
        start_ticks = (1000 - elapsed_sec) * hz
        # stat 字段 3..22（索引 0..19）
        fields = [state.split()[0], str(ppid), *(["0"] * 17), str(start_ticks)]
        (d / "stat").write_text(f"{pid} (proc name) " + " ".join(fields) + "\n")

    make_proc(100, 1, 100, "S (sleeping)", 61440, b"/usr/bin/python\x00/bin/acpw\x00acp\x00", 120)
    make_proc(101, 100, 101, "S (sleeping)", 204800, b"/usr/bin/agy\x00acp\x00", 60)
    make_proc(102, 100, 100, "S (sleeping)", 61440, b"thread\x00", 60)  # 线程 TID，应跳过
    make_proc(103, 100, 103, "Z (zombie)", 0, b"dead\x00", 30)  # 僵尸进程，应跳过

    snap = cli._read_proc_snapshot(proc_root=proc)
    assert set(snap.keys()) == {100, 101}
    assert snap[100].rss_bytes == 61440 * 1024
    assert snap[100].argv == ["/usr/bin/python", "/bin/acpw", "acp"]
    assert snap[100].elapsed_sec == pytest.approx(120.0, abs=1.0)
    assert snap[101].ppid == 100
    assert snap[101].rss_bytes == 204800 * 1024
