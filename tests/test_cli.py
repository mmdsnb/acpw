from __future__ import annotations

import json
import os
import shlex
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from acpw import cli
from acpw.config import Backend, build_backend_env, load_backends, normalize_proxy
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


def test_backend_add_list_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "opencode", "-c", "opencode acp"]) == 0
    assert cli.main(["backend", "add", "-c", "qoder acp --fast", "qoder"]) == 0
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

    assert cli.main(["backend", "add", "a", "-c", "old acp"]) == 0
    assert cli.main(["backend", "add", "a", "-c", "new acp --flag 'x y'"]) == 0
    assert [b.cmd for b in load_backends(cfg)] == [["new", "acp", "--flag", "x y"]]


def test_backend_add_requires_name_and_cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "opencode"])
    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "-c", "opencode acp"])
    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "opencode", "-c", "   "])
    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "opencode", "-c", "opencode 'unterminated"])
    with pytest.raises(SystemExit):
        cli.main(["backend", "add", "bad/name", "-c", "opencode acp"])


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


def test_check_configured_backends_single_and_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)

    # 未配置后端时 check 应提示先添加
    with pytest.raises(SystemExit):
        cli.main(["check"])

    good_cmd = shlex.join([sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"])
    non_acp_cmd = shlex.join([sys.executable, "-c", "pass"])
    assert cli.main(["backend", "add", "echo", "-c", good_cmd]) == 0
    assert cli.main(["backend", "add", "broken", "-c", "acpw-no-such-agent-xyz"]) == 0
    assert cli.main(["backend", "add", "plain", "-c", non_acp_cmd]) == 0
    capsys.readouterr()

    # 检查单个健康后端（含 --cwd 与大小写容错），同时验证 check 顺手写入模型与能力缓存
    assert cli.main(["check", "--cwd", str(tmp_path), "ECHO"]) == 0
    out_ok = capsys.readouterr().out
    assert "echo-agent" in out_ok
    assert "2 models" in out_ok
    assert "usable as an ACP backend" in out_ok
    with Store(tmp_path / "data" / "acpw.db") as st:
        cached = st.cached_models("echo", ttl=None)
        assert cached is not None and len(cached["options"]) == 2
        assert st.cached_backend_init("echo", cmd=shlex.split(good_cmd)) is not None

    # 检查单个缺失命令后端
    assert cli.main(["check", "broken"]) == 1
    out_broken = capsys.readouterr().out
    assert "command not found" in out_broken
    assert "not usable as an ACP backend" in out_broken

    # 检查单个非 ACP 命令后端
    assert cli.main(["check", "plain"]) == 1
    out_plain = capsys.readouterr().out
    assert "before completing the ACP handshake" in out_plain
    assert "must speak ACP" in out_plain

    # 无参检查全部已配置后端：有失败则返回 1，且全部后端都会输出
    assert cli.main(["check"]) == 1
    out_all = capsys.readouterr().out
    assert "● echo" in out_all and "usable as an ACP backend" in out_all
    assert "● broken" in out_all and "command not found" in out_all
    assert "● plain" in out_all and "before completing the ACP handshake" in out_all

    # 删掉故障后端后无参检查返回 0
    assert cli.main(["backend", "remove", "broken"]) == 0
    assert cli.main(["backend", "remove", "plain"]) == 0
    capsys.readouterr()
    assert cli.main(["check"]) == 0
    assert "● echo" in capsys.readouterr().out

    # 未知后端直接报错
    with pytest.raises(SystemExit):
        cli.main(["check", "ghost"])


def test_check_timeout_reports_stage_after_handshake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """握手已成功但 session/new 超时时，错误与提示应准确指向 session/new 而非握手。"""
    import asyncio

    from acpw import check as check_mod
    from acpw.cli_backend import _print_check_report
    from acpw.config import Backend

    hang_cmd = [sys.executable, str(FIXTURES / "hang_agent.py")]
    state = tmp_path / "hang_state"
    state.write_text("1")
    monkeypatch.setenv("HANG_SESSION_STATE", str(state))
    monkeypatch.setattr(check_mod, "CHECK_TIMEOUT", 1.5)

    report = asyncio.run(check_mod.check_command(hang_cmd, cwd=str(tmp_path), quiet_stderr=True))
    assert report.ok is False
    assert report.kind == "timeout"
    assert report.protocol_version is not None
    assert report.session_id is None
    assert report.error is not None and "waiting for session/new" in report.error
    assert "ACP handshake" not in report.error

    assert _print_check_report(Backend("hang", hang_cmd), report) is False
    out = capsys.readouterr().out
    assert "waiting for session/new" in out
    assert "check backend network, auth, or proxy" in out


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

    assert cli.main(["backend", "add", "agy", "-c", "agy acp", "-x", "7890", "-e", "FOO=bar", "-e", "BAZ=a=b"]) == 0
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
        cli.main(["backend", "add", "agy", "-c", "agy acp", "-e", "INVALID"])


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

    wrap_cmd = shlex.join([sys.executable, str(wrapper)])
    rc = cli.main(["backend", "add", "wrap", "-c", wrap_cmd, "-x", "localhost:7890", "-e", "CUSTOM_VAR=hello"])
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
    assert cli.main(["backend", "add", "agy", "-c", "agy acp"]) == 0
    assert cli.main(["backend", "add", "opencode", "-c", "opencode acp"]) == 0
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

    # 多进程同时挂载同一规范会话（本体 acpw-1 + 别名 acpw-4）：各进程按各自实际挂载的 ID 显示且 alive 仍计 1
    alias_acpw_pid = 42000
    with Store(home / "acpw.db") as store:
        store.add_session("acpw-4", "/repo/a")
        store.bind_alias("acpw-4", "acpw-1", client_name="codeg", backend="agy", pid=alias_acpw_pid)
        store.touch("acpw-4", "agy", alias_acpw_pid, client_vsid="acpw-4", client_name="codeg")
    fake_snapshot[alias_acpw_pid] = cli._ProcInfo(
        pid=alias_acpw_pid,
        ppid=1,
        rss_bytes=64 * 1024 * 1024,
        elapsed_sec=300.0,
        argv=["/usr/bin/python3", "/usr/local/bin/acpw", "acp"],
    )
    assert cli.main(["status", "--home", str(home)]) == 0
    out2 = capsys.readouterr().out
    assert "3 total  (1 alive · 2 exited · 1 empty · 3 msgs)" in out2
    pid1_line = next(line for line in out2.splitlines() if f"pid {live_acpw_pid}" in line)
    pid2_line = next(line for line in out2.splitlines() if f"pid {alias_acpw_pid}" in line)
    assert "(acpw-1)" in pid1_line and "acpw-4" not in pid1_line
    assert "(acpw-4)" in pid2_line and "acpw-1" not in pid2_line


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


def test_backend_add_usage_flag_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    assert cli.main(["backend", "add", "agy", "-c", "agy acp", "-x", "7890", "-u", "agy usage | head -n 5"]) == 0
    assert cli.main(["backend", "add", "opencode", "-c", "opencode acp"]) == 0
    out_add = capsys.readouterr().out
    assert "usage `agy usage | head -n 5`" in out_add

    backends = load_backends(cfg)
    assert backends[0].usage_cmd == "agy usage | head -n 5"
    assert backends[0].proxy == "http://127.0.0.1:7890"
    assert backends[1].usage_cmd is None
    # 未配置 usage_cmd 时不污染 config.toml
    raw_toml = cfg.read_text()
    assert raw_toml.count("usage_cmd") == 1

    assert cli.main(["backend", "list"]) == 0
    out_list = capsys.readouterr().out
    assert "usage: agy usage | head -n 5" in out_list

    # 兼容历史数组格式 usage_cmd = ["agy", "usage"]
    cfg.write_text('[[backend]]\nname = "legacy"\ncmd = ["agy", "acp"]\nusage_cmd = ["agy", "usage"]\n')
    assert load_backends(cfg)[0].usage_cmd == "agy usage"


def test_backend_add_interactive_checks_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))

    # 非 TTY 无参仍应报错退出，绝不阻塞
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit):
        cli.main(["backend", "add"])

    # TTY 无参进入交互向导：先故意填错命令 -> 自动检查失败 -> 选 edit 修正 -> 通过自动保存
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    good_cmd = shlex.join([sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"])
    answers = iter(
        [
            "agy",
            "acpw-no-such-agent-xyz",  # 首次填错命令
            "bad://url",  # 非法代理触发重输
            "7890",
            "FOO=bar",
            "agy usage | head -n 5",
            "e",  # check 失败，进入重新编辑（保留其余已填项）
            good_cmd,  # 仅修正启动命令，其余直接回车保留
            "",
            "",
            "",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cli.main(["backend", "add"]) == 0
    out1 = capsys.readouterr().out
    assert "Checking agy..." in out1
    assert "not usable as an ACP backend" in out1
    assert "usable as an ACP backend" in out1
    assert "saved backend agy" in out1
    [b] = load_backends(cfg)
    assert b.name == "agy"
    assert b.cmd == [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"]
    assert b.proxy == "http://127.0.0.1:7890"
    assert b.env == {"FOO": "bar"}
    assert b.usage_cmd == "agy usage | head -n 5"

    # 再次进入向导编辑已有后端：回车保留 cmd/proxy，'-' 清空 env，更新 usage_cmd，检查通过自动保存
    edit_answers = iter(["agy", "", "", "-", "agy usage --json"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(edit_answers))
    assert cli.main(["backend", "add"]) == 0
    [b2] = load_backends(cfg)
    assert b2.cmd == b.cmd
    assert b2.proxy == "http://127.0.0.1:7890"
    assert b2.env == {}
    assert b2.usage_cmd == "agy usage --json"

    # 检查失败时可选 cancel（不写入）或 save anyway（离线强制保存）
    cancel_answers = iter(["offline", "acpw-no-such-agent-xyz", "", "", "", "c"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(cancel_answers))
    assert cli.main(["backend", "add"]) == 130
    assert [x.name for x in load_backends(cfg)] == ["agy"]

    force_answers = iter(["offline", "acpw-no-such-agent-xyz", "", "", "", "s"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(force_answers))
    assert cli.main(["backend", "add"]) == 0
    assert [x.name for x in load_backends(cfg)] == ["agy", "offline"]

    # Ctrl-C 取消不破坏已有配置
    def _raise_interrupt(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", _raise_interrupt)
    assert cli.main(["backend", "add"]) == 130
    assert [x.name for x in load_backends(cfg)] == ["agy", "offline"]


def test_usage_cli_runs_with_backend_proxy_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("ACPW_CONFIG", str(cfg))
    monkeypatch.setenv("ACPW_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)

    script = tmp_path / "fake_usage.py"
    script.write_text(
        "import os, sys\n"
        "sys.stdout.write('\\r⠋ Fetching...\\r\\x1b[32mGemini\\tWeekly\\t98%\\x1b[0m\\n')\n"
        "sys.stdout.write(f'Proxy\\t{os.environ.get(\"HTTPS_PROXY\", \"\")}\\t{os.environ.get(\"TAG\", \"\")}\\n')\n"
        "sys.stdout.write('Ignored\\tLine\\t0%\\n')\n"
    )
    # 带 shell 管道验证 sh -c 执行能力
    usage_str = f"{shlex.join([sys.executable, str(script)])} | head -n 2"
    assert cli.main(["backend", "add", "agy", "-c", "agy acp", "-x", "7890", "-e", "TAG=ok", "-u", usage_str]) == 0
    assert cli.main(["backend", "add", "opencode", "-c", "opencode acp"]) == 0
    capsys.readouterr()

    # 无参执行只查询配置了 usage_cmd 的后端，并自动继承代理和环境变量
    assert cli.main(["usage"]) == 0
    out = capsys.readouterr().out
    assert "● agy" in out
    assert "via http://127.0.0.1:7890" in out
    assert "Fetching" not in out
    assert "\x1b[" not in out
    assert "Gemini  Weekly                 98%" in out
    assert "Proxy   http://127.0.0.1:7890  ok" in out
    assert "Ignored" not in out
    assert "opencode" not in out

    # 指定未配置 usage_cmd 的后端返回非零并提示
    assert cli.main(["usage", "opencode"]) == 1
    err = capsys.readouterr().err
    assert "no usage command configured" in err

    # 未知后端直接退出报错
    with pytest.raises(SystemExit):
        cli.main(["usage", "missing"])


def test_export_cli_current_pid_cwd_all_and_formats(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    """acpw export 支持 ACPW_PID 自动锁当前会话、父进程链兜底、--cwd/--all/--user-only/--days/--json/-o。"""
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    other = tmp_path / "other"
    proj.mkdir()
    other.mkdir()

    # 尚无数据库时不建空库并报错
    assert cli.main(["export", "--home", str(home)]) == 1
    assert "no sessions yet" in capsys.readouterr().err
    assert not (home / "acpw.db").exists()

    with Store(home / "acpw.db") as store:
        store.add_session("acpw-1", str(proj))
        store.set_title("acpw-1", "旧会话")
        store.add_message("acpw-1", 1, "user", "第一句用户要求")
        store.add_message("acpw-1", 1, "assistant", "第一句助手回复")
        store.add_message("acpw-1", 2, "user", "多行要求\n第二行细节")
        store.add_message("acpw-1", 2, "assistant", "第二句助手回复")
        store.touch("acpw-1", "agy", 42001, client_name="codeg")

        # 制造一个同目录但更新的并发会话（另一进程 PID 42002），验证 ACPW_PID 不串台
        store.add_session("acpw-2", str(proj))
        store.set_title("acpw-2", "新会话")
        store.add_message("acpw-2", 1, "user", "另一条会话的消息")
        store.add_message("acpw-2", 1, "assistant", "另一条会话的回复")
        store.touch("acpw-2", "opencode", 42002, client_name="codeg")

        # 给 acpw-1 建一个别名，验证别名 ID 可直接导出
        store.bind_alias("acpw-1-alias", "acpw-1", client_name="codeg", backend="agy", pid=42001)

        # 造一条 10 天前的消息用于 --days 过滤测试
        store._db.execute("UPDATE messages SET ts = ts - 864000 WHERE vsid = 'acpw-1' AND turn = 1")
        store._db.commit()

        # 其他目录会话
        store.add_session("acpw-3", str(other))
        store.add_message("acpw-3", 1, "user", "别的项目")
        store.touch("acpw-3", "agy", 42003, client_name="codeg")

    monkeypatch.chdir(proj)
    monkeypatch.delenv("ACPW_PID", raising=False)

    # 1. 在 acpw 进程内（ACPW_PID=42001）：自动锁死 acpw-1，即使同目录有更新的 acpw-2
    monkeypatch.setenv("ACPW_PID", "42001")
    assert cli.main(["export", "--home", str(home), "--user-only"]) == 0
    out1 = capsys.readouterr().out
    assert "session: `acpw-1`" in out1
    assert "第一句用户要求" in out1
    assert "多行要求\n第二行细节" in out1
    assert "第一句助手回复" not in out1
    assert "另一条会话的消息" not in out1

    # 2. 无 ACPW_PID 时按父进程链 /proc/<pid>/stat 回溯也能锁死 acpw-1
    monkeypatch.delenv("ACPW_PID", raising=False)
    fake_proc = tmp_path / "proc"
    (fake_proc / "50002").mkdir(parents=True)
    (fake_proc / "50002" / "stat").write_text("50002 (agy acp) S 42001 1 1 0\n")
    (fake_proc / "42001").mkdir(parents=True)
    (fake_proc / "42001" / "stat").write_text("42001 (acpw) S 1 1 1 0\n")
    from acpw.export import detect_current_session

    with Store(home / "acpw.db") as store:
        assert detect_current_session(store, cwd=str(proj), env={}, proc_root=fake_proc, start_ppid=50002) == "acpw-1"

    # 3. 普通终端（不在 acpw 进程树中）默认导当前目录最近活跃会话 acpw-2
    monkeypatch.setattr("acpw.cli.detect_current_session", lambda *_a, **_kw: None)
    assert cli.main(["export", "--home", str(home)]) == 0
    out_latest = capsys.readouterr().out
    assert "session: `acpw-2`" in out_latest
    assert "另一条会话的消息" in out_latest
    assert "另一条会话的回复" in out_latest

    # 4. --all 扫描全库；--cwd 可收窄；--json 带稳定元信息
    assert cli.main(["export", "--home", str(home), "--all", "--user-only", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["range"] == {
        "since": None,
        "until": None,
        "timezone": payload["range"]["timezone"],
        "label": "all messages",
    }
    assert isinstance(payload["generated_at"], float)
    assert [s["vsid"] for s in payload["sessions"]] == ["acpw-1", "acpw-2", "acpw-3"]
    assert all(m["role"] == "user" for s in payload["sessions"] for m in s["messages"])
    assert [m["n"] for s in payload["sessions"] for m in s["messages"]] == [1, 2, 3, 4]

    assert (
        cli.main(["export", "--home", str(home), "--all", "--cwd", str(proj), "--user-only", "--json"]) == 0
    )
    narrowed = json.loads(capsys.readouterr().out)
    assert [s["vsid"] for s in narrowed["sessions"]] == ["acpw-1", "acpw-2"]

    # 5. 按别名 ID 导出 + --days 过滤 + -o 写文件
    out_file = tmp_path / "exports" / "recent.md"
    assert cli.main(["export", "acpw-1-alias", "--home", str(home), "--days", "3", "-o", str(out_file)]) == 0
    summary = capsys.readouterr().out
    assert "exported 1 session(s)" in summary
    text = out_file.read_text(encoding="utf-8")
    assert "多行要求\n第二行细节" in text
    assert "第一句用户要求" not in text

    # 6. 参数互斥与非法值校验
    assert cli.main(["export", "acpw-1", "--all", "--home", str(home)]) == 2
    assert "cannot combine" in capsys.readouterr().err
    assert cli.main(["export", "--days", "-1", "--home", str(home)]) == 2
    assert "non-negative" in capsys.readouterr().err
    assert cli.main(["export", "--days", "3", "--since", "today", "--home", str(home)]) == 2
    assert "cannot combine --days" in capsys.readouterr().err
    assert cli.main(["export", "--since", "not-a-date", "--home", str(home)]) == 2
    assert "invalid --since" in capsys.readouterr().err
    assert cli.main(["export", "--since", "tomorrow", "--until", "today", "--home", str(home)]) == 2
    assert "earlier than" in capsys.readouterr().err
    assert cli.main(["export", "acpw-999", "--home", str(home)]) == 1
    assert "unknown session" in capsys.readouterr().err


def test_export_since_until_range_and_empty_json(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    """--since/--until 使用本地半开区间；空 JSON 仍合法且退出码 0，助记别名 --after/--before 可用。"""
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    proj.mkdir()

    with Store(home / "acpw.db") as store:
        store.add_session("acpw-20", str(proj))
        store.add_message("acpw-20", 1, "user", "昨天的消息")
        store.add_message("acpw-20", 2, "user", "今天的消息")
        store._db.execute(
            "UPDATE messages SET ts = ? WHERE vsid = 'acpw-20' AND text = '昨天的消息'",
            (time.time() - 36 * 3600,),
        )
        store._db.commit()

    monkeypatch.chdir(proj)
    monkeypatch.setattr("acpw.cli.detect_current_session", lambda *_a, **_kw: None)

    # 今天 00:00 <= ts < 明天 00:00
    assert (
        cli.main(
            ["export", "--home", str(home), "--user-only", "--since", "today", "--until", "tomorrow", "--json"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert [m["text"] for s in payload["sessions"] for m in s["messages"]] == ["今天的消息"]
    assert payload["range"]["label"] == time.strftime("%Y-%m-%d")
    assert payload["range"]["since"] is not None
    assert payload["range"]["until"] > payload["range"]["since"]
    assert payload["range"]["timezone"]

    # --until 为开区间：今天 00:00 之前只包含昨天的消息
    assert cli.main(["export", "--home", str(home), "--user-only", "--until", "today", "--json"]) == 0
    only_old = json.loads(capsys.readouterr().out)
    assert [m["text"] for s in only_old["sessions"] for m in s["messages"]] == ["昨天的消息"]

    # 助记别名
    assert cli.main(["export", "--home", str(home), "--user-only", "--after", "today", "--before", "tomorrow"]) == 0
    alias_out = capsys.readouterr().out
    assert "今天的消息" in alias_out
    assert "昨天的消息" not in alias_out

    # 空结果：JSON 合法且退出码 0，Markdown 仍报错
    assert cli.main(["export", "--home", str(home), "--since", "tomorrow", "--json"]) == 0
    empty = json.loads(capsys.readouterr().out)
    assert empty["sessions"] == []
    assert empty["range"]["label"].startswith("since ")
    assert cli.main(["export", "--home", str(home), "--since", "tomorrow"]) == 1
    assert "no messages found" in capsys.readouterr().err


def test_export_help_documents_ranges_and_examples(capsys: Any) -> None:
    """export -h 必须写清时间格式、半开区间、--all 作用域与可复制示例。"""
    with pytest.raises(SystemExit) as exc:
        cli.main(["export", "-h"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    for expected in (
        "--since",
        "--until",
        "--after",
        "--before",
        "--all",
        "half-open",
        "YYYY-MM-DD",
        "acpw export --all --since today --until tomorrow --json",
        "schema_version",
    ):
        assert expected in text


def test_export_stop_reason_and_assistant_chars(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    """acpw export 透出 turns.stop_reason（突出 cancelled）并支持 --assistant-chars 截断助手回复。"""
    home = tmp_path / "home"
    proj = tmp_path / "proj"
    proj.mkdir()

    long_user = "U" * 80
    long_reply = "A" * 100
    short_reply = "简短回复"

    with Store(home / "acpw.db") as store:
        store.add_session("acpw-10", str(proj))
        # turn 1: 正常结束，含长用户消息和长助手回复
        store.add_message("acpw-10", 1, "user", long_user)
        store.add_message("acpw-10", 1, "assistant", long_reply)
        store.record_turn("acpw-10", 1, "end_turn")
        # turn 2: 被打断，已有部分助手回复
        store.add_message("acpw-10", 2, "user", "半途打断的要求")
        store.add_message("acpw-10", 2, "assistant", short_reply)
        store.record_turn("acpw-10", 2, "cancelled")
        # turn 3: 极快打断，尚无助手文本（多行用户消息）
        store.add_message("acpw-10", 3, "user", "第一行\n第二行被打断")
        store.record_turn("acpw-10", 3, "cancelled")
        # turn 4: 无 turns 记录（遗留/进行中）
        store.add_message("acpw-10", 4, "user", "尚未落 turns")
        store.touch("acpw-10", "agy", 43001, client_name="codeg")

    monkeypatch.chdir(proj)
    monkeypatch.setattr("acpw.cli.detect_current_session", lambda *_a, **_kw: None)

    # 1. 完整 Markdown + --assistant-chars 20
    assert cli.main(["export", "--home", str(home), "--assistant-chars", "20"]) == 0
    md = capsys.readouterr().out
    # 正常 end_turn 不加噪音，用户长消息不截断，助手长回复截断，短回复不截断
    assert "[end_turn]" not in md
    assert long_user in md
    assert f"{'A' * 20}… [truncated, 100 chars total]" in md
    assert long_reply not in md
    assert short_reply in md
    # turn 2 有 assistant：仅 Assistant 标题带 [cancelled]，User 标题不重复带
    assert "### #2 User · " in md
    assert "### #2 User · " in md and "[cancelled]" not in next(
        line for line in md.splitlines() if line.startswith("### #2 User · ")
    )
    assert any(line.startswith("### #2 Assistant · ") and line.endswith(" [cancelled]") for line in md.splitlines())
    # turn 3 无 assistant：User 标题带 [cancelled]
    assert any(line.startswith("### #3 User · ") and line.endswith(" [cancelled]") for line in md.splitlines())
    # turn 4 无 turns 记录：不带异常标签
    assert any(line.startswith("### #4 User · ") and not line.endswith("]") for line in md.splitlines())

    # 2. --user-only Markdown 透出 [cancelled]（单行与多行），正常 turn 不带噪音
    assert cli.main(["export", "--home", str(home), "--user-only"]) == 0
    user_md = capsys.readouterr().out
    assert "[end_turn]" not in user_md
    assert "] [cancelled] 半途打断的要求" in user_md
    assert any(line.startswith("#3 [") and line.endswith("] [cancelled]") for line in user_md.splitlines())
    assert "第一行\n第二行被打断" in user_md
    assert any(line.startswith("#4 [") and line.endswith("] 尚未落 turns") for line in user_md.splitlines())

    # 3. --json + --assistant-chars 20 透出 stop_reason 与截断元信息
    assert cli.main(["export", "--home", str(home), "--json", "--assistant-chars", "20"]) == 0
    payload = json.loads(capsys.readouterr().out)
    msgs = payload["sessions"][0]["messages"]
    assert [m["stop_reason"] for m in msgs] == ["end_turn", "end_turn", "cancelled", "cancelled", "cancelled", None]
    # turn 1 user 未截断
    assert msgs[0]["text"] == long_user
    assert "truncated" not in msgs[0]
    # turn 1 assistant 被截断
    assert msgs[1]["text"] == f"{'A' * 20}… [truncated, 100 chars total]"
    assert msgs[1]["truncated"] is True
    assert msgs[1]["total_chars"] == 100
    # turn 2 assistant 未超限，不截断
    assert msgs[3]["text"] == short_reply
    assert "truncated" not in msgs[3]

    # 4. 非法参数校验
    assert cli.main(["export", "--home", str(home), "--assistant-chars", "0"]) == 2
    assert "positive integer" in capsys.readouterr().err
    assert cli.main(["export", "--home", str(home), "--assistant-chars", "-10"]) == 2
    assert "positive integer" in capsys.readouterr().err
    assert cli.main(["export", "--home", str(home), "--user-only", "--assistant-chars", "50"]) == 2
    assert "cannot combine" in capsys.readouterr().err


def test_acp_ignores_unknown_startup_args_and_forwards_append_prompt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Orca 等客户端可能追加 acpw 尚未识别的参数：必须容忍，并把 append prompt 文件路径透传。"""
    prompt = tmp_path / "orca-instructions.md"
    prompt.write_text("ORCA RULES\n", encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_acp(backend: str | None, home: str | None, append: str | None = None) -> int:
        seen["backend"] = backend
        seen["append"] = append
        return 0

    monkeypatch.setattr(cli, "_acp", fake_acp)
    assert cli.main(["acp", "--brand-new-flag", "value", "--append-system-prompt-file", str(prompt)]) == 0
    assert seen["append"] == str(prompt)
    assert "ignoring unknown arguments" in capsys.readouterr().err


def test_read_append_system_prompt_handles_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._read_append_system_prompt(None) is None
    assert cli._read_append_system_prompt(str(tmp_path / "missing.md")) is None
    assert "cannot read --append-system-prompt-file" in capsys.readouterr().err
