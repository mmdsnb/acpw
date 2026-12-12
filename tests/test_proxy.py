from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    ClientSessionCapabilities,
    CompactionCapabilities,
    Implementation,
    RequestPermissionResponse,
    TextContentBlock,
)

from acpw.config import Backend, save_backends
from acpw.store import Store

FIXTURES = Path(__file__).parent / "fixtures"


class ProbeClient:
    def __init__(self, conn: Any = None) -> None:
        self.conn = conn
        self.updates: list[Any] = []

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def session_update(self, session_id: str, update: Any, **kw: Any) -> None:
        self.updates.append(update)

    async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kw: Any):
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=options[0].option_id))


def through_proxy(
    script: Path,
    home: Path,
    body: Callable[[Any, ProbeClient], Awaitable[Any]],
    extra_env: dict[str, str] | None = None,
    caps: ClientCapabilities | None = None,
) -> Any:
    return through_proxy_multi(
        [Backend("test", [sys.executable, str(script)])], home, body, extra_env=extra_env, caps=caps
    )


def through_proxy_multi(
    backends: list[Backend],
    home: Path,
    body: Callable[[Any, ProbeClient], Awaitable[Any]],
    extra_env: dict[str, str] | None = None,
    caps: ClientCapabilities | None = None,
) -> Any:
    client = ProbeClient()
    cfg = home / "config.toml"
    save_backends(cfg, backends)

    async def run() -> Any:
        env = {"ACPW_HOME": str(home), "ACPW_CONFIG": str(cfg), **(extra_env or {})}
        async with spawn_agent_process(
            lambda _c: client,
            sys.executable,
            "-m",
            "acpw",
            "acp",
            env=env,
            transport_kwargs={"stderr": None},
        ) as (conn, _proc):
            await conn.initialize(
                PROTOCOL_VERSION, caps or ClientCapabilities(), Implementation(name="probe", version="0")
            )
            return await body(conn, client)

    return asyncio.run(run())


def model_backends() -> list[Backend]:
    return [
        Backend("a", [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "a1,a2"]),
        Backend("b", [sys.executable, str(FIXTURES / "echo_agent.py"), "--models", "b1,b2"]),
    ]


def caps_with_compaction() -> ClientCapabilities:
    return ClientCapabilities(session=ClientSessionCapabilities(compaction=CompactionCapabilities()))


def updates_of(client: ProbeClient, kind: str) -> list[Any]:
    return [u for u in client.updates if getattr(u, "session_update", None) == kind]


def texts(client: ProbeClient) -> list[str]:
    out = []
    for u in client.updates:
        content = getattr(u, "content", None)
        if content is not None and getattr(content, "type", None) == "text":
            out.append(content.text)
    return out


def test_passthrough(tmp_path: Path) -> None:
    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        resp = await conn.prompt(session.session_id, [TextContentBlock(text="hi")])
        return session.session_id, resp, list(client.updates)

    sid, resp, updates = through_proxy(FIXTURES / "echo_agent.py", tmp_path, body)

    assert sid.startswith("acpw-")
    assert resp.stop_reason == "end_turn"
    kinds = [u.session_update for u in updates]
    assert "agent_message_chunk" in kinds
    assert "tool_call" in kinds
    assert "tool_call_update" in kinds

    store = Store(tmp_path / "acpw.db")
    assert store.get_setting("last_backend") == "test"
    assert [row[0] for row in store.activity()] == [sid]
    store.close()


def test_backend_death_closes_turn(tmp_path: Path) -> None:
    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        resp = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="hi")]), timeout=15)
        return session.session_id, resp, list(client.updates)

    sid, resp, updates = through_proxy(
        FIXTURES / "flaky_agent.py", tmp_path, body, {"FLAKY_STATE": str(tmp_path / "s")}
    )

    assert resp.stop_reason == "cancelled"
    client = ProbeClient()
    client.updates = updates
    assert any("中断" in t for t in texts(client))
    assert sid.startswith("acpw-")


def test_rebuild_after_death(tmp_path: Path) -> None:
    """核心承诺：后端死亡后，下一次 prompt 在全新后端上继续，客户端只看到一个会话。"""

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        first = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="one")]), timeout=15)
        second = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="two")]), timeout=15)
        return first, second, session.session_id, list(client.updates)

    first, second, sid, updates = through_proxy(
        FIXTURES / "flaky_agent.py", tmp_path, body, {"FLAKY_STATE": str(tmp_path / "s")}
    )

    assert first.stop_reason == "cancelled"
    assert second.stop_reason == "end_turn"
    assert sid == "acpw-1"
    client = ProbeClient()
    client.updates = updates
    assert any(t.startswith("ok: ") and t.endswith("two") for t in texts(client))

    history = Store(tmp_path / "acpw.db").history("acpw-1")
    assert ("user", "one") in history
    assert any(role == "assistant" and text.startswith("ok: ") and text.endswith("two") for role, text in history)


def test_model_options_aggregate_across_backends(tmp_path: Path) -> None:
    """前端只看到一个模型选择器，值编码为 backend/model，显示名带后端前缀。"""

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        # 其它后端的模型目录在后台探测，完成后通过 config_option_update 推送完整菜单
        for _ in range(400):
            menus = [
                m
                for u in client.updates
                if getattr(u, "session_update", None) == "config_option_update"
                for m in [next((o for o in u.config_options if getattr(o, "category", None) == "model"), None)]
                if m is not None
            ]
            if menus and any(o.value == "b/b2" for o in menus[-1].options):
                return session.session_id, menus[-1]
            await asyncio.sleep(0.05)
        raise AssertionError("background model probe never published the aggregated menu")

    sid, model = through_proxy_multi(model_backends(), tmp_path, body)

    assert [o.value for o in model.options] == ["a/a1", "a/a2", "b/b1", "b/b2"]
    assert model.options[-1].name == "b / B2"
    assert model.current_value == "a/a1"
    assert sid.startswith("acpw-")


def test_set_model_same_and_cross_backend(tmp_path: Path) -> None:
    """同后端切模型直接转发；跨后端选择触发切换，后续 turn 落在新后端。"""

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        same = await conn.set_config_option(config_id="model", session_id=session.session_id, value="a/a2")
        crossed = await conn.set_config_option(config_id="model", session_id=session.session_id, value="b/b2")
        resp = await conn.prompt(session.session_id, [TextContentBlock(text="hi")])
        return session.session_id, same, crossed, resp, list(client.updates)

    sid, same, crossed, resp, updates = through_proxy_multi(model_backends(), tmp_path, body)

    def current(resp: Any) -> str:
        model = next(o for o in resp.config_options if getattr(o, "category", None) == "model")
        return model.current_value

    assert current(same) == "a/a2"
    assert current(crossed) == "b/b2"
    assert resp.stop_reason == "end_turn"
    client = ProbeClient()
    client.updates = updates
    assert "echo: hi" in texts(client)

    store = Store(tmp_path / "acpw.db")
    assert store.get_setting("last_backend") == "b"
    assert store.model_choice(sid, "a") == "a2"
    assert store.model_choice(sid, "b") == "b2"
    assert store.activity()[0][1] == "b"
    store.close()


def test_silent_backend_is_killed(tmp_path: Path) -> None:
    """turn 内后端长时间没有任何 update：看门狗杀进程，本轮 cancelled，下次 prompt 重建。"""

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        first = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="hang")]), timeout=20)
        second = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="hi")]), timeout=20)
        return session.session_id, first, second, list(client.updates)

    sid, first, second, updates = through_proxy(
        FIXTURES / "hang_agent.py", tmp_path, body, {"ACPW_STALL_TIMEOUT": "1"}
    )

    assert first.stop_reason == "cancelled"
    assert second.stop_reason == "end_turn"
    client = ProbeClient()
    client.updates = updates
    assert any("中断" in t for t in texts(client))
    assert any(t.startswith("ok: ") and t.endswith("hi") for t in texts(client))
    assert sid == "acpw-1"


def test_request_timeout_kills_backend_during_rebuild(tmp_path: Path) -> None:
    """重建会话时后端 new_session 无响应：请求超时杀掉进程，本轮 cancelled。"""
    state = tmp_path / "hang-session"

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="die")]), timeout=15)
        state.write_text("1")
        resp = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="hi")]), timeout=15)
        return session.session_id, resp

    sid, resp = through_proxy(
        FIXTURES / "hang_agent.py",
        tmp_path,
        body,
        {"DIE_STATE": str(tmp_path / "dead"), "HANG_SESSION_STATE": str(state), "ACPW_REQUEST_TIMEOUT": "1"},
    )

    assert resp.stop_reason == "cancelled"
    assert sid == "acpw-1"


def test_set_title_persists(tmp_path: Path) -> None:
    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        return session.session_id, await conn.set_session_title(session.session_id, "  My chat  ")

    sid, resp = through_proxy(FIXTURES / "echo_agent.py", tmp_path, body)

    assert resp.title == "My chat"
    store = Store(tmp_path / "acpw.db")
    assert store.get_title(sid) == "My chat"
    store.close()


def test_store_roundtrip(tmp_path: Path) -> None:
    store = Store(tmp_path / "x.db")
    store.add_session("acpw-1", str(tmp_path))
    store.add_message("acpw-1", 1, "user", "a")
    store.add_message("acpw-1", 1, "assistant", "b")
    store.record_turn("acpw-1", 1, "end_turn")

    assert store.history("acpw-1") == [("user", "a"), ("assistant", "b")]
    assert store.last_turn("acpw-1") == 1
    assert store.first_user_text("acpw-1") == "a"
    assert store.get_title("acpw-1") is None
    store.set_title("acpw-1", "名")
    assert store.get_title("acpw-1") == "名"
    store.close()


def test_store_compaction_patches(tmp_path: Path) -> None:
    store = Store(tmp_path / "c.db")
    store.add_message("acpw-1", 1, "user", "old")
    store.apply_compaction("acpw-1", "cmp_1", status="in_progress")
    store.apply_compaction("acpw-1", "cmp_1", chunk="摘要A")
    store.apply_compaction("acpw-1", "cmp_1", chunk="摘要B")
    assert store.latest_completed("acpw-1") is None

    store.apply_compaction("acpw-1", "cmp_1", status="completed")
    store.add_message("acpw-1", 2, "user", "new")
    assert store.latest_completed("acpw-1") == ("摘要A摘要B", 1)
    assert store.history("acpw-1", after_id=1) == [("user", "new")]

    kinds = [(kind, payload[0] if kind == "message" else payload[0]) for kind, payload in store.timeline("acpw-1")]
    assert kinds == [("message", "user"), ("compaction", "cmp_1"), ("message", "user")]
    store.close()


def test_compaction_mirrored_even_if_client_undeclared(tmp_path: Path) -> None:
    """acpw 对后端强制声明 compaction，客户端没声明时只落库不转发。"""

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        resp = await conn.prompt(session.session_id, [TextContentBlock(text="compact")])
        return session.session_id, resp, list(client.updates)

    sid, resp, updates = through_proxy(FIXTURES / "compacting_agent.py", tmp_path, body)

    assert resp.stop_reason == "end_turn"
    kinds = [u.session_update for u in updates]
    assert "compaction_update" not in kinds
    assert "compaction_summary_chunk" not in kinds
    client = ProbeClient()
    client.updates = updates
    assert "compacted" in texts(client)
    assert "compaction happened (undeclared)" not in texts(client)

    store = Store(tmp_path / "acpw.db")
    assert store.latest_completed(sid) == ("摘要：之前处理了任务 A 和 B。", 1)
    store.close()


def test_compaction_forwarded_when_client_declares(tmp_path: Path) -> None:
    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        await conn.prompt(session.session_id, [TextContentBlock(text="compact")])
        return list(client.updates)

    updates = through_proxy(FIXTURES / "compacting_agent.py", tmp_path, body, caps=caps_with_compaction())
    client = ProbeClient()
    client.updates = updates

    compactions = updates_of(client, "compaction_update")
    assert [u.status for u in compactions] == ["in_progress", "completed"]
    assert len(updates_of(client, "compaction_summary_chunk")) == 2


def test_replay_timeline_includes_compaction(tmp_path: Path) -> None:
    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        await conn.prompt(session.session_id, [TextContentBlock(text="compact")])
        mark = len(client.updates)
        await conn.load_session(cwd=str(tmp_path), session_id=session.session_id)
        return session.session_id, mark, list(client.updates)

    sid, mark, updates = through_proxy(FIXTURES / "compacting_agent.py", tmp_path, body, caps=caps_with_compaction())
    client = ProbeClient()
    client.updates = updates[mark:]

    replayed = [u.session_update for u in client.updates]
    assert replayed == ["user_message_chunk", "compaction_update", "agent_message_chunk"]
    assert client.updates[0].content.text == "compact"
    assert client.updates[1].summary[0].text == "摘要：之前处理了任务 A 和 B。"
    assert client.updates[2].content.text == "compacted"
    assert sid == "acpw-1"


def test_handoff_uses_summary_plus_tail(tmp_path: Path) -> None:
    """压缩过后后端死亡：新后端收到的交接是摘要+锚点之后的对话，而不是全量历史。"""
    sink = tmp_path / "prompts.txt"

    async def body(conn: Any, client: ProbeClient):
        session = await conn.new_session(cwd=str(tmp_path))
        await conn.prompt(session.session_id, [TextContentBlock(text="compact")])
        await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="die")]), timeout=15)
        second = await asyncio.wait_for(conn.prompt(session.session_id, [TextContentBlock(text="three")]), timeout=15)
        return session.session_id, second, list(client.updates)

    sid, second, updates = through_proxy(
        FIXTURES / "compacting_agent.py",
        tmp_path,
        body,
        {"PROMPT_SINK": str(sink), "DIE_STATE": str(tmp_path / "dead")},
    )

    assert second.stop_reason == "end_turn"
    client = ProbeClient()
    client.updates = updates
    reply_texts = texts(client)
    assert any(t.startswith("ok: ") and t.endswith("three") for t in reply_texts)

    entries = sink.read_text().split("---8<---\n")
    handoff = [e for e in entries if "你正在接续" in e]
    assert len(handoff) == 1
    assert "【历史压缩摘要】" in handoff[0]
    assert "摘要：之前处理了任务 A 和 B。" in handoff[0]
    assert "【压缩之后的对话】" in handoff[0]
    assert "助手: compacted" in handoff[0]
    assert "用户: die" in handoff[0]
    assert "用户: compact" not in handoff[0]
    assert handoff[0].strip().endswith("three")


def test_acp_ignores_unknown_launch_args_and_accepts_append_prompt_file_end_to_end(tmp_path: Path) -> None:
    """模拟 Orca 启动 acpw：额外的未知参数只告警，--append-system-prompt-file 不影响主链路。"""
    cfg = tmp_path / "config.toml"
    save_backends(cfg, [Backend("test", [sys.executable, str(FIXTURES / "echo_agent.py")])])
    prompt_file = tmp_path / "orca-instructions.md"
    prompt_file.write_text("ORCA RULES", encoding="utf-8")
    client = ProbeClient()

    async def run() -> None:
        env = {"ACPW_HOME": str(tmp_path / "data"), "ACPW_CONFIG": str(cfg)}
        async with spawn_agent_process(
            lambda _c: client,
            sys.executable,
            "-m",
            "acpw",
            "acp",
            "--future-client-flag",
            "1",
            "--append-system-prompt-file",
            str(prompt_file),
            env=env,
            transport_kwargs={"stderr": None},
        ) as (conn, _proc):
            init = await conn.initialize(
                PROTOCOL_VERSION, ClientCapabilities(), Implementation(name="orca", version="0")
            )
            assert init.agent_info is not None and init.agent_info.name == "acpw"
            session = await conn.new_session(cwd=str(tmp_path))
            reply = await conn.prompt(session.session_id, [TextContentBlock(text="hello")])
            assert reply.stop_reason == "end_turn"

    asyncio.run(run())
