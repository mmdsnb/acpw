from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from acp import PROTOCOL_VERSION, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    TextContentBlock,
)

SUMMARY_PARTS = ["摘要：", "之前处理了任务 A 和 B。"]


class CompactingAgent:
    """prompt "compact" 时发结构化压缩事件；"die" 且无状态文件时模拟后端崩溃。"""

    def __init__(self) -> None:
        self._n = 0
        self._declared = False

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        session = getattr(client_capabilities, "session", None)
        self._declared = getattr(session, "compaction", None) is not None
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
            agent_info=Implementation(name="compacting-agent", version="0.1.0"),
        )

    async def new_session(self, cwd, **kw):
        self._n += 1
        return NewSessionResponse(session_id=f"cmp-{self._n}")

    async def prompt(self, session_id, prompt, **kw):
        text = "".join(b.text for b in prompt if getattr(b, "type", None) == "text")
        sink = os.environ.get("PROMPT_SINK")
        if sink:
            with Path(sink).open("a") as fh:
                fh.write(f"---8<---\n{text}\n")

        state = os.environ.get("DIE_STATE")
        if text == "die" and state and not Path(state).exists():
            Path(state).write_text("crashed")
            await self._conn.session_update(
                session_id, AgentMessageChunk(content=TextContentBlock(text="about to die"))
            )
            await asyncio.sleep(0.05)
            os._exit(1)

        if text == "compact":
            if self._declared:
                await self._conn.session_update(
                    session_id, SessionUpdateCompactionUpdate(compaction_id="cmp_1", status="in_progress")
                )
                for part in SUMMARY_PARTS:
                    await self._conn.session_update(
                        session_id,
                        SessionUpdateCompactionSummaryChunk(compaction_id="cmp_1", content=TextContentBlock(text=part)),
                    )
                await self._conn.session_update(
                    session_id, SessionUpdateCompactionUpdate(compaction_id="cmp_1", status="completed")
                )
            else:
                await self._conn.session_update(
                    session_id, AgentMessageChunk(content=TextContentBlock(text="compaction happened (undeclared)"))
                )
            await self._conn.session_update(session_id, AgentMessageChunk(content=TextContentBlock(text="compacted")))
        else:
            await self._conn.session_update(session_id, AgentMessageChunk(content=TextContentBlock(text=f"ok: {text}")))
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(run_agent(CompactingAgent()))
    sys.exit(0)
