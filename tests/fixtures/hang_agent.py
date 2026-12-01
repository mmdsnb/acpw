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
    TextContentBlock,
)


class HangAgent:
    """prompt "hang" 静默挂起；prompt "die" 崩溃；HANG_SESSION_STATE 存在时 new_session 挂起。"""

    def __init__(self) -> None:
        self._n = 0

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
            agent_info=Implementation(name="hang-agent", version="0.1.0"),
        )

    async def new_session(self, cwd, **kw):
        state = os.environ.get("HANG_SESSION_STATE")
        if state and Path(state).exists():
            await asyncio.sleep(3600)
        self._n += 1
        return NewSessionResponse(session_id=f"hang-{self._n}")

    async def prompt(self, session_id, prompt, **kw):
        text = "".join(b.text for b in prompt if getattr(b, "type", None) == "text")
        if text == "hang":
            await asyncio.sleep(3600)
        if text == "die":
            Path(os.environ["DIE_STATE"]).write_text("crashed")
            os._exit(1)
        await self._conn.session_update(session_id, AgentMessageChunk(content=TextContentBlock(text=f"ok: {text}")))
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(run_agent(HangAgent()))
    sys.exit(0)
