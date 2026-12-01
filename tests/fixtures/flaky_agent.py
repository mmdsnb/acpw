from __future__ import annotations

import asyncio
import os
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


class FlakyAgent:
    """首次 prompt 时模拟额度耗尽直接退出，之后再起来则正常应答。"""

    def __init__(self) -> None:
        self._n = 0

    def on_connect(self, conn) -> None:
        self._conn = conn

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(),
            agent_info=Implementation(name="flaky-agent", version="0.1.0"),
        )

    async def new_session(self, cwd, **kw):
        self._n += 1
        return NewSessionResponse(session_id=f"flaky-{self._n}")

    async def prompt(self, session_id, prompt, **kw):
        text = "".join(b.text for b in prompt if getattr(b, "type", None) == "text")
        state = Path(os.environ["FLAKY_STATE"])
        if not state.exists():
            state.write_text("crashed")
            await self._conn.session_update(
                session_id, AgentMessageChunk(content=TextContentBlock(text="about to die"))
            )
            await asyncio.sleep(0.05)
            os._exit(1)
        await self._conn.session_update(session_id, AgentMessageChunk(content=TextContentBlock(text=f"ok: {text}")))
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(run_agent(FlakyAgent()))
