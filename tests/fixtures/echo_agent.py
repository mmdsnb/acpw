from __future__ import annotations

import argparse
import asyncio
import sys

from acp import PROTOCOL_VERSION, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AllowedOutcome,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SetSessionConfigOptionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)


class EchoAgent:
    def __init__(self, models: list[str], current: str) -> None:
        self._models = models
        self._current = current
        self._n = 0

    def on_connect(self, conn) -> None:
        self._conn = conn

    def _options(self) -> list[SessionConfigOptionSelect]:
        return [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                type="select",
                current_value=self._current,
                options=[SessionConfigSelectOption(value=m, name=m.upper()) for m in self._models],
            )
        ]

    async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kw):
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(load_session=True),
            agent_info=Implementation(name="echo-agent", version="0.1.0"),
        )

    async def new_session(self, cwd, **kw):
        self._n += 1
        return NewSessionResponse(session_id=f"echo-{self._n}", config_options=self._options())

    async def set_config_option(self, config_id, session_id, value, **kw):
        if config_id == "model" and isinstance(value, str):
            if value not in self._models:
                raise ValueError(f"unknown model {value}")
            self._current = value
        return SetSessionConfigOptionResponse(config_options=self._options())

    async def prompt(self, session_id, prompt, **kw):
        text = "".join(b.text for b in prompt if getattr(b, "type", None) == "text")
        await self._conn.session_update(session_id, AgentMessageChunk(content=TextContentBlock(text=f"echo: {text}")))
        await self._conn.session_update(
            session_id, ToolCallStart(tool_call_id="c1", title="t", kind="execute", status="pending")
        )
        resp = await self._conn.request_permission(
            session_id,
            ToolCallUpdate(tool_call_id="c1"),
            [PermissionOption(option_id="allow", name="Allow", kind="allow_once")],
        )
        status = "completed" if isinstance(resp.outcome, AllowedOutcome) else "failed"
        await self._conn.session_update(session_id, ToolCallProgress(tool_call_id="c1", status=status))
        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="m1,m2")
    parser.add_argument("--current", default=None)
    args = parser.parse_args()
    models = [m for m in args.models.split(",") if m]
    asyncio.run(run_agent(EchoAgent(models, args.current or models[0])))
    sys.exit(0)
