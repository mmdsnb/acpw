# ACPW

[![CI](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml/badge.svg)](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An [Agent Client Protocol](https://agentclientprotocol.com) session-keeping proxy: **switch the actual agent behind the scenes right from the client's model dropdown.**

- **One session, many backends**: the client sees a single agent and a single session; behind it you can attach opencode, qoder, or any ACP stdio agent.
- **Picking a model = picking a backend**: ACPW merges every backend's models into one dropdown (`opencode / xxx`, `qoder / yyy`). Selecting a model from another backend switches to it before the next turn, carrying the history over.
- **Turns don't break mid-way**: when a backend crashes or runs out of quota, the turn ends `cancelled`; the next turn rebuilds the context on a new backend and continues under the same session id.

[中文](README.md)

## Quick start

Requires Python >= 3.11.

```bash
uv tool install acpw        # or: pipx install acpw / pip install acpw
uv tool install git+https://github.com/mmdsnb/acpw   # install from GitHub source (tracks main; needs git)

acpw backend add opencode opencode acp
acpw backend add qoder qoder --acp
acpw check opencode acp     # handshake + session/new + model probe; no prompt, no quota spent
```

When the backend runs on another machine (e.g. an agent over ssh), add `-r`: ACPW then also bridges
**this** machine's filesystem and terminal to the remote agent over MCP (both tunnel ports are allocated
dynamically; the URL only lives in the acpw process memory):

```bash
acpw backend add -r agy ssh user@host "bash -lc 'agy acp'"   # login shell; ssh host inferred
```

Verify before registering (handshake + session/new + model probe, bridge included; writes no config,
sends no prompt):

```bash
acpw check -r ssh user@host "bash -lc 'agy acp'"
```

Pass the remote command as **one** argv element (double quotes locally, single quotes inside): ssh joins
arguments with spaces and does not re-quote, so forms like `ssh -lc user@host "agy acp"` fall apart remotely.
Connection options such as `-p` and `-l` go before the host and are reused by the bridge tunnel.

Register it as an agent in any ACP-capable client:

```json
{ "command": "acpw", "args": ["acp"] }
```

The model dropdown then lists models from all backends:

```
opencode / opencode/DeepSeek V4.1 Flash Free
opencode / opencode/Flint 40B Free
qoder / Qwen3.8-Flash
qoder / DeepSeek-V4-Pro
```

Values are encoded as `backend/model-id` (split on the first `/`). Picking another model of the same backend just changes the model; picking one from another backend switches backends.

For HTTP transport use `acpw http --port 8000` (endpoint `/acp`).

## How it works

```mermaid
flowchart LR
    C["ACP client<br/>one agent · one session<br/>model dropdown = backend/model"]
    P["acpw"]
    A["Backend A<br/>opencode acp"]
    B["Backend B<br/>qoder --acp"]
    C -->|prompt / pick model| P
    P -->|active| A
    P -.->|switch backend, hand off history| B
```

- The client only sees a virtual session `acpw-N`; real backend sessionIds stay in an internal map.
- Switching happens only at turn boundaries. If a backend dies mid-turn, that turn returns `cancelled` with a note and the next turn rebuilds; file changes stay in the workspace.
- Rebuild injects the history as one silent prompt (latest compaction summary + tail, or full history when no compaction), relying on nothing beyond basic session/prompt.
- Backends registered with `-r` get a `front` MCP server on every session: an in-process HTTP server
  (`127.0.0.1:0`) plus an `ssh -R 0:127.0.0.1:<port>` reverse tunnel exposing this machine's
  `fs_read` / `fs_write` / `fs_list` / `shell`. The bridge lives and dies with the acpw process and is
  re-injected after rebuilds/switches; if the tunnel cannot start it only logs a warning and the session
  is still created.
- Messages live in SQLite. `acpw status` lists sessions (title when present); `acpw clean --days 30` removes exited sessions idle for 30+ days.

## Support scope

Any ACP stdio agent works: register with `acpw backend add`, verify with `acpw check`. Tested with opencode and qoder.

The only required capabilities are `initialize` / `session/new` / `session/prompt` / `session/update`. Missing extras degrade gracefully:

- no `category=model` option → no merged dropdown, pinned to one backend
- no `compaction_update` → handoff falls back to full history
- no `session/delete` → probe sessions may linger (harmless)

**Not required**: `session/load`, `session/resume`, `session/fork`.

Limitations: one proxy process drives one backend at a time (shared by all virtual sessions); no mid-turn migration (that turn `cancelled`, the next continues); no automatic failover — switching is initiated from the client.

## Environment variables

| Variable | Purpose |
|---|---|
| `ACPW_HOME` | Data directory, defaults to `$XDG_DATA_HOME/acpw`; SQLite file is `acpw.db` |
| `ACPW_CONFIG` | Backend config path, defaults to `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | Enable SDK debug logging on stderr |
| `ACPW_REQUEST_TIMEOUT` | Timeout in seconds for non-prompt backend requests, default `120`; on timeout the backend is killed |
| `ACPW_STALL_TIMEOUT` | Tolerated backend silence during a turn, default `600`; on timeout the backend is killed and the turn ends `cancelled` |
| `ACPW_HANDOFF_MAX_CHARS` | Max characters of handoff text injected on rebuild/switch, default `120000`; the oldest content is truncated |
| `ACPW_BRIDGE_RPC_TIMEOUT` | Seconds to wait for a bridged tool call to be served by the client's capabilities (including human approval), default `25` |

Backend credentials go through the backend's own environment variables — ACPW passes the environment through untouched.

## License

[MIT](LICENSE)
