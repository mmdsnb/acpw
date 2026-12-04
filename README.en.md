# ACPW

[![PyPI](https://img.shields.io/pypi/v/acpw.svg)](https://pypi.org/project/acpw/)
[![CI](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml/badge.svg)](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**One session. Switch the AI agent behind it anytime.**

ACPW is a session-keeping proxy for the [Agent Client Protocol (ACP)](https://agentclientprotocol.com). It merges multiple ACP agents (OpenCode, Qoder, Antigravity, or any ACP CLI) behind a single endpoint—so switching backends feels just like picking another model, with your conversation context carried over automatically.

[中文](README.md)

---

## Why ACPW?

- **Pick a model, switch the agent**: Every backend's models appear in one unified picker. Choosing a model from another backend hot-swaps the agent and hands off your history seamlessly.
- **Keep going when quotas hit or agents crash**: Rate-limited or disconnected mid-task? Switch to another backend and continue in the exact same session without starting over.
- **Run remote agents on local files (`-r`)**: Add `-r` when registering an SSH backend and ACPW securely bridges your local filesystem and shell over an SSH reverse tunnel—no code syncing required.
- **Built-in proxy YOLO mode**: Even if an agent has no native auto-approve mode, ACPW provides a toggleable proxy-level YOLO mode that restores normal prompts the moment you switch back.
- **Works in any client via slash commands**: Use `/acpw:model`, `/acpw:mode`, `/acpw:rename`, and `/acpw:status` straight from chat, even in minimal clients without rich toolbars.

---

## 30-Second Quickstart

Requires Python 3.11+.

### 1. Install

```bash
uv tool install acpw        # or: pipx install acpw / pip install acpw
```

### 2. Add your backends

Register any ACP-compatible agents installed on your machine:

```bash
acpw backend add opencode opencode acp
acpw backend add qoder qoder --acp
```

> Want to verify a backend first? Run `acpw check opencode` (zero prompts sent, zero quota spent).

### 3. Connect your ACP client

Register ACPW as an agent in any ACP client (Zed, Toad, Octop, etc.):

```json
{ "command": "acpw", "args": ["acp"] }
```

That's it. Your model picker now shows every backend side by side:

```text
opencode / DeepSeek V4.1 Flash Free
opencode / Flint 40B Free
qoder / Qwen3.8-Flash
qoder / DeepSeek-V4-Pro
```

---

## Everyday Usage

### Slash Commands

All `/acpw:*` commands are handled locally—they **never enter conversation history, spend zero tokens**, and never shadow your backend's own commands:

| Command | What it does |
|---|---|
| `/acpw:status` | Show session ID, title, active backend, model, mode, and cwd |
| `/acpw:model [index\|backend\|keyword]` | List all models or switch model / hot-swap backend |
| `/acpw:mode [index\|mode\|yolo]` | List or switch session modes (`/acpw:mode yolo` enables auto-approve) |
| `/acpw:rename <new title>` | Rename the current session and sync the title to your client |

### Remote Agent with Local Workspace (`-r`)

When an agent lives on a remote host, pass `-r`:

```bash
acpw backend add -r agy ssh user@host "bash -lc 'agy acp'"
acpw check -r agy   # optional: verify handshake + local bridge
```

ACPW opens a reverse SSH tunnel automatically so the remote agent can safely read/write files and run commands on your local machine.

> Tip: keep the remote command as a single quoted argument (e.g. `"bash -lc 'agy acp'"`). SSH options like `-p` or `-l` placed before `host` are reused by the bridge tunnel automatically.

### Handy CLI Commands

```bash
acpw status                  # List sessions with backend, last-used model, state, and title
acpw backend list            # Show configured backends
acpw backend remove qoder    # Remove a backend
acpw http --port 8000        # Serve over Streamable HTTP (endpoint: /acp)
acpw clean --days 30         # Delete exited sessions idle for 30+ days
```

---

## How It Works

```mermaid
flowchart LR
    C["Your ACP Client<br/>one session · unified models"]
    P["ACPW Proxy<br/>keeps history · hands off context"]
    A["Backend A<br/>opencode acp"]
    B["Backend B<br/>qoder --acp"]
    C -->|chat / switch model| P
    P -->|active| A
    P -.->|hot-swap + handoff| B
```

- **One virtual session on the surface**: Messages and compaction summaries are persisted locally in SQLite and handed off automatically on switch or rebuild.
- **Safe boundaries**: Switching only happens between turns. If a backend dies mid-turn, the turn cancels cleanly, workspace edits stay intact, and the next turn rebuilds automatically.
- **Broad compatibility**: Works with any basic ACP stdio agent—no backend support for `session/load` or `session/resume` needed.

---

<details>
<summary><strong>Advanced Configuration & Environment Variables</strong></summary>

| Variable | Purpose | Default |
|---|---|---|
| `ACPW_HOME` | Data directory (stores `acpw.db`) | `$XDG_DATA_HOME/acpw` |
| `ACPW_CONFIG` | Backend config file path | `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | Set to any non-empty value for debug logs on stderr | Off |
| `ACPW_REQUEST_TIMEOUT` | Timeout (seconds) for non-prompt backend requests | `120` |
| `ACPW_STALL_TIMEOUT` | Max backend silence (seconds) during a turn before cancelling | `600` |
| `ACPW_HANDOFF_MAX_CHARS` | Max characters of history injected on switch/rebuild | `120000` |
| `ACPW_BRIDGE_RPC_TIMEOUT` | Timeout (seconds) waiting on bridged local client tool calls | `25` |

Backend credentials (API keys, etc.) come from your environment—ACPW passes the environment through untouched.

**Limitations**: A single `acpw` process drives one active backend at a time; switching is user-initiated rather than automatic failover.

</details>

## License

[MIT](LICENSE)
