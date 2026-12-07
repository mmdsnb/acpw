<p align="center">
  <img src="https://raw.githubusercontent.com/mmdsnb/acpw/main/assets/logo.png" alt="ACPW Logo" width="96" />
</p>

<h1 align="center">ACPW</h1>

<p align="center">
  <a href="https://pypi.org/project/acpw/"><img src="https://img.shields.io/pypi/v/acpw.svg" alt="PyPI" /></a>
  <a href="https://github.com/mmdsnb/acpw/actions/workflows/ci.yml"><img src="https://github.com/mmdsnb/acpw/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT" /></a>
</p>

An [Agent Client Protocol (ACP)](https://agentclientprotocol.com) session-keeping proxy: **one session, switch the AI agent behind it anytime.**

- **Pick a model = switch the agent**: Merge multiple ACP backends (OpenCode, Qoder, Antigravity, etc.) into one picker; choosing another backend hot-swaps and hands off context automatically.
- **Keep going across crashes & quota limits**: If a backend exits or hits rate limits, switch to another backend and continue the same session.
- **Remote agents on local files (`-r`, experimental)**: Add `-r` for SSH backends to bridge your local filesystem and shell over an SSH reverse tunnel when an agent cannot run locally.
- **Built-in YOLO & slash commands**: Proxy-level YOLO auto-approve for any backend, plus `/acpw:*` commands usable in any client.

[中文](README.md)

## Install

Requires Python >= 3.11.

```bash
uv tool install acpw                                 # or: pipx install acpw / pip install acpw
uv tool install git+https://github.com/mmdsnb/acpw   # install from GitHub source (latest main)
```

## Quick Start

### 1. Add backends

```bash
acpw backend add                                                # interactive wizard (add or edit, checks before saving)
acpw backend add opencode -c "opencode acp"
acpw backend add qoder -c "qoder --acp"
acpw backend add agy -c "agy acp" -x http://127.0.0.1:7890 -u "agy usage"
                                                                # set proxy (`-x 7890` works too) and optional quota command (`-u`, runs via sh -c)
acpw backend add opencode -c "opencode acp" -e KEY=VAL          # inject extra env vars (repeatable `-e`)
acpw backend add agy -r -c 'ssh user@host "bash -lc '\''agy acp'\''"'
                                                                # [Experimental] remote backend: bridges local fs/shell
```

> `-r` is **experimental** and intended only when an agent cannot run locally (if you only need network proxying, run the agent locally with `-x` instead). Pass the remote command as a single quoted argument (e.g. `"bash -lc 'agy acp'"`). SSH options like `-p` and `-l` before `host` are reused automatically. Under `-r`, client-injected `stdio` MCP servers and the agent's built-in tools still run on the remote host.

### 2. Check (optional)

Interactive `acpw backend add` checks connectivity before saving; you can also re-check configured backends anytime:

```bash
acpw check                                           # check all configured backends (inherits proxy/env)
acpw check opencode                                  # check one configured backend
```

### 3. Connect your ACP client

Configure ACPW in any ACP client (Zed, Toad, Octop, etc.):

```json
{ "command": "acpw", "args": ["acp"] }
```

## Slash Commands

| Command | Action |
|---|---|
| `/acpw:status` | Show session ID, title, backend, model, mode, and cwd |
| `/acpw:model [index\|backend\|keyword]` | List models, switch model, or hot-swap backend |
| `/acpw:mode [index\|mode\|yolo]` | List or switch modes (`/acpw:mode yolo` enables auto-approve) |
| `/acpw:rename <new title>` | Rename the current session and sync the title to the client |
| `/acpw:retry` | Roll back the last turn in context and resend the last user message |
| `/acpw:sync [all\|id\|index]` | List sessions or bind the current session to an existing one across clients (e.g. Toad ⇄ Zed) |
| `/acpw:usage [backend\|all]` | Show current session context usage and run the backend's `usage_cmd` with its proxy/env |
| `/acpw:export [--user-only] [--json] [path]` | Export the current session's full history to a file (default `/tmp/<id>.md`, not saved to history) |

## CLI

```bash
acpw status                  # Runtime overview (memory bars, spawned backends, sessions, DB size)
acpw usage [backend]         # Query quota/usage for backends with a usage command (inherits proxy/env)
acpw sessions                # List sessions (alias: `acpw ls`; highlights most active linked ID)
acpw sessions -a             # Also show each session's working directory (cwd)
acpw sessions acpw-24        # Inspect one session and its linked ID tree (canonical or alias)
acpw export                  # Export current session (auto-detected inside acpw, or latest in cwd; marks cancelled turns)
acpw export --user-only      # Export only user prompts (#n, timestamp & cancel tags, ideal for reflection/skills)
acpw export --assistant-chars 400  # Keep full user prompts and truncate assistant replies to 400 chars
acpw export --all -o all.md  # Export all sessions in cwd to a file (also supports --days N / --json / ID)
acpw backend list            # List configured backends
acpw backend remove qoder    # Remove a backend
acpw http --port 8000        # Serve over Streamable HTTP (endpoint: /acp)
acpw clean                   # Remove empty exited sessions
acpw clean -d 30             # Remove exited sessions idle for 30+ days
```

## How It Works

```mermaid
flowchart LR
    C["ACP Client<br/>one session · merged models"]
    P["ACPW"]
    A["Backend A<br/>opencode acp"]
    B["Backend B<br/>qoder --acp"]
    C -->|chat / switch model| P
    P -->|active| A
    P -.->|hot-swap + handoff| B
```

- Clients talk to a single virtual session; messages and compaction summaries live in local SQLite and are handed off on switch or rebuild.
- Switching happens only at turn boundaries; if a backend dies mid-turn, the turn cancels cleanly, local edits remain, and the next turn rebuilds automatically.
- Works with any basic ACP stdio agent—no backend support for `session/load` or `session/resume` required.

<details>
<summary><strong>Environment Variables & Limitations</strong></summary>

| Variable | Purpose | Default |
|---|---|---|
| `ACPW_HOME` | Data directory (contains `acpw.db`) | `$XDG_DATA_HOME/acpw` |
| `ACPW_CONFIG` | Backend config file path | `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | Enable debug logs on stderr | Off |
| `ACPW_REQUEST_TIMEOUT` | Timeout (seconds) for non-prompt backend requests | `120` |
| `ACPW_STALL_TIMEOUT` | Max backend silence (seconds) during a turn | `600` |
| `ACPW_HANDOFF_MAX_CHARS` | Max characters of history injected on handoff | `120000` |
| `ACPW_HANDOFF_MAX_BYTES` | Max UTF-8 bytes for piggyback handoff + current prompt | `160000` |
| `ACPW_LOAD_MAX_TURNS` | Recent turns replayed to client on `session/load` (`0` for all) | `10` |
| `ACPW_BRIDGE_RPC_TIMEOUT` | Timeout (seconds) for bridged local tool calls | `25` |
| `ACPW_USAGE_TIMEOUT` | Timeout (seconds) for `acpw usage` / `/acpw:usage` commands | `20` |

Backend API keys and environment variables are passed through untouched. One `acpw` process runs one active backend at a time; switching is user-initiated.

</details>

## License

[MIT](LICENSE)
