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
```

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

### 4. Use ACPW as a first-class agent in Orca

Orca declares ACP agents through a launch spec. Add one for acpw (keep the other fields consistent with Orca's existing agents):

```ts
import {
  deliverAppendSystemPromptFileInstructions,
} from '../acp/launch/acp-instructions'

const ACPW_LAUNCH_SPEC: AcpLaunchSpec = {
  agent: 'acpw',
  command: 'acpw',
  args: () => ['acp'],
  instructions: deliverAppendSystemPromptFileInstructions,
  // Map Orca's two permission modes to acpw's stable default / yolo, decoupled from native backend names
  permissionModeConfig: { values: { ask: 'default', 'full-access': 'yolo' } },
  modelDiscovery: { kind: 'session', listingNamesConfiguredModel: false },
  // …
}
```

Integration notes:

- Orca passes instructions on every launch via `--append-system-prompt-file <path>`; acpw places them before the client (e.g. Octop) `system_prompt`, in a fixed order.
- Unrecognized launch arguments are logged and ignored instead of aborting startup.
- When the backend is not ready or fails to launch, `initialize` still returns capabilities within its budget; the error surfaces on `session/new` or the first `prompt` as a readable ACP error (`code` + `message`).
- Referencing an unknown session (`session/load` / `session/resume`) returns `-32002` instead of silently creating one.

## Slash Commands

| Command | Action |
|---|---|
| `/acpw:status` | Show session ID, title, backend, model, mode, and cwd |
| `/acpw:model [index\|backend\|keyword]` | List models (frequently used models ranked first across backends with time decay), switch model, or hot-swap backend |
| `/acpw:mode [index\|mode\|yolo]` | List or switch modes (`/acpw:mode yolo` enables auto-approve) |
| `/acpw:rename <new title>` | Rename the current session and sync the title to the client |
| `/acpw:retry` | Roll back the last turn in context and resend the last user message |
| `/acpw:sync [all\|id\|index]` | List sessions or bind the current session to an existing one across clients (e.g. Toad ⇄ Zed) |
| `/acpw:usage [backend\|all]` | Show current session context usage and run the backend's `usage_cmd` with its proxy/env |
| `/acpw:export [--user-only] [--json] [path]` | Export the current session's full history to a file (default `/tmp/<id>.md`, not saved to history) |
| `/acpw:reload` | Restart the current backend in place and rebuild the session (reloads binary, local MCP/Skills, model catalog, and `config.toml`; spends no tokens and hands off history on the next message) |

## CLI

```bash
acpw status                  # Runtime overview (memory bars, spawned backends, sessions, DB size)
acpw usage [backend]         # Query quota/usage for backends with a usage command (inherits proxy/env)
acpw sessions                # List sessions (alias: `acpw ls`; highlights most active linked ID)
acpw sessions -a             # Also show each session's working directory (cwd)
acpw sessions acpw-24        # Inspect one session and its linked ID tree (canonical or alias)
acpw export                  # Export current session (auto-detected inside acpw, or latest in cwd; marks cancelled turns)
acpw export --user-only      # Export only user prompts (#n, timestamp & cancel tags, ideal for reflection/skills)
acpw export --all --since today --until tomorrow --user-only --json  # Today's prompts across all projects (local time, [since, until))
acpw export --all --cwd /repo --since 2026-12-01 --until 2026-12-08  # Narrow to one project and an absolute date range
acpw export --days 7 --assistant-chars 300  # Rolling 7 days with assistant context (--days excludes --since/--until)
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
| `ACPW_INIT_BACKEND_BUDGET` | Seconds `initialize` waits for the backend before replying optimistically | `5` |
| `ACPW_USAGE_TIMEOUT` | Timeout (seconds) for `acpw usage` / `/acpw:usage` commands | `20` |

Backend API keys and environment variables are passed through untouched. One `acpw` process runs one active backend at a time; switching is user-initiated.

</details>

## License

[MIT](LICENSE)
