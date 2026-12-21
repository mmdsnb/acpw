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

[Agent Client Protocol (ACP)](https://agentclientprotocol.com) 会话保持代理：**一个会话，随时切换背后的 AI Agent。**

- **换模型 = 换 Agent**：聚合多个 ACP 后端（OpenCode、Qoder、Antigravity 等），选另一个后端的模型即热切换并自动交接上下文。
- **断线 / 超额不断聊**：后端崩溃或额度耗尽时保留会话与历史，切换后端接着聊。
- **统一 YOLO 与斜杠命令**：为任意后端提供代理级 YOLO 免审批模式，以及通用的 `/acpw:*` 会话管理命令。

[English](README.en.md)

## 安装

需要 Python >= 3.11。

```bash
uv tool install acpw                                 # 或 pipx install acpw / pip install acpw
uv tool install git+https://github.com/mmdsnb/acpw   # 从 GitHub 源码安装（最新 main）
```

## 快速使用

### 1. 添加后端

```bash
acpw backend add                                                # 交互式向导（新增或编辑，保存前自动探活）
acpw backend add opencode -c "opencode acp"
acpw backend add qoder -c "qoder --acp"
acpw backend add agy -c "agy acp" -x http://127.0.0.1:7890 -u "agy usage"
                                                                # 单独配代理（支持简写 `-x 7890`）及可选用量查询命令 `-u`（走 sh -c）
acpw backend add opencode -c "opencode acp" -e KEY=VAL          # 单独注入环境变量（可多次传入 `-e`）
```

### 2. 自检（可选）

交互式 `acpw backend add` 保存前会自动验证连通性；日常排障也可手动检查已配置后端：

```bash
acpw check                                           # 检查全部已配置后端（自动继承各自代理与环境变量）
acpw check opencode                                  # 检查单个已配置后端
```

### 3. 接入 ACP 客户端

在任意支持 ACP 的客户端（Zed、Toad、Octop 等）中配置：

```json
{ "command": "acpw", "args": ["acp"] }
```

### 4. 在 Orca 中作为一等 Agent 接入

Orca 通过 launch spec 声明 ACP agent。为 acpw 增加一份 spec（其余字段照 Orca 现有 agent 配置）即可：

```ts
import {
  deliverAppendSystemPromptFileInstructions,
} from '../acp/launch/acp-instructions'

const ACPW_LAUNCH_SPEC: AcpLaunchSpec = {
  agent: 'acpw',
  command: 'acpw',
  args: () => ['acp'],
  instructions: deliverAppendSystemPromptFileInstructions,
  // 权限两档映射到 acpw 统一暴露的 default / yolo，与后端原生模式名解耦
  permissionModeConfig: { values: { ask: 'default', 'full-access': 'yolo' } },
  modelDiscovery: { kind: 'session', listingNamesConfiguredModel: false },
  // …
}
```

对接要点：

- Orca 每次启动通过 `--append-system-prompt-file <path>` 下发指令，acpw 会把它排在客户端（如 Octop）`system_prompt` 之前，顺序固定。
- 未识别的启动参数只告警并忽略，不会导致进程起不来。
- 后端尚未就绪或拉起失败时，`initialize` 仍按预算返回能力；错误在 `session/new` 或首轮 `prompt` 以可读 ACP error（`code` + `message`）返回。
- 引用不存在的会话（`session/load` / `session/resume`）返回 `-32002`，不会静默新建。

## 斜杠命令

| 命令 | 作用 |
|---|---|
| `/acpw:status` | 查看当前会话 ID、标题、后端、模型、模式与目录 |
| `/acpw:model [序号\|后端名\|关键词]` | 查看所有模型（常用模型按时间衰减频次跨后端置顶），或切换模型 / 跨后端交接 |
| `/acpw:mode [序号\|模式名\|yolo]` | 查看或切换模式（`/acpw:mode yolo` 一键免审批） |
| `/acpw:rename <新标题>` | 重命名当前会话并同步到前端 |
| `/acpw:retry` | 回退上一轮对话上下文并重发最后一条用户消息 |
| `/acpw:sync [all\|会话ID\|序号]` | 列出历史会话，或将当前会话绑定到已有会话以跨客户端（如 Toad ⇄ Zed）续聊 |
| `/acpw:usage [后端名\|all]` | 查看当前会话上下文用量，并按后端自带代理/环境变量执行其 `usage_cmd` 查询配额 |
| `/acpw:export [--user-only] [--json] [路径]` | 导出当前会话完整历史到文件（默认 `/tmp/<id>.md`，不刷屏、不入历史） |
| `/acpw:reload` | 原地重启当前后端并重建会话（重载后端二进制、本地 MCP/Skill、模型目录与 `config.toml`；本次不消耗 Token，历史在下次提问自动交接） |

## 常用 CLI

```bash
acpw status                  # 查看运行总览（内存占用、拉起的后端进程树、会话统计与 DB 大小）
acpw usage [后端名]           # 查询已配置用量命令的后端配额（自动继承该后端的代理与环境变量）
acpw sessions                # 查看会话列表（别名 `acpw ls`，多 ID 绑定时高亮最后活跃 ID）
acpw sessions -a             # 查看会话并附带工作目录（cwd）
acpw sessions acpw-24        # 查看单个会话详情及 ID 绑定树（支持本体或别名 ID）
acpw export                  # 导出当前会话（在会话内自动锁死当前会话，普通终端取当前目录最新会话；自动标注 cancelled 轮次）
acpw export --user-only      # 仅导出用户原话（带 #n 编号、时间戳与异常中断标记，适合复盘或供 Skill 读取）
acpw export --all --since today --until tomorrow --user-only --json  # 导出今天所有项目的用户原话（本地时区，[since, until)）
acpw export --all --cwd /repo --since 2026-12-01 --until 2026-12-08  # 指定项目与绝对日期区间
acpw export --days 7 --assistant-chars 300  # 滚动 7 天并保留助手上下文（--days 与 --since/--until 互斥）
acpw backend list            # 查看已注册后端
acpw backend remove qoder    # 删除后端
acpw http --port 8000        # 以 Streamable HTTP 提供服务（端点 /acp）
acpw clean                   # 清理已退出的空会话（无对话消息/轮次）
acpw clean -d 30             # 清理 30 天未活跃的已退出会话
```

## 工作原理

```mermaid
flowchart LR
    C["ACP 客户端<br/>单一会话 · 聚合模型"]
    P["ACPW"]
    A["后端 A<br/>opencode acp"]
    B["后端 B<br/>qoder --acp"]
    C -->|对话 / 换模型| P
    P -->|当前| A
    P -.->|热切换，交接历史| B
```

- 客户端只面对虚拟会话，历史消息与压缩摘要保存在本地 SQLite，切换或重建时自动交接。
- 仅在轮次边界切换；中途后端退出时本轮安全取消，工作区改动保留，下一轮自动接续。
- 不依赖后端实现 `session/load`、`session/resume` 等可选能力，基础 ACP Agent 均可直接接入。

<details>
<summary><strong>环境变量与限制</strong></summary>

| 变量 | 说明 | 默认值 |
|---|---|---|
| `ACPW_HOME` | 数据目录（包含 `acpw.db`） | `$XDG_DATA_HOME/acpw` |
| `ACPW_CONFIG` | 后端配置文件路径 | `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | 向 stderr 输出调试日志 | 关闭 |
| `ACPW_REQUEST_TIMEOUT` | 非对话类后端请求超时（秒） | `120` |
| `ACPW_STALL_TIMEOUT` | 单轮对话后端静默超时（秒） | `600` |
| `ACPW_HANDOFF_MAX_CHARS` | 交接历史最大字符数 | `120000` |
| `ACPW_HANDOFF_MAX_BYTES` | 搭便车交接单轮最大 UTF-8 字节数（含当前提问） | `160000` |
| `ACPW_LOAD_MAX_TURNS` | `session/load` 向前端回放的最近轮数（`0` 为全量） | `10` |
| `ACPW_INIT_BACKEND_BUDGET` | `initialize` 等待后端就绪的预算（秒），超时先回能力再后台继续拉起 | `5` |
| `ACPW_USAGE_TIMEOUT` | `acpw usage` / `/acpw:usage` 查询命令超时（秒） | `20` |

后端所需 API Key 等凭据走各自环境变量，ACPW 原样透传。单个 `acpw` 进程同一时刻运行一个活跃后端，切换由用户主动发起。

</details>

## License

[MIT](LICENSE)
