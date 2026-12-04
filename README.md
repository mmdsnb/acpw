# ACPW

[![PyPI](https://img.shields.io/pypi/v/acpw.svg)](https://pypi.org/project/acpw/)
[![CI](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml/badge.svg)](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**一个会话，任意切换背后的 AI Agent。**

ACPW 是面向 [Agent Client Protocol (ACP)](https://agentclientprotocol.com) 的会话保持代理。它把你常用的多个 ACP Agent（如 OpenCode、Qoder、Antigravity 等）合而为一：在客户端里像切换模型一样，随时无缝切换真正干活的后端，上下文自动接续。

[English](README.en.md)

---

## 为什么用 ACPW？

- **换模型 = 换 Agent**：把所有后端的模型聚合到一个选择器里。选同后端只切模型，选另一后端直接热切换并自动交接上下文。
- **额度用完 / 崩溃不断聊**：某个 Agent 限流、超额或异常退出？不用重开新对话，切到下一个后端接着聊，会话 ID 与历史完整保留。
- **远程 Agent 直连本机（`-r`）**：后端跑在远程服务器上？注册时加一个 `-r`，自动通过 SSH 隧道把本机文件读写与终端能力安全桥接给远端 Agent，无需同步代码。
- **统一 YOLO 模式**：即使某个后端原生不支持自动放通权限，ACPW 也能在代理层为你提供一键 YOLO 模式，切回即恢复审批。
- **通用斜杠命令**：不管前端 UI 简不简陋，直接在对话里敲 `/acpw:model`、`/acpw:mode`、`/acpw:rename`、`/acpw:status` 就能完全掌控会话。

---

## 30 秒上手

需要 Python 3.11+。

### 1. 安装

```bash
uv tool install acpw        # 推荐，也可用 pipx install acpw / pip install acpw
```

### 2. 添加后端

把你本机已有的 ACP Agent 注册进来：

```bash
acpw backend add opencode opencode acp
acpw backend add qoder qoder --acp
```

> 不确定某个命令能不能用？跑一句 `acpw check opencode` 即可自检（不发 prompt、不耗额度）。

### 3. 接入 ACP 客户端

在任意支持 ACP 的客户端（如 Zed、Toad、Octop 等）中将 ACPW 配置为 Agent：

```json
{ "command": "acpw", "args": ["acp"] }
```

搞定！打开会话，你就能在模型列表里同时看到所有后端的模型：

```text
opencode / DeepSeek V4.1 Flash Free
opencode / Flint 40B Free
qoder / Qwen3.8-Flash
qoder / DeepSeek-V4-Pro
```

---

## 日常怎么用

### 对话内斜杠命令

所有 `/acpw:*` 命令均在本地执行，**不会写入对话历史、不消耗后端额度**，也不会抢占后端自己的命令：

| 命令 | 作用 |
|---|---|
| `/acpw:status` | 查看当前会话 ID、标题、后端、模型、模式与目录 |
| `/acpw:model [序号\|后端名\|关键词]` | 列出所有后端模型，或一键切换模型 / 跨后端交接 |
| `/acpw:mode [序号\|模式名\|yolo]` | 查看或切换会话模式（支持 `/acpw:mode yolo` 一键免审批） |
| `/acpw:rename <新标题>` | 重命名当前会话并同步到前端 |

### 远程 Agent 操作本机代码（`-r`）

如果 Agent 跑在另一台机器上，添加后端时加上 `-r`：

```bash
acpw backend add -r agy ssh user@host "bash -lc 'agy acp'"
acpw check -r agy   # 可选：连同桥接通道一起自检
```

ACPW 会自动拉起本机到远端的 SSH 反向隧道，让远端 Agent 直接安全地读写你当前机器的项目文件和执行命令。

> 提示：远端命令请整体用引号包成一个参数（如 `"bash -lc 'agy acp'"`）；`-p`、`-l` 等 SSH 连接选项写在 `host` 之前会被自动复用。

### 常用命令行

```bash
acpw status                  # 查看所有会话（含后端、上次使用的模型、状态和标题）
acpw backend list            # 查看已注册的后端
acpw backend remove qoder    # 删除后端
acpw http --port 8000        # 以 Streamable HTTP 方式提供服务（端点 /acp）
acpw clean --days 30         # 清理 30 天未活跃的已退出会话
```

---

## 工作原理

```mermaid
flowchart LR
    C["你的 ACP 客户端<br/>单一会话 · 聚合模型列表"]
    P["ACPW 代理<br/>会话保持 · 上下文交接"]
    A["后端 A<br/>opencode acp"]
    B["后端 B<br/>qoder --acp"]
    C -->|对话 / 换模型| P
    P -->|当前活跃| A
    P -.->|热切换，交接历史| B
```

- **客户端永远只面对一个虚拟会话**：历史消息与压缩摘要本地持久化在 SQLite，换后端或重建时自动交接。
- **只在轮次边界切换**：正在输出时不会中断；若后端中途崩溃，本轮安全取消、文件改动保留，下一轮自动接续。
- **零门槛兼容**：只要后端支持最基础的 ACP 对话就能接入，不要求后端实现 `session/load`、`resume` 等高级能力。

---

<details>
<summary><strong>高级配置与环境变量</strong></summary>

| 变量 | 说明 | 默认值 |
|---|---|---|
| `ACPW_HOME` | 数据目录（SQLite 数据库位于其中的 `acpw.db`） | `$XDG_DATA_HOME/acpw` |
| `ACPW_CONFIG` | 后端配置文件路径 | `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | 设为任意非空值时向 stderr 输出调试日志 | 关闭 |
| `ACPW_REQUEST_TIMEOUT` | 非对话类后端请求超时（秒） | `120` |
| `ACPW_STALL_TIMEOUT` | 单轮对话内后端静默超时（秒），超时中止本轮 | `600` |
| `ACPW_HANDOFF_MAX_CHARS` | 切换或重建时注入交接历史的最大字符数 | `120000` |
| `ACPW_BRIDGE_RPC_TIMEOUT` | 远程桥接工具调用等待客户端响应超时（秒） | `25` |

后端所需的 API Key 等凭据通过后端自身环境变量配置，ACPW 原样透传环境。

**已知限制**：单个 `acpw` 进程同一时刻只运行一个活跃后端；不做自动故障转移，切换由你主动发起。

</details>

## License

[MIT](LICENSE)
