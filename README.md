# ACPW

[![CI](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml/badge.svg)](https://github.com/mmdsnb/acpw/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Agent Client Protocol](https://agentclientprotocol.com) 会话保持代理：**在客户端的模型下拉里，直接切换背后真正干活的 agent。**

- **一个会话，多个后端**：客户端只看到一个 agent、一个会话；背后可挂 opencode、qoder 或任意 ACP stdio agent。
- **换模型就是换后端**：ACPW 把所有后端的模型合成一个下拉（`opencode / xxx`、`qoder / yyy`），选中另一个后端的模型，就在下一轮开始前切换过去，历史自动交接。
- **聊到一半不会断**：后端崩溃或额度耗尽时，本轮返回 `cancelled`；下一轮自动在新后端重建上下文继续，会话号始终不变。

[English](README.en.md)

## 快速使用

需要 Python >= 3.11。

```bash
uv tool install acpw        # 或 pipx install acpw / pip install acpw

acpw backend add opencode opencode acp
acpw backend add qoder qoder --acp
acpw check opencode acp     # 自检：握手 + 建会话 + 探测模型，不发 prompt、不耗额度
```

在任意支持 ACP 的客户端里注册为 agent：

```json
{ "command": "acpw", "args": ["acp"] }
```

模型下拉会同时列出所有后端的模型：

```
opencode / opencode/DeepSeek V4.1 Flash Free
opencode / opencode/Flint 40B Free
qoder / Qwen3.8-Flash
qoder / DeepSeek-V4-Pro
```

值编码为 `后端/模型id`（按第一个 `/` 切分）。选同后端的模型只是换模型；选另一个后端的模型就是换后端。

需要 HTTP 传输时用 `acpw http --port 8000`（端点 `/acp`）。

## 原理

```mermaid
flowchart LR
    C["ACP 客户端<br/>一个 agent · 一个会话<br/>模型下拉 = 后端/模型"]
    P["acpw"]
    A["后端 A<br/>opencode acp"]
    B["后端 B<br/>qoder --acp"]
    C -->|prompt / 选模型| P
    P -->|当前| A
    P -.->|换后端，历史交接| B
```

- 客户端只见 `acpw-N` 虚拟会话，后端的真实 sessionId 只在内部映射。
- 切换只在 turn 边界发生。turn 中途后端死亡：本轮 `cancelled` 并说明，下一轮重建；文件改动留在工作区。
- 重建时把历史作为一条静默 prompt 注入（有压缩摘要用「摘要 + 之后的消息」，否则全量历史），不依赖 `session/load`、`resume` 等可选能力。
- 消息落在 SQLite。`acpw status` 查看会话（有 title 显示 title），`acpw clean --days 30` 清理已退出且 30 天无活动的会话。

## 支持范围

任意 ACP stdio agent 都能接：`acpw backend add` 注册，`acpw check` 自检。已实测 opencode、qoder。

必需能力只有 `initialize` / `session/new` / `session/prompt` / `session/update`。加分项缺失时自动降级：

- 没有 `category=model` 配置项 → 没有聚合下拉，退回固定单后端
- 没有 `compaction_update` → 交接退化为全量历史
- 没有 `session/delete` → 探测会话可能残留（无害）

**不需要** `session/load`、`session/resume`、`session/fork`。

限制：一个代理进程同一时刻只运行一个后端（所有虚拟会话共享）；turn 中途不迁移，下一轮接续；不做自动 failover，换后端由你在客户端发起。

## 环境变量

| 变量 | 作用 |
|---|---|
| `ACPW_HOME` | 数据目录，默认 `$XDG_DATA_HOME/acpw`；SQLite 为 `acpw.db` |
| `ACPW_CONFIG` | 后端配置文件路径，默认 `$XDG_CONFIG_HOME/.acpw/config.toml` |
| `ACPW_DEBUG` | 打开 SDK 调试日志（stderr） |
| `ACPW_REQUEST_TIMEOUT` | 非 prompt 后端请求超时秒数，默认 `120`，超时杀后端 |
| `ACPW_STALL_TIMEOUT` | turn 内后端静默容忍秒数，默认 `600`，超时杀后端、本轮 `cancelled` |

后端的 API key 等凭据走后端自身环境变量，ACPW 原样透传环境。

## License

[MIT](LICENSE)
