from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from acp.schema import InitializeResponse, SystemPrompt, TextContentBlock

from acpw.proxy.state import _Session


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


def _extract_client_name(client_info: Any) -> str:
    if client_info is None:
        return ""
    if isinstance(client_info, dict):
        raw = client_info.get("name") or client_info.get("title") or ""
    else:
        raw = getattr(client_info, "name", None) or getattr(client_info, "title", None) or ""
    return str(raw).strip()


def _preview_text(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _prompt_text(blocks: list[Any]) -> str:
    """提取用户消息落库文本，为图片/音频/资源等非文本块保留简短占位符。"""
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            text = getattr(block, "text", "") or ""
            if text:
                parts.append(text)
            continue
        if kind == "image":
            tag = "[image]"
        elif kind == "audio":
            tag = "[audio]"
        elif kind == "resource_link":
            ref = getattr(block, "name", None) or getattr(block, "uri", None)
            tag = f"[resource: {ref}]" if ref else "[resource]"
        elif kind == "resource":
            res = getattr(block, "resource", None)
            uri = getattr(res, "uri", None) if res is not None else None
            tag = f"[resource: {uri}]" if uri else "[resource]"
        elif kind:
            tag = f"[{kind}]"
        else:
            continue
        if parts and not parts[-1].endswith(("\n", " ")):
            parts.append("\n")
        parts.append(tag)
    return "".join(parts)


def _system_prompt_mode(
    init_resp: InitializeResponse | None,
) -> Literal["standard", "antigravity_meta", "none", "unknown"]:
    if init_resp is None:
        return "unknown"
    caps = init_resp.agent_capabilities
    if caps is None:
        return "none"
    session_caps = caps.session_capabilities
    if session_caps is not None and session_caps.system_prompt is not None:
        return "standard"
    meta = caps.field_meta
    if isinstance(meta, dict):
        ag = meta.get("antigravity")
        if isinstance(ag, dict):
            sp = ag.get("systemPrompt")
            if isinstance(sp, dict) and sp.get("append"):
                return "antigravity_meta"
    return "none"


def _block_text(block: Any) -> str:
    return getattr(block, "text", "") or ""


def _extract_system_prompt_text(sp: Any) -> str:
    if sp is None:
        return ""
    if isinstance(sp, str):
        return sp.strip()
    if isinstance(sp, SystemPrompt):
        return "\n".join(t for b in sp.content if (t := _block_text(b))).strip()
    if isinstance(sp, dict):
        content = sp.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                elif hasattr(item, "text") and getattr(item, "text", None):
                    parts.append(str(item.text))
            return "\n".join(parts).strip()
        if isinstance(content, str):
            return content.strip()
        if isinstance(sp.get("append"), str):
            return sp["append"].strip()
    return ""


def _join_nonempty(*parts: str | None) -> str | None:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return "\n\n".join(cleaned) if cleaned else None


def _merge_system_prompt(user_sp: Any, extra_append: str | None) -> tuple[Any, str | None]:
    user_text = _extract_system_prompt_text(user_sp)
    append_text = _join_nonempty(user_text, extra_append)
    if not extra_append:
        return user_sp, append_text
    if user_sp is None:
        return SystemPrompt(mode="append", content=[TextContentBlock(text=extra_append)]), append_text
    if isinstance(user_sp, SystemPrompt):
        merged = user_sp.model_copy(update={"content": [*user_sp.content, TextContentBlock(text=extra_append)]})
        return merged, append_text
    if isinstance(user_sp, str):
        return append_text, append_text
    if isinstance(user_sp, dict):
        content = user_sp.get("content")
        if isinstance(content, list):
            return {**user_sp, "content": [*content, {"type": "text", "text": extra_append}]}, append_text
    return SystemPrompt(mode="append", content=[TextContentBlock(text=append_text or extra_append)]), append_text


def _prepend_system_prompt(user_sp: Any, prefix: str | None) -> Any:
    """把客户端追加的指令（`--append-system-prompt-file`）拼在会话 system_prompt 之前，顺序固定。"""
    if not prefix:
        return user_sp
    if user_sp is None:
        return SystemPrompt(mode="append", content=[TextContentBlock(text=prefix)])
    if isinstance(user_sp, SystemPrompt):
        return user_sp.model_copy(update={"content": [TextContentBlock(text=prefix), *user_sp.content]})
    if isinstance(user_sp, str):
        return f"{prefix}\n\n{user_sp}" if user_sp.strip() else prefix
    if isinstance(user_sp, dict):
        content = user_sp.get("content")
        if isinstance(content, list):
            return {**user_sp, "content": [{"type": "text", "text": prefix}, *content]}
    text = _extract_system_prompt_text(user_sp)
    return f"{prefix}\n\n{text}" if text and text.strip() else prefix


def _coalesce(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    for role, text in rows:
        if merged and merged[-1][0] == role:
            merged[-1] = (role, merged[-1][1] + text)
        else:
            merged.append((role, text))
    return merged


def _transcript(rows: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'用户' if role == 'user' else '助手'}: {text}" for role, text in rows)


def _head_utf8_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限从头部保留完整字符，避免多字节字符被腰斩。"""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    sliced = raw[:max_bytes]
    # 去掉尾部可能残缺的 UTF-8 多字节序列（先跳过续字节，再确认首字节完整）
    while sliced:
        try:
            return sliced.decode("utf-8")
        except UnicodeDecodeError:
            sliced = sliced[:-1]
    return ""


def _tail_utf8_bytes(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限从尾部保留完整字符，避免多字节字符被腰斩。"""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    sliced = raw[-max_bytes:]
    idx = 0
    while idx < len(sliced) and 0x80 <= sliced[idx] < 0xC0:
        idx += 1
    return sliced[idx:].decode("utf-8")


def _truncate_transcript(
    rows: list[tuple[str, str]],
    max_chars: int,
    max_bytes: int | None = None,
    *,
    keep_head: bool = False,
) -> str:
    full = _transcript(rows)
    over_chars = max_chars > 0 and len(full) > max_chars
    over_bytes = max_bytes is not None and max_bytes > 0 and len(full.encode("utf-8")) > max_bytes
    if not over_chars and not over_bytes:
        return full

    if keep_head:
        mid = "\n...[中间对话已省略]...\n"
        mid_bytes = len(mid.encode("utf-8"))
        avail_chars = (max_chars - len(mid)) if max_chars > 0 else None
        avail_bytes = (max_bytes - mid_bytes) if (max_bytes is not None and max_bytes > 0) else None
        if (avail_chars is None or avail_chars >= 256) and (avail_bytes is None or avail_bytes >= 256):
            head = full
            if avail_chars is not None:
                head_chars = max(1, int(avail_chars * 0.15))
                if len(head) > head_chars:
                    head = head[:head_chars]
            if avail_bytes is not None:
                head_bytes = max(1, int(avail_bytes * 0.15))
                head = _head_utf8_bytes(head, head_bytes)
            nl = head.rfind("\n")
            if nl >= len(head) // 2 and nl > 0:
                head = head[:nl]
            rest = full[len(head) :]
            tail = rest
            if avail_chars is not None:
                tail_chars = max(0, avail_chars - len(head))
                if len(tail) > tail_chars:
                    tail = tail[-tail_chars:]
            if avail_bytes is not None:
                tail_bytes = max(0, avail_bytes - len(head.encode("utf-8")))
                tail = _tail_utf8_bytes(tail, tail_bytes)
            if head and tail:
                return f"{head}{mid}{tail}"

    marker = "...[更早的对话已截断]...\n"
    marker_bytes = len(marker.encode("utf-8"))
    if max_bytes is not None and max_bytes > 0 and max_bytes <= marker_bytes:
        return _tail_utf8_bytes(marker.rstrip(), max_bytes)
    if max_chars > 0 and max_chars <= len(marker):
        return marker.rstrip()[:max_chars]
    tail = full
    if max_chars > 0:
        keep = max_chars - len(marker)
        if len(tail) > keep:
            tail = tail[-keep:]
    if max_bytes is not None and max_bytes > 0:
        keep_bytes = max_bytes - marker_bytes
        tail = _tail_utf8_bytes(tail, keep_bytes)
    return marker + tail if tail else marker.rstrip()


def _catalog_signature(data: dict[str, Any] | None) -> tuple[Any, Any] | None:
    if data is None:
        return None
    return (data.get("option_id"), data.get("options"))


def _format_interrupt_notice(reason: str) -> str:
    detail = reason.strip()
    if detail.startswith("backend silent for "):
        duration = detail.removeprefix("backend silent for ")
        return (
            f"\n\n后端已静默超过 {duration}，ACPW 看门狗已主动中断并重置后端"
            "（常见原因：上游模型响应卡死，或长命令输出被缓冲无进展；可通过 ACPW_STALL_TIMEOUT 调大阈值）。"
            "文件改动已保留，重新发送即可。"
        )
    if "timeout" in detail.lower():
        return f"\n\n后端请求超时（{detail}），本轮已取消。文件改动已保留，重新发送即可。"
    suffix = f"（{detail}，可能是进程退出、断连或额度耗尽）" if detail else "（可能是额度耗尽或进程退出）"
    return f"\n\n后端已中断{suffix}，本轮已取消。文件改动已保留，重新发送即可。"


def _canonicalize_value(val: Any) -> Any:
    if hasattr(val, "model_dump"):
        return val.model_dump(mode="json", exclude_none=True)
    if isinstance(val, dict):
        return {str(k): _canonicalize_value(v) for k, v in val.items() if v is not None}
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(item) for item in val]
    return val


def _mcp_server_map(servers: Any) -> dict[str, Any]:
    if not servers or not isinstance(servers, (list, tuple)):
        return {}
    result: dict[str, Any] = {}
    for idx, item in enumerate(servers):
        dumped = _canonicalize_value(item)
        name = dumped.get("name") if isinstance(dumped, dict) else None
        key = str(name) if name else f"#{idx}"
        result[key] = dumped
    return result


def _mcp_server_names(servers: Any) -> list[str]:
    return sorted(_mcp_server_map(servers).keys())


def _format_session_usage(sess: _Session) -> list[str]:
    lines: list[str] = []
    if sess.last_usage is not None:
        used = sess.last_usage.used
        size = sess.last_usage.size
        pct = f" ({used / size * 100:.1f}%)" if size > 0 else ""
        ctx = f"`{used:,} / {size:,}` tokens{pct}" if size > 0 else f"`{used:,}` tokens"
        if sess.last_usage.cost is not None:
            ctx += f" · 费用 `{sess.last_usage.cost.amount:g} {sess.last_usage.cost.currency}`"
        lines.append(f"- **当前会话上下文**: {ctx}")
    if sess.last_prompt_usage is not None:
        u = sess.last_prompt_usage
        inp = int(getattr(u, "input_tokens", 0) or 0)
        out = int(getattr(u, "output_tokens", 0) or 0)
        thought = int(getattr(u, "thought_tokens", None) or getattr(u, "reasoning_tokens", 0) or 0)
        cached = int(getattr(u, "cached_read_tokens", None) or getattr(u, "cache_read_tokens", 0) or 0)
        total_raw = getattr(u, "total_tokens", None)
        total = int(total_raw) if total_raw is not None else (inp + out + thought)
        details = [f"输入 `{inp:,}`", f"输出 `{out:,}`"]
        if thought:
            details.append(f"思考 `{thought:,}`")
        if cached:
            details.append(f"缓存读取 `{cached:,}`")
        lines.append(f"- **最近一轮 Token**: 总计 `{total:,}`（{' / '.join(details)}）")
    if not lines:
        lines.append("- **当前会话上下文**: 后端尚未上报")
    return lines
