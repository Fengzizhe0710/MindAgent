"""Anthropic 翻译适配层：core.message ↔ Anthropic Messages API 的双向翻译。

与 openai_adapter 平级、对外契约完全对齐（chat / stream_chat / merge_chunks /
ProviderError），差异只在协议本身：

- system 是顶层参数（不在 messages 数组里），多条 SystemMessage 合并为一个字符串；
- 工具无 function 包装：{name, description, input_schema}，响应是 tool_use 内容块；
- user/assistant 必须严格交替：连续的 ToolMessage 合并为一条 user 消息
  （多个 tool_result 块）；assistant 的 tool_use 后必须紧跟 tool_result；
- max_tokens 必填；stop_reason（end_turn/max_tokens/tool_use）映射到
  同一归一化 finish reason；usage 额外暴露 prompt 缓存字段
  （cache_read_input_tokens → cache_read，cache_creation_input_tokens → cache_write）。

流式：SDK 事件流（message_start / content_block_* / message_delta）翻译为
AIMessageChunk；tool_use 的 input_json_delta 是部分 JSON 字符串，
直接产出 ToolCallChunk，复用 openai_adapter.merge_chunks 按 index 聚合。
"""

from typing import Any

from anthropic import Anthropic

from . import config
from .message import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ContentBlock,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    ToolCallChunk,
)
from .openai_adapter import ProviderError, merge_chunks, _to_provider_error


_client: Anthropic | None = None


def _get_client() -> Anthropic:
    global _client
    if _client is None:
        api_key = config.ANTHROPIC_API_KEY
        if not api_key:
            raise SystemExit("未找到 ANTHROPIC_API_KEY：请写入 .env 或导出环境变量")
        kwargs: dict[str, Any] = {"api_key": api_key}
        if config.ANTHROPIC_BASE_URL:
            kwargs["base_url"] = config.ANTHROPIC_BASE_URL
        _client = Anthropic(**kwargs)
    return _client


# ---------- 对外接口 ----------


def chat(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
) -> AIMessage:
    params = _build_params(messages, tools, model, max_tokens, temperature)
    try:
        res = _get_client().messages.create(**params)
    except Exception as e:
        raise _to_provider_error(e) from e
    return _from_anthropic_message(res)


def stream_chat(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
) -> Any:
    params = _build_params(messages, tools, model, max_tokens, temperature)
    try:
        for event in _get_client().messages.stream(**params):
            chunk = _from_anthropic_event(event)
            if chunk is not None:
                yield chunk
    except Exception as e:
        raise _to_provider_error(e) from e


# ---------- 出站：我们的消息 → Anthropic ----------


def _build_params(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None,
    model: str | None,
    max_tokens: int,
    temperature: float | None,
) -> dict[str, Any]:
    system, conv = _split_system(messages)
    params: dict[str, Any] = {
        "model": model or config.MODEL,
        "max_tokens": max_tokens,
        "messages": conv,
    }
    if system:
        params["system"] = system
    if tools:
        # Anthropic 工具无 function 包装，input_schema 直接平铺
        params["tools"] = [
            {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in tools
        ]
    if temperature is not None:
        params["temperature"] = temperature
    return params


def _split_system(messages: list[BaseMessage]) -> tuple[str, list[BaseMessage]]:
    """SystemMessage 提出为顶层参数；其余保持顺序。"""
    system_parts: list[str] = []
    rest: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            system_parts.append(m.text)
        else:
            rest.append(m)
    return "\n\n".join(system_parts), rest


def to_anthropic_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []  # 连续 ToolMessage 聚合为一条 user 消息

    def flush() -> None:
        if pending_results:
            out.append({"role": "user", "content": list(pending_results)})  # 副本，append 后 clear 不影响
            pending_results.clear()

    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue  # 顶层参数，不入对话数组
        if isinstance(msg, ToolMessage):
            pending_results.append(_tool_to_block(msg))
            continue
        flush()
        if isinstance(msg, HumanMessage):
            out.append(_human_to_anthropic(msg))
        elif isinstance(msg, AIMessage):
            out.append(_ai_to_anthropic(msg))
        else:
            raise ValueError(f"未知消息类型：{type(msg).__name__}")
    flush()
    return out


def _human_to_anthropic(msg: HumanMessage) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": "user", "content": msg.content}
    return {"role": "user", "content": [_block_to_anthropic(b) for b in msg.content_blocks]}


def _ai_to_anthropic(msg: AIMessage) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    for tc in msg.tool_calls:
        blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
    for block in msg.content_blocks:
        if block["type"] in ("text", "text-plain"):
            blocks.append({"type": "text", "text": block["text"]})
        elif block["type"] == "refusal":
            blocks.append({"type": "text", "text": block["refusal"]})  # Anthropic 无 refusal 概念
        # reasoning 块不回传（API 不接受；interleaved thinking 属 beta 能力）
    return {"role": "assistant", "content": blocks}


def _tool_to_block(msg: ToolMessage) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    for block in msg.content_blocks:
        if block["type"] in ("text", "text-plain"):
            parts.append({"type": "text", "text": block["text"]})
        else:
            parts.append(_block_to_anthropic(block))
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": msg.tool_call_id,
        "content": parts if len(parts) != 1 or parts[0]["type"] != "text" else parts[0]["text"],
    }
    if msg.status == "error":
        block["is_error"] = True
    return block


def _block_to_anthropic(block: ContentBlock) -> dict[str, Any]:
    btype = block["type"]
    if btype in ("text", "text-plain"):
        return {"type": "text", "text": block["text"]}
    if btype == "image":
        if block.get("base64"):
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": block.get("mime_type") or "image/png",
                    "data": block["base64"],
                },
            }
        if block.get("path"):
            import base64
            import mimetypes

            mime = block.get("mime_type") or mimetypes.guess_type(block["path"])[0] or "image/png"
            with open(block["path"], "rb") as f:
                data = base64.b64encode(f.read()).decode()
            return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}
        raise ValueError("Anthropic 协议：图片仅支持 base64/path 来源（url 请先下载）")
    raise ValueError(f"Anthropic 适配层：不支持的块类型 {btype}（视频/文件无原生等价物）")


# ---------- 入站：Anthropic → 我们的消息 ----------


def _from_anthropic_message(msg: Any) -> AIMessage:
    content: str | list[ContentBlock] = []
    tool_calls = []
    blocks: list[ContentBlock] = []
    for block in msg.content:
        btype = block.type
        if btype == "text":
            blocks.append({"type": "text", "text": block.text})
        elif btype == "thinking":
            blocks.append(
                {"type": "reasoning", "reasoning": block.thinking, "extras": {"signature": block.signature}}
            )
        elif btype == "tool_use":
            tool_calls.append({"type": "tool_call", "name": block.name, "args": block.input, "id": block.id})
    if blocks and all(b["type"] == "text" for b in blocks):
        content = "".join(b["text"] for b in blocks)
    else:
        content = blocks
    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        usage_metadata=_usage_to_metadata(msg.usage),
        response_metadata={
            "model": msg.model,
            "stop_reason": msg.stop_reason,
            "normalized_finish_reason": _normalize_stop_reason(msg.stop_reason),
        },
    )


def _from_anthropic_event(event: Any) -> AIMessageChunk | None:
    etype = event.type
    if etype == "message_start":
        usage = _usage_to_metadata(event.message.usage)
        return AIMessageChunk(usage_metadata=usage, response_metadata={"model": event.message.model})
    if etype == "content_block_start":
        block = event.content_block
        if block.type == "tool_use":
            chunk: ToolCallChunk = {"type": "tool_call_chunk", "index": event.index, "id": block.id, "name": block.name}
            return AIMessageChunk(tool_call_chunks=[chunk])
        return None  # text/thinking 块的实际内容在 delta 里
    if etype == "content_block_delta":
        delta = event.delta
        if delta.type == "text_delta":
            return AIMessageChunk(content=delta.text)
        if delta.type == "input_json_delta":
            return AIMessageChunk(tool_call_chunks=[{"type": "tool_call_chunk", "index": event.index, "args": delta.partial_json}])
        return None  # thinking_delta：流式路径暂不保留思考过程
    if etype == "message_delta":
        reason = _normalize_stop_reason(event.delta.stop_reason)
        return AIMessageChunk(
            usage_metadata=_usage_to_metadata(event.usage) if event.usage else None,
            response_metadata={"stop_reason": event.delta.stop_reason, "normalized_finish_reason": reason},
        )
    return None  # content_block_stop / message_stop 无增量信息


def _normalize_stop_reason(reason: str | None) -> str:
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_call",
        "refusal": "refusal",
    }
    return mapping.get(reason or "", "other")


def _usage_to_metadata(usage: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }
    in_details: dict[str, int] = {}
    # Anthropic prompt 缓存：读/写分别上报（OpenAI 只有 cached_tokens 读）
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    if cache_read:
        in_details["cache_read"] = cache_read
    cache_write = getattr(usage, "cache_creation_input_tokens", None)
    if cache_write:
        in_details["cache_write"] = cache_write
    if in_details:
        meta["input_token_details"] = in_details
    return meta


__all__ = [
    "ProviderError",
    "chat",
    "stream_chat",
    "merge_chunks",  # 复用 openai_adapter：ToolCallChunk 聚合协议一致
    "to_anthropic_messages",
]
