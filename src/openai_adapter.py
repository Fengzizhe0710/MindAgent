"""OpenAI 翻译适配层：core.message ↔ OpenAI chat.completions 的双向翻译。

thinking 模型（DeepSeek 等）要求把上一轮推理内容 `reasoning_content` 原样回传，
否则带工具调用的第二轮会 400。这里：入站保留成 reasoning 内容块，出站再回传；
老会话/老日志里没有推理内容时，收到对应 400 自动降级为回传空串重试一次。
"""

import base64
import json
import mimetypes
import os
from collections.abc import Iterator
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from . import config
from .message import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ContentBlock,
    HumanMessage,
    InvalidToolCall,
    NormalizedFinishReason,
    SystemMessage,
    ToolCall,
    ToolCallChunk,
    ToolMessage,
    UsageMetadata,
)

# 是否对没有推理块的历史消息回传空 reasoning_content（收到 400 后自动打开）
_ECHO_EMPTY_REASONING = False


class ProviderError(Exception):
    """归一化的厂商错误：核心代码只面对它，不见 SDK 异常。

    status：HTTP 状态码（网络层错误为 None）；retryable：是否值得自动重试。
    """

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def _to_provider_error(err: Exception) -> ProviderError:
    if isinstance(err, ProviderError):
        return err
    status = getattr(err, "status_code", None)
    # 网络层错误（无状态码）、超时、限流、服务器错误值得重试；4xx 是请求本身的问题，重试无用
    retryable = status is None or status in (408, 429) or status >= 500
    return ProviderError(str(err), status=status, retryable=retryable)


def _is_reasoning_echo_error(err: Exception) -> bool:
    """厂商要求回传 reasoning_content 时给出的 400。"""
    return "reasoning_content" in str(err).lower()


def _echo_empty_reasoning() -> bool:
    """是否需要给缺推理块的历史 assistant 消息补空 reasoning_content。"""
    if getattr(config, "ECHO_REASONING", "auto") == "never":
        return False
    return _ECHO_EMPTY_REASONING or getattr(config, "ECHO_REASONING", "auto") == "always"


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = config.API_KEY
        if not api_key:
            raise SystemExit("未找到 OPENAI_API_KEY：请写入 .env 或导出环境变量")
        _client = OpenAI(api_key=api_key, base_url=config.BASE_URL)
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
        try:
            res = _get_client().chat.completions.create(**params)
        except Exception as e:
            recovered = _recover_reasoning_echo(e, messages, tools, model, max_tokens, temperature)
            if recovered is None:
                raise
            res = _get_client().chat.completions.create(**recovered)
    except Exception as e:
        raise _to_provider_error(e) from e
    return _from_openai_completion(res)


def stream_chat(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
) -> Iterator[AIMessageChunk]:
    params = _build_params(messages, tools, model, max_tokens, temperature)
    params["stream"] = True
    params["stream_options"] = {"include_usage": True}
    try:
        try:
            stream = _get_client().chat.completions.create(**params)
        except Exception as e:
            recovered = _recover_reasoning_echo(
                e, messages, tools, model, max_tokens, temperature, stream=True
            )
            if recovered is None:
                raise
            stream = _get_client().chat.completions.create(**recovered)
        for chunk in stream:
            yield _from_openai_chunk(chunk)
    except Exception as e:
        raise _to_provider_error(e) from e


def _recover_reasoning_echo(
    err: Exception,
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None,
    model: str | None,
    max_tokens: int,
    temperature: float | None,
    *,
    stream: bool = False,
) -> dict[str, Any] | None:
    """400 要求回传 reasoning_content 时：打开空串回传开关，重建一份参数重试一次。"""
    global _ECHO_EMPTY_REASONING
    if not _is_reasoning_echo_error(err) or getattr(config, "ECHO_REASONING", "auto") == "never":
        return None
    _ECHO_EMPTY_REASONING = True
    params = _build_params(messages, tools, model, max_tokens, temperature)
    if stream:
        params["stream"] = True
        params["stream_options"] = {"include_usage": True}
    return params


def merge_chunks(chunks: list[AIMessageChunk]) -> AIMessage:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    slots: dict[int, dict[str, Any]] = {}
    usage: UsageMetadata | None = None
    response_metadata: dict[str, Any] = {}
    for chunk in chunks:
        if isinstance(chunk.content, str):
            content_parts.append(chunk.content)
        else:  # 内容块形式（推理增量以 reasoning 块下发）
            for block in chunk.content:
                if block["type"] == "text":
                    content_parts.append(block["text"])
                elif block["type"] == "reasoning":
                    reasoning_parts.append(block["reasoning"])
        for tc in chunk.tool_call_chunks:
            slot = slots.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("name"):
                slot["name"] = tc["name"]
            if tc.get("args"):
                slot["args"] += tc["args"]
        if chunk.usage_metadata:
            usage = chunk.usage_metadata
        response_metadata.update(chunk.response_metadata)

    tool_calls: list[ToolCall] = []
    invalid_tool_calls: list[InvalidToolCall] = []
    for index in sorted(slots):
        slot = slots[index]
        try:
            args = json.loads(slot["args"] or "{}")
            tool_calls.append(
                {"type": "tool_call", "name": slot["name"], "args": args, "id": slot["id"]}
            )
        except json.JSONDecodeError as e:
            invalid_tool_calls.append(
                {
                    "type": "invalid_tool_call",
                    "name": slot["name"],
                    "args": slot["args"],
                    "error": f"参数 JSON 解析失败：{e}",
                    "id": slot["id"],
                }
            )
    text = "".join(content_parts)
    content: str | list[ContentBlock] = text
    if reasoning_parts:  # 推理块保留在最前面：下一轮要原样回传给厂商
        blocks: list[ContentBlock] = [{"type": "reasoning", "reasoning": "".join(reasoning_parts)}]
        if text:
            blocks.append({"type": "text", "text": text})
        content = blocks
    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        usage_metadata=usage,
        response_metadata=response_metadata,
    )


# ---------- 出站：我们的消息 → OpenAI ----------


def _build_params(
    messages: list[BaseMessage],
    tools: list[dict[str, Any]] | None,
    model: str | None,
    max_tokens: int,
    temperature: float | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": model or config.MODEL,
        "messages": to_openai_messages(messages),
        "max_completion_tokens": max_tokens,
    }
    if tools:
        params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]
    if temperature is not None:
        params["temperature"] = temperature
    return params


def to_openai_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": msg.text})
        elif isinstance(msg, HumanMessage):
            out.append(_human_to_openai(msg))
        elif isinstance(msg, AIMessage):
            out.append(_ai_to_openai(msg))
        elif isinstance(msg, ToolMessage):
            out.extend(_tool_to_openai(msg))
        else:
            raise ValueError(f"未知消息类型：{type(msg).__name__}")
    return out


def _human_to_openai(msg: HumanMessage) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": "user", "content": msg.content}
    parts: list[dict[str, Any]] = []
    for block in msg.content_blocks:
        btype = block["type"]
        if btype in ("text", "text-plain"):
            parts.append({"type": "text", "text": block["text"]})
        elif btype in ("image", "audio", "video", "file"):
            parts.append(_media_to_part(block))
        elif btype == "non_standard":
            parts.append(block["value"])
        # reasoning / refusal 不属于用户输入，跳过
    return {"role": "user", "content": parts}


def _ai_to_openai(msg: AIMessage) -> dict[str, Any]:
    texts: list[str] = []
    reasoning_parts: list[str] = []
    refusals: list[str] = []
    for block in msg.content_blocks:
        if block["type"] in ("text", "text-plain"):
            texts.append(block["text"])
        elif block["type"] == "refusal":
            refusals.append(block["refusal"])
        elif block["type"] == "reasoning":
            reasoning_parts.append(block["reasoning"])

    tool_calls: list[dict[str, Any]] = [
        {
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": json.dumps(tc["args"], ensure_ascii=False),
            },
        }
        for tc in msg.tool_calls
    ]
    # 非法调用也带上（arguments 原样透传），否则后续的 ToolMessage 会对不上号
    for bad in msg.invalid_tool_calls:
        tool_calls.append(
            {
                "id": bad.get("id", ""),
                "type": "function",
                "function": {
                    "name": bad.get("name", ""),
                    "arguments": bad.get("args") or "{}",
                },
            }
        )

    out: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts) or None}
    reasoning = "".join(reasoning_parts).strip()
    if reasoning:
        out["reasoning_content"] = reasoning
    elif _echo_empty_reasoning():
        # 老会话没有推理内容：thinking 模式要求字段存在，回传空串
        out["reasoning_content"] = ""
    if refusals:
        out["refusal"] = "\n".join(refusals)
    if tool_calls:
        out["tool_calls"] = tool_calls
    return out


def _tool_to_openai(msg: ToolMessage) -> list[dict[str, Any]]:
    texts: list[str] = []
    media: list[ContentBlock] = []
    for block in msg.content_blocks:
        if block["type"] in ("text", "text-plain"):
            texts.append(block["text"])
        elif block["type"] in ("image", "audio", "video", "file"):
            media.append(block)

    content = "\n".join(texts) or "[无文本输出]"
    if msg.status == "error":
        content = f"ERROR: {content}"
    out: list[dict[str, Any]] = [
        {"role": "tool", "tool_call_id": msg.tool_call_id, "content": content}
    ]
    if media:
        # OpenAI 的 tool 消息只收文本：媒体降级为紧跟一条 user 消息
        parts: list[dict[str, Any]] = [
            {"type": "text", "text": f"[工具 {msg.name or ''} 返回的媒体内容]"}
        ]
        parts.extend(_media_to_part(b) for b in media)
        out.append({"role": "user", "content": parts})
    return out


def _media_to_part(block: ContentBlock) -> dict[str, Any]:
    btype = block["type"]
    if btype == "image":
        return {"type": "image_url", "image_url": {"url": _resolve_url(block)}}
    if btype == "audio":
        data, fmt = _resolve_audio(block)
        return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}
    if btype == "file":
        return _file_to_part(block)
    raise ValueError(f"OpenAI 适配层：不支持的模态 {btype}")


def _resolve_url(block: ContentBlock) -> str:
    if block.get("url"):
        return block["url"]
    if block.get("base64"):
        return _data_url(block.get("mime_type") or "image/png", block["base64"])
    if block.get("path"):
        b64, mime = _read_path_b64(block["path"])
        return _data_url(block.get("mime_type") or mime, b64)
    raise ValueError("OpenAI 适配层：图片的 file_id 来源不支持，请改用 url/base64/path")


def _resolve_audio(block: ContentBlock) -> tuple[str, str]:
    mime = block.get("mime_type")
    if block.get("path"):
        b64, guessed = _read_path_b64(block["path"])
        mime = mime or guessed
    elif block.get("base64"):
        b64 = block["base64"]
    else:
        raise ValueError("OpenAI 适配层：音频只支持 base64/path 来源")
    fmt = {"audio/mpeg": "mp3", "audio/wav": "wav", "audio/x-wav": "wav"}.get(mime or "")
    if fmt is None:
        raise ValueError(f"OpenAI 适配层：不支持的音频类型 {mime}（仅 wav/mp3）")
    return b64, fmt


def _file_to_part(block: ContentBlock) -> dict[str, Any]:
    if block.get("file_id"):
        return {"type": "file", "file": {"file_id": block["file_id"]}}
    filename = (block.get("extras") or {}).get("filename")
    if block.get("path"):
        b64, mime = _read_path_b64(block["path"])
        filename = filename or os.path.basename(block["path"])
    elif block.get("base64"):
        b64, mime = block["base64"], block.get("mime_type") or "application/pdf"
        filename = filename or "file"
    else:
        raise ValueError("OpenAI 适配层：文件只支持 file_id/base64/path 来源")
    return {
        "type": "file",
        "file": {"file_data": _data_url(mime, b64), "filename": filename},
    }


def _read_path_b64(path: str) -> tuple[str, str]:
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode(), mime


def _data_url(mime: str, b64: str) -> str:
    return f"data:{mime};base64,{b64}"


# ---------- 入站：OpenAI → 我们的消息 ----------


def _from_openai_completion(res: ChatCompletion) -> AIMessage:
    choice = res.choices[0]
    msg = choice.message

    reasoning = (getattr(msg, "reasoning_content", None) or "").strip()
    content: str | list[ContentBlock] = msg.content or ""
    if reasoning or msg.refusal:
        blocks: list[ContentBlock] = []
        if reasoning:
            blocks.append({"type": "reasoning", "reasoning": reasoning})
        if msg.content:
            blocks.append({"type": "text", "text": msg.content})
        if msg.refusal:
            blocks.append({"type": "refusal", "refusal": msg.refusal})
        content = blocks

    tool_calls: list[ToolCall] = []
    invalid_tool_calls: list[InvalidToolCall] = []
    for call in msg.tool_calls or []:
        if call.type != "function":
            continue
        raw = call.function.arguments
        try:
            args = json.loads(raw)
            tool_calls.append(
                {"type": "tool_call", "name": call.function.name, "args": args, "id": call.id}
            )
        except json.JSONDecodeError as e:
            invalid_tool_calls.append(
                {
                    "type": "invalid_tool_call",
                    "name": call.function.name,
                    "args": raw,
                    "error": f"参数 JSON 解析失败：{e}",
                    "id": call.id,
                }
            )

    return AIMessage(
        content=content,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_tool_calls,
        usage_metadata=_usage_to_metadata(res.usage) if res.usage else None,
        response_metadata=_response_metadata(res.model, choice.finish_reason),
    )


def _from_openai_chunk(chunk: ChatCompletionChunk) -> AIMessageChunk:
    content: str | list[ContentBlock] = ""
    tool_call_chunks: list[ToolCallChunk] = []
    response_metadata: dict[str, Any] = {}
    usage: UsageMetadata | None = None

    if chunk.choices:
        choice = chunk.choices[0]
        delta = choice.delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:  # 推理增量：以 reasoning 块下发，merge_chunks 负责聚合后回传
            content = [{"type": "reasoning", "reasoning": reasoning}]
        elif delta.content:
            content = delta.content
        for tc in delta.tool_calls or []:
            part: ToolCallChunk = {"type": "tool_call_chunk", "index": tc.index}
            if tc.id:
                part["id"] = tc.id
            if tc.function:
                if tc.function.name:
                    part["name"] = tc.function.name
                if tc.function.arguments:
                    part["args"] = tc.function.arguments
            tool_call_chunks.append(part)
        if choice.finish_reason:
            response_metadata = _response_metadata(chunk.model, choice.finish_reason)
    if chunk.usage:
        usage = _usage_to_metadata(chunk.usage)

    return AIMessageChunk(
        content=content,
        tool_call_chunks=tool_call_chunks,
        usage_metadata=usage,
        response_metadata=response_metadata,
    )


def _response_metadata(model: str, finish_reason: str | None) -> dict[str, Any]:
    return {
        "model": model,
        "finish_reason": finish_reason,
        "normalized_finish_reason": _normalize_finish_reason(finish_reason),
    }


def _normalize_finish_reason(reason: str | None) -> NormalizedFinishReason:
    mapping: dict[str, NormalizedFinishReason] = {
        "stop": "stop",
        "length": "length",
        "tool_calls": "tool_call",
        "function_call": "tool_call",
        "content_filter": "content_filter",
    }
    return mapping.get(reason or "", "other")


def _usage_to_metadata(usage: Any) -> UsageMetadata:
    meta: UsageMetadata = {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }
    in_details: dict[str, int] = {}
    # DeepSeek 风格：prompt_cache_hit_tokens / prompt_cache_miss_tokens
    cache_hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if cache_hit:
        in_details["cache_read"] = cache_hit
    cache_miss = getattr(usage, "prompt_cache_miss_tokens", None)
    if cache_miss:
        in_details["cache_miss"] = cache_miss
    # OpenAI 风格：prompt_tokens_details.cached_tokens
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    if prompt_details and getattr(prompt_details, "cached_tokens", None):
        in_details.setdefault("cache_read", prompt_details.cached_tokens)
    if in_details:
        meta["input_token_details"] = in_details
    completion_details = getattr(usage, "completion_tokens_details", None)
    if completion_details and getattr(completion_details, "reasoning_tokens", None):
        meta["output_token_details"] = {"reasoning": completion_details.reasoning_tokens}
    return meta
