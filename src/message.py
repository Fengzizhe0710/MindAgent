"""MindAgent 消息系统"""

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, NotRequired, TypedDict, Union

# ---------- 标准内容块（TypedDict，type 字段判别） ----------

# 核心文本与逻辑类
class TextContentBlock(TypedDict):
    type: Literal["text"]
    text: str
    annotations: NotRequired[list[dict[str, Any]]]
    extras: NotRequired[dict[str, Any]]


class ReasoningContentBlock(TypedDict):
    type: Literal["reasoning"]
    reasoning: str
    extras: NotRequired[dict[str, Any]]  # 厂商私有数据，如 Anthropic 的 signature


class RefusalContentBlock(TypedDict):
    type: Literal["refusal"]
    refusal: str
    extras: NotRequired[dict[str, Any]]


# 多模态媒体类
class _MediaBlockBase(TypedDict):
    url: NotRequired[str]
    base64: NotRequired[str]
    file_id: NotRequired[str]
    path: NotRequired[str]
    mime_type: NotRequired[str]
    extras: NotRequired[dict[str, Any]]


class ImageContentBlock(_MediaBlockBase):
    type: Literal["image"]


class AudioContentBlock(_MediaBlockBase):
    type: Literal["audio"]


class VideoContentBlock(_MediaBlockBase):
    type: Literal["video"]


class FileContentBlock(_MediaBlockBase):
    type: Literal["file"]


# 兼容与扩展类
class PlainTextContentBlock(TypedDict):
    type: Literal["text-plain"]
    text: str
    mime_type: NotRequired[str]


class NonStandardContentBlock(TypedDict):
    type: Literal["non_standard"]
    value: dict[str, Any]


ContentBlock = Union[
    TextContentBlock,
    ReasoningContentBlock,
    RefusalContentBlock,
    ImageContentBlock,
    AudioContentBlock,
    VideoContentBlock,
    FileContentBlock,
    PlainTextContentBlock,
    NonStandardContentBlock,
]

# ---------- 工具调用（AIMessage 的字段元素类型） ----------


class ToolCall(TypedDict):
    type: Literal["tool_call"]
    name: str
    args: dict[str, Any]
    id: str


class InvalidToolCall(TypedDict):
    type: Literal["invalid_tool_call"]
    name: NotRequired[str]
    args: NotRequired[Any]
    error: NotRequired[str]
    id: NotRequired[str]


class ToolCallChunk(TypedDict):
    """流式工具调用片段：args 是部分 JSON 字符串，按 index 归属同一次调用。"""

    type: Literal["tool_call_chunk"]
    name: NotRequired[str]
    args: NotRequired[str]
    id: NotRequired[str]
    index: NotRequired[int]


# ---------- 用量与停止原因 ----------


class UsageMetadata(TypedDict):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_token_details: NotRequired[dict[str, int]]  # cache_read / audio ...
    output_token_details: NotRequired[dict[str, int]]  # reasoning / audio ...


# 跨厂商归一化的停止原因，存于 AIMessage.response_metadata["normalized_finish_reason"]
NormalizedFinishReason = Literal[
    "stop",
    "length",
    "context_exceeded",
    "tool_call",
    "content_filter",
    "refusal",
    "error",
    "other",
]

# ---------- 消息类型 ----------


@dataclass
class BaseMessage:
    content: str | list[ContentBlock] = ""
    name: str | None = None
    id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    type: ClassVar[str] = "base"

    @property
    def content_blocks(self) -> list[ContentBlock]:
        if isinstance(self.content, str):
            return [{"type": "text", "text": self.content}] if self.content else []
        return self.content

    @property
    def text(self) -> str:
        return "".join(
            b["text"] for b in self.content_blocks if b["type"] == "text"
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type, "content": self.content}
        if self.name is not None:
            d["name"] = self.name
        if self.id is not None:
            d["id"] = self.id
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BaseMessage":
        base: dict[str, Any] = {
            "content": d.get("content", ""),
            "name": d.get("name"),
            "id": d.get("id"),
            "metadata": d.get("metadata") or {},
        }
        type_ = d.get("type")
        if type_ == "system":
            return SystemMessage(**base)
        if type_ == "human":
            return HumanMessage(**base)
        if type_ == "ai":
            return AIMessage(
                **base,
                tool_calls=d.get("tool_calls") or [],
                invalid_tool_calls=d.get("invalid_tool_calls") or [],
                usage_metadata=d.get("usage_metadata"),
                response_metadata=d.get("response_metadata") or {},
            )
        if type_ == "tool":
            return ToolMessage(
                **base,
                tool_call_id=d.get("tool_call_id", ""),
                status=d.get("status", "success"),
                artifact=d.get("artifact"),
            )
        raise ValueError(f"未知消息类型：{type_}")


@dataclass
class SystemMessage(BaseMessage):
    type: ClassVar[str] = "system"


@dataclass
class HumanMessage(BaseMessage):
    type: ClassVar[str] = "human"


@dataclass
class AIMessage(BaseMessage):
    tool_calls: list[ToolCall] = field(default_factory=list)
    invalid_tool_calls: list[InvalidToolCall] = field(default_factory=list)
    usage_metadata: UsageMetadata | None = None
    response_metadata: dict[str, Any] = field(default_factory=dict)

    type: ClassVar[str] = "ai"

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.invalid_tool_calls:
            d["invalid_tool_calls"] = self.invalid_tool_calls
        if self.usage_metadata is not None:
            d["usage_metadata"] = self.usage_metadata
        if self.response_metadata:
            d["response_metadata"] = self.response_metadata
        return d


@dataclass
class AIMessageChunk(AIMessage):
    """流式输出的增量块：content 为增量文本，tool_call_chunks 为部分工具调用。"""

    tool_call_chunks: list[ToolCallChunk] = field(default_factory=list)

    type: ClassVar[str] = "AIMessageChunk"


@dataclass
class ToolMessage(BaseMessage):
    tool_call_id: str = ""
    status: Literal["success", "error"] = "success"
    artifact: Any = None  # 程序可访问但不发给模型的数据

    type: ClassVar[str] = "tool"

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["tool_call_id"] = self.tool_call_id
        d["status"] = self.status
        if self.artifact is not None:
            try:
                json.dumps(self.artifact)
                d["artifact"] = self.artifact
            except (TypeError, ValueError):
                pass  # artifact 不可序列化时丢弃（它本来就不发给模型）
        return d
