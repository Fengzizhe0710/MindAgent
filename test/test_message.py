"""消息系统：序列化往返、text 提取、artifact 降级。"""

import pytest

from src.message import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


def test_text_property_from_blocks():
    m = HumanMessage(content=[{"type": "text", "text": "hello "}, {"type": "text", "text": "world"}])
    assert m.text == "hello world"


def test_to_dict_from_dict_roundtrip():
    ai = AIMessage(
        content="answer",
        tool_calls=[{"type": "tool_call", "name": "read_file", "args": {"file_path": "a.py"}, "id": "c1"}],
        invalid_tool_calls=[{"type": "invalid_tool_call", "name": "bad", "args": "{", "error": "x", "id": "c2"}],
        usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        response_metadata={"finish_reason": "stop"},
    )
    restored = AIMessage.from_dict(ai.to_dict())
    assert restored.text == "answer"
    assert restored.tool_calls[0]["name"] == "read_file"
    assert restored.invalid_tool_calls[0]["error"] == "x"
    assert restored.usage_metadata["total_tokens"] == 3


def test_all_message_types_roundtrip():
    msgs = [
        SystemMessage("sys"),
        HumanMessage("hi", metadata={"source": "memory"}),
        AIMessage(content=""),
        ToolMessage(content="result", tool_call_id="c1", name="read_file", status="error"),
    ]
    for m in msgs:
        r = type(m).from_dict(m.to_dict()) if not isinstance(m, AIMessage) else AIMessage.from_dict(m.to_dict())
        assert type(r) is type(m)
        assert r.text == m.text


def test_tool_message_artifact_serializable_kept():
    tm = ToolMessage(content="ok", tool_call_id="c1", artifact={"path": "/tmp/x"})
    assert tm.to_dict()["artifact"] == {"path": "/tmp/x"}


def test_tool_message_artifact_unserializable_dropped():
    tm = ToolMessage(content="ok", tool_call_id="c1", artifact=object())
    assert "artifact" not in tm.to_dict()


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        HumanMessage.from_dict({"type": "mystery", "content": ""})


def test_metadata_default_not_shared():
    a, b = HumanMessage("x"), HumanMessage("y")
    a.metadata["k"] = 1
    assert b.metadata == {}
