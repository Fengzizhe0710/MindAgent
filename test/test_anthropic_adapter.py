"""Anthropic 适配层（纯本地，不触网）：出站消息规整、入站块翻译、流事件映射、缓存 usage。"""

from types import SimpleNamespace

import pytest

from src import anthropic_adapter as aa
from src.message import AIMessage, HumanMessage, SystemMessage, ToolMessage


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _msg(content, stop_reason="end_turn", usage=None, model="claude-test"):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=usage or SimpleNamespace(input_tokens=10, output_tokens=5),
        model=model,
    )


class TestOutbound:
    def test_system_extracted_to_top_level(self):
        system, rest = aa._split_system([SystemMessage("S1"), HumanMessage("hi"), SystemMessage("S2")])
        assert system == "S1\n\nS2"
        assert len(rest) == 1

    def test_roles_and_tool_merging(self):
        msgs = [
            SystemMessage("sys"),
            HumanMessage("do it"),
            AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "f", "args": {"x": 1}, "id": "c1"}]),
            ToolMessage(content="r1", tool_call_id="c1", name="f"),
            ToolMessage(content="bad", tool_call_id="c2", name="g", status="error"),
            AIMessage(content="done"),
        ]
        out = aa.to_anthropic_messages(msgs)
        assert "system" not in out[0]
        # 两条 ToolMessage 合并为一条 user 消息的两个 tool_result 块
        assert out[1]["content"][0] == {"type": "tool_use", "id": "c1", "name": "f", "input": {"x": 1}}
        merged = out[2]
        assert merged["role"] == "user" and len(merged["content"]) == 2
        assert merged["content"][0] == {"type": "tool_result", "tool_use_id": "c1", "content": "r1"}
        assert merged["content"][1]["is_error"] is True
        assert out[3] == {"role": "assistant", "content": [{"type": "text", "text": "done"}]}

    def test_tool_result_text_shorthand(self):
        out = aa.to_anthropic_messages(
            [AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "f", "args": {}, "id": "c1"}]),
             ToolMessage(content="plain", tool_call_id="c1")]
        )
        assert out[1]["content"][0]["content"] == "plain"  # 单文本块用简写字符串

    def test_ai_reasoning_dropped(self):
        ai = AIMessage(content=[{"type": "reasoning", "reasoning": "hmm"}, {"type": "text", "text": "ans"}])
        out = aa.to_anthropic_messages([ai])[0]
        assert out["content"] == [{"type": "text", "text": "ans"}]

    def test_refusal_becomes_text(self):
        ai = AIMessage(content=[{"type": "refusal", "refusal": "cannot"}])
        assert aa.to_anthropic_messages([ai])[0]["content"][0]["text"] == "cannot"

    def test_tools_flat_schema(self):
        params = aa._build_params(
            [HumanMessage("hi")],
            [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
            None, 4096, 0.3,
        )
        assert params["tools"][0] == {"name": "f", "description": "d", "input_schema": {"type": "object"}}
        assert params["max_tokens"] == 4096 and params["temperature"] == 0.3

    def test_image_block_base64(self):
        out = aa.to_anthropic_messages(
            [HumanMessage(content=[{"type": "image", "base64": "QUJD", "mime_type": "image/png"}])]
        )
        src = out[0]["content"][0]["source"]
        assert src["type"] == "base64" and src["media_type"] == "image/png" and src["data"] == "QUJD"

    def test_unsupported_block_raises(self):
        with pytest.raises(ValueError, match="不支持的块类型"):
            aa.to_anthropic_messages([HumanMessage(content=[{"type": "video", "url": "x"}])])


class TestInbound:
    def test_full_message(self):
        m = _msg(
            [_text("hi"), SimpleNamespace(type="tool_use", id="c1", name="f", input={"a": 1}),
             SimpleNamespace(type="thinking", thinking="hmm", signature="sig")],
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=3, cache_creation_input_tokens=2),
        )
        ai = aa._from_anthropic_message(m)
        assert ai.text == "hi"
        assert ai.tool_calls[0]["args"] == {"a": 1}
        reasoning = [b for b in ai.content_blocks if b["type"] == "reasoning"][0]
        assert reasoning["extras"]["signature"] == "sig"
        assert ai.response_metadata["normalized_finish_reason"] == "tool_call"
        assert ai.usage_metadata["input_token_details"] == {"cache_read": 3, "cache_write": 2}

    def test_stop_reason_mapping(self):
        assert aa._normalize_stop_reason("end_turn") == "stop"
        assert aa._normalize_stop_reason("max_tokens") == "length"
        assert aa._normalize_stop_reason("tool_use") == "tool_call"
        assert aa._normalize_stop_reason(None) == "other"

    def test_text_only_content_flattens(self):
        ai = aa._from_anthropic_message(_msg([_text("a"), _text("b")]))
        assert ai.content == "ab"


def _stream_events():
    return iter([
        SimpleNamespace(type="message_start", message=SimpleNamespace(model="claude-x", usage=SimpleNamespace(input_tokens=10, output_tokens=0))),
        SimpleNamespace(type="content_block_start", index=0, content_block=SimpleNamespace(type="text")),
        SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="text_delta", text="he")),
        SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="text_delta", text="llo")),
        SimpleNamespace(type="content_block_stop", index=0),
        SimpleNamespace(type="content_block_start", index=1, content_block=SimpleNamespace(type="tool_use", id="c1", name="f", input={})),
        SimpleNamespace(type="content_block_delta", index=1, delta=SimpleNamespace(type="input_json_delta", partial_json='{"a":')),
        SimpleNamespace(type="content_block_delta", index=1, delta=SimpleNamespace(type="input_json_delta", partial_json=" 1}")),
        SimpleNamespace(type="content_block_stop", index=1),
        SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="tool_use"), usage=SimpleNamespace(input_tokens=10, output_tokens=7)),
        SimpleNamespace(type="message_stop"),
    ])


class TestStream:
    def test_event_translation_and_merge(self, monkeypatch):
        client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: _stream_events()))
        monkeypatch.setattr(aa, "_get_client", lambda: client)
        chunks = list(aa.stream_chat([HumanMessage("hi")]))
        merged = aa.merge_chunks(chunks)
        assert merged.text == "hello"
        assert merged.tool_calls[0]["name"] == "f"
        assert merged.tool_calls[0]["args"] == {"a": 1}
        assert merged.usage_metadata["output_tokens"] == 7
        assert merged.response_metadata["normalized_finish_reason"] == "tool_call"

    def test_chat_uses_messages_create(self, monkeypatch):
        created = {}

        class FakeMessages:
            def create(self, **params):
                created.update(params)
                return _msg([_text("ok")])

            def stream(self, **params):
                return iter(())

        monkeypatch.setattr(aa, "_get_client", lambda: SimpleNamespace(messages=FakeMessages()))
        ai = aa.chat([SystemMessage("s"), HumanMessage("hi")], tools=[{"name": "f", "description": "d", "input_schema": {}}])
        assert ai.text == "ok"
        assert created["system"] == "s"
        assert created["tools"][0]["name"] == "f"

    def test_sdk_error_mapped(self, monkeypatch):
        class FakeMessages:
            def create(self, **params):
                err = Exception("rate limit")
                err.status_code = 429
                raise err

        monkeypatch.setattr(aa, "_get_client", lambda: SimpleNamespace(messages=FakeMessages()))
        with pytest.raises(aa.ProviderError) as e:
            aa.chat([HumanMessage("hi")])
        assert e.value.status == 429 and e.value.retryable
