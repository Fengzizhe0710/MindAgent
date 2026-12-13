"""OpenAI 适配层（纯本地，不触网）：出站消息映射、入站响应解析、流式合并、错误归一化。"""

import json
from types import SimpleNamespace

import pytest

from src import openai_adapter as adapter
from src.message import AIMessage, HumanMessage, SystemMessage, ToolMessage


def _completion(content="", tool_calls=None, usage=None, refusal=None, finish="stop", model="m1"):
    msg = SimpleNamespace(
        content=content,
        refusal=refusal,
        tool_calls=[
            SimpleNamespace(
                type="function",
                id=t.get("id", "c1"),
                function=SimpleNamespace(name=t["name"], arguments=json.dumps(t.get("args", {}))),
            )
            for t in (tool_calls or [])
        ],
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


class TestToOpenAI:
    def test_roles(self):
        out = adapter.to_openai_messages(
            [SystemMessage("s"), HumanMessage("h"), AIMessage(content="a"), ToolMessage(content="t", tool_call_id="c1")]
        )
        assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
        assert out[3]["tool_call_id"] == "c1"

    def test_ai_tool_calls_translated(self):
        ai = AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "f", "args": {"x": 1}, "id": "c9"}])
        out = adapter.to_openai_messages([ai])[0]
        assert out["tool_calls"][0]["function"]["name"] == "f"
        assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {"x": 1}

    def test_invalid_tool_call_passed_through(self):
        ai = AIMessage(content="", invalid_tool_calls=[{"type": "invalid_tool_call", "name": "f", "args": "{bad", "error": "e", "id": "c8"}])
        out = adapter.to_openai_messages([ai])[0]
        assert out["tool_calls"][0]["id"] == "c8"
        assert out["tool_calls"][0]["function"]["arguments"] == "{bad"

    def test_error_tool_message_marked(self):
        tm = ToolMessage(content="boom", tool_call_id="c1", status="error")
        out = adapter.to_openai_messages([tm])[0]
        assert out["content"].startswith("ERROR: ")

    def test_tool_media_degrades_to_user_message(self):
        tm = ToolMessage(
            tool_call_id="c1",
            content=[{"type": "text", "text": "see"}, {"type": "image", "url": "https://x/y.png"}],
        )
        out = adapter.to_openai_messages([tm])
        assert out[0]["content"] == "see"
        assert out[1]["role"] == "user"

    def test_unknown_message_type(self):
        from src.message import BaseMessage

        class Weird(BaseMessage):
            type = "weird"

        with pytest.raises(ValueError):
            adapter.to_openai_messages([Weird("?")])


class TestFromOpenAI:
    def test_plain_text(self):
        ai = adapter._from_openai_completion(_completion(content="hi", usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)))
        assert ai.text == "hi"
        assert ai.usage_metadata["input_tokens"] == 3

    def test_tool_call_and_finish_reason(self):
        res = _completion(tool_calls=[{"name": "f", "args": {"a": 1}, "id": "c1"}], finish="tool_calls")
        ai = adapter._from_openai_completion(res)
        assert ai.tool_calls[0]["args"] == {"a": 1}
        assert ai.response_metadata["normalized_finish_reason"] == "tool_call"

    def test_invalid_args_become_invalid_tool_call(self):
        msg = SimpleNamespace(content="", refusal=None, tool_calls=[SimpleNamespace(type="function", id="c1", function=SimpleNamespace(name="f", arguments="{oops"))])
        res = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=None, model="m")
        ai = adapter._from_openai_completion(res)
        assert ai.tool_calls == []
        assert ai.invalid_tool_calls[0]["name"] == "f"

    def test_refusal_block(self):
        res = _completion(content="partial", refusal="nope")
        ai = adapter._from_openai_completion(res)
        assert any(b["type"] == "refusal" for b in ai.content_blocks)

    def test_cache_and_reasoning_details(self):
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=SimpleNamespace(cached_tokens=7),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=3),
        )
        ai = adapter._from_openai_completion(_completion(usage=usage))
        assert ai.usage_metadata["input_token_details"]["cache_read"] == 7
        assert ai.usage_metadata["output_token_details"]["reasoning"] == 3

    def test_deepseek_style_cache(self):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_cache_hit_tokens=8)
        ai = adapter._from_openai_completion(_completion(usage=usage))
        assert ai.usage_metadata["input_token_details"]["cache_read"] == 8

    def test_finish_reason_mapping(self):
        assert adapter._normalize_finish_reason("stop") == "stop"
        assert adapter._normalize_finish_reason("length") == "length"
        assert adapter._normalize_finish_reason("content_filter") == "content_filter"
        assert adapter._normalize_finish_reason(None) == "other"


class TestMergeChunks:
    def test_merge_single_complete_chunk(self):
        from src.message import AIMessageChunk

        c1 = AIMessageChunk(content="he")
        c2 = AIMessageChunk(
            content="llo",
            tool_call_chunks=[
                {"type": "tool_call_chunk", "index": 0, "id": "c1", "name": "f", "args": '{"a":'},
                {"type": "tool_call_chunk", "index": 0, "args": " 1}"},
            ],
            usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
        )
        merged = adapter.merge_chunks([c1, c2])
        assert merged.text == "hello"
        assert merged.tool_calls[0]["args"] == {"a": 1}
        assert merged.usage_metadata["total_tokens"] == 3

    def test_merge_invalid_json_args(self):
        from src.message import AIMessageChunk

        c = AIMessageChunk(tool_call_chunks=[{"type": "tool_call_chunk", "index": 0, "id": "c1", "name": "f", "args": "{bad"}])
        merged = adapter.merge_chunks([c])
        assert merged.tool_calls == []
        assert merged.invalid_tool_calls[0]["error"].startswith("参数 JSON 解析失败")


class TestReasoningEcho:
    """thinking 模型要求把 reasoning_content 原样回传，否则带工具的第二轮会 400。"""

    @pytest.fixture(autouse=True)
    def _reset_flag(self):
        adapter._ECHO_EMPTY_REASONING = False
        yield
        adapter._ECHO_EMPTY_REASONING = False

    def test_completion_keeps_reasoning_block(self):
        msg = SimpleNamespace(content="answer", refusal=None, tool_calls=[], reasoning_content="think first")
        res = SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None, model="m")
        ai = adapter._from_openai_completion(res)
        assert [b["type"] for b in ai.content_blocks] == ["reasoning", "text"]
        assert ai.content_blocks[0]["reasoning"] == "think first"
        assert ai.text == "answer"

    def test_reasoning_is_echoed_back(self):
        ai = AIMessage(content=[{"type": "reasoning", "reasoning": "hmm"}, {"type": "text", "text": "ok"}])
        out = adapter.to_openai_messages([ai])[0]
        assert out["reasoning_content"] == "hmm"
        assert out["content"] == "ok"

    def test_missing_reasoning_echoed_when_flag_on(self):
        adapter._ECHO_EMPTY_REASONING = True
        out = adapter.to_openai_messages([AIMessage(content="no reasoning")])[0]
        assert out["reasoning_content"] == ""

    def test_missing_reasoning_omitted_by_default(self):
        out = adapter.to_openai_messages([AIMessage(content="no reasoning")])[0]
        assert "reasoning_content" not in out

    def test_merge_chunks_keeps_reasoning(self):
        from src.message import AIMessageChunk

        chunks = [
            AIMessageChunk(content=[{"type": "reasoning", "reasoning": "step1 "}]),
            AIMessageChunk(content=[{"type": "reasoning", "reasoning": "step2"}]),
            AIMessageChunk(content="final"),
        ]
        merged = adapter.merge_chunks(chunks)
        assert merged.content_blocks[0] == {"type": "reasoning", "reasoning": "step1 step2"}
        assert merged.text == "final"

    def test_reasoning_error_detected(self):
        assert adapter._is_reasoning_echo_error(Exception("The `reasoning_content` in the thinking mode must be passed back"))
        assert not adapter._is_reasoning_echo_error(Exception("rate limited"))

    def test_recover_rebuilds_params(self):
        err = Exception("The `reasoning_content` in the thinking mode must be passed back to the API")
        params = adapter._recover_reasoning_echo(err, [AIMessage(content="x")], None, None, 16, None)
        assert params is not None
        assert params["messages"][0]["reasoning_content"] == ""
        assert adapter._ECHO_EMPTY_REASONING is True

    def test_recover_skipped_for_other_errors(self):
        assert adapter._recover_reasoning_echo(Exception("boom"), [AIMessage("x")], None, None, 16, None) is None


class TestProviderError:
    def test_network_error_retryable(self):
        err = adapter._to_provider_error(ConnectionError("reset"))
        assert err.retryable and err.status is None

    def test_status_mapping(self):
        for status, retryable in [(408, True), (429, True), (500, True), (400, False), (401, False)]:
            e = adapter.ProviderError("x", status=status, retryable=retryable)
            assert adapter._to_provider_error(e) is e  # 已是 ProviderError 原样返回

    def test_sdk_error_translation(self):
        sdk = Exception("boom")
        sdk.status_code = 429
        err = adapter._to_provider_error(sdk)
        assert err.status == 429 and err.retryable

    def test_sdk_4xx_not_retryable(self):
        sdk = Exception("bad")
        sdk.status_code = 400
        assert not adapter._to_provider_error(sdk).retryable


class TestBuildParams:
    def test_tools_wrapped_as_functions(self):
        params = adapter._build_params([HumanMessage("hi")], [{"name": "f", "description": "d", "input_schema": {"type": "object"}}], None, 4096, None)
        assert params["tools"][0]["type"] == "function"
        assert params["tools"][0]["function"]["name"] == "f"
        assert params["max_completion_tokens"] == 4096

    def test_temperature_only_when_set(self):
        assert "temperature" not in adapter._build_params([HumanMessage("x")], None, None, 1, None)
        assert adapter._build_params([HumanMessage("x")], None, None, 1, 0.5)["temperature"] == 0.5
