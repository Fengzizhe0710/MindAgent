"""基础执行循环（ablation baseline）的 mock model 场景测试。"""

import pytest

from src import basic_agent as basic_module
from src.message import AIMessage

from .conftest import ScriptedModel, make_usage, tc


@pytest.fixture
def basic(monkeypatch):
    """patch 好 model，返回 (BasicAgent, mock)；与 conftest 的 scripted 同构。"""

    def _make(turns, **kwargs):
        fake = ScriptedModel(turns)
        monkeypatch.setattr(basic_module, "model", fake)
        return basic_module.BasicAgent(**kwargs), fake

    return _make


class TestBasicLoop:
    def test_plain_answer(self, basic):
        agent, fake = basic([AIMessage(content="done", usage_metadata=make_usage())])
        ai = agent.run("task")
        assert ai.text == "done"
        assert agent.stop_reason == "completed"
        assert agent.steps == 1
        assert {t["name"] for t in fake.requests[0]["tools"]} == set(basic_module.BASIC_TOOLS)

    def test_tool_roundtrip_and_usage(self, basic, cwd):
        f = cwd / "a.txt"
        f.write_text("hello")
        agent, fake = basic([
            AIMessage(content="", tool_calls=[tc("read_file", {"file_path": str(f)}, id="c1")], usage_metadata=make_usage(100, 20)),
            AIMessage(content="读完了", usage_metadata=make_usage(200, 30)),
        ])
        ai = agent.run("读文件")
        assert ai.text == "读完了"
        assert agent.total_in == 300 and agent.total_out == 50
        assert fake.requests[1]["messages"][-1].tool_call_id == "c1"
        assert "hello" in fake.requests[1]["messages"][-1].content

    def test_max_steps_stop(self, basic, cwd):
        (cwd / "a.txt").write_text("A")
        agent, fake = basic([
            AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*.txt"})], usage_metadata=make_usage()),
        ], max_steps=1)
        agent.run("task")
        assert agent.stop_reason == "max_steps"
        assert agent.steps == 1

    def test_tool_error_fed_back(self, basic, cwd):
        agent, fake = basic([
            AIMessage(content="", tool_calls=[tc("read_file", {"file_path": str(cwd / "missing.txt")}, id="c1")], usage_metadata=make_usage()),
            AIMessage(content="文件不存在", usage_metadata=make_usage()),
        ])
        ai = agent.run("读不存在的文件")
        assert ai.text == "文件不存在"
        result = fake.requests[1]["messages"][-1]
        assert result.status == "error"  # 异常包成 error 结果回喂，不外抛
