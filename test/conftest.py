"""MindAgent 测试共享设施：隔离环境 + FakeUI + ScriptedModel（mock provider）。

mock 思路与 claude-code-from-scratch 的 mock_anthropic 同构：模型不触网，
按预设脚本逐轮响应（借鉴其 steps/scenarios 的场景测试思想，进程内实现）。
agent.py 顶部是 `from . import openai_adapter as model`，因此 patch 目标是
src.agent 模块命名空间里的 model（monkeypatch.setattr(agent_module, "model", fake)）；
permissions.classify_command 在函数内动态 import，patch src.openai_adapter.chat 即可。
"""

import pytest

from src import agent as agent_module
from src import config, permissions, tool
from src.message import AIMessage, AIMessageChunk

USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


def make_usage(input_tokens=100, output_tokens=20):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def tc(name, args=None, id="call_1"):
    """构造一个 tool_call 元素。"""
    return {"type": "tool_call", "name": name, "args": args or {}, "id": id}


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """每个测试一个隔离沙盒：HOME、会话根、记忆根全部重定向到 tmp，chdir 到空工作目录。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(config, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    monkeypatch.setattr(config, "MEMORY_ROOT", str(tmp_path / "memory"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    tool._read_state.clear()
    permissions._classify_cache.clear()
    yield work


@pytest.fixture
def cwd(isolated_env):
    """当前隔离工作目录（Path）。"""
    return isolated_env


class FakeUI:
    """记录全部 UI 钩子的调用；confirm / plan_approval 可编程返回值。"""

    def __init__(self, confirm_answer="y", plan_choice="execute", plan_feedback=""):
        self.calls: list[tuple] = []
        self.confirm_answer = confirm_answer
        self.plan_choice = plan_choice
        self.plan_feedback = plan_feedback

    def __getattr__(self, name):
        def _record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
        return _record

    def confirm(self, message):
        self.calls.append(("confirm", (message,), {}))
        return self.confirm_answer

    def plan_approval(self, plan_content):
        self.calls.append(("plan_approval", (plan_content,), {}))
        return {"choice": self.plan_choice, "feedback": self.plan_feedback}

    def called(self, name) -> list[tuple]:
        return [c for c in self.calls if c[0] == name]

    @property
    def tool_names(self) -> list[str]:
        return [c[1][0] for c in self.called("tool_use")]


class ScriptedModel:
    """按脚本逐轮响应的 mock provider。

    turns 元素为 AIMessage（本轮返回）或 Exception（本轮调用时抛出，用于重试测试）。
    记录每次调用收到的 messages/tools，供轨迹断言（"该先 recall 后回答"这类性质）。
    """

    ProviderError = agent_module.model.ProviderError

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests: list[dict] = []

    def chat(self, messages, tools=None, model=None, max_tokens=4096, temperature=None):
        self.requests.append({"messages": list(messages), "tools": tools})
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream_chat(self, messages, tools=None, model=None, max_tokens=4096, temperature=None):
        self.requests.append({"messages": list(messages), "tools": tools})
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        # Agent 只消费 merge_chunks 的结果：chunk 直接携带完整 tool_calls，
        # 等价于真实流逐段拼接后的最终 AIMessage。
        yield AIMessageChunk(
            content=item.content,
            tool_calls=list(item.tool_calls),
            invalid_tool_calls=list(item.invalid_tool_calls),
            usage_metadata=item.usage_metadata,
            response_metadata=item.response_metadata,
        )

    def merge_chunks(self, chunks):
        assert len(chunks) == 1
        c = chunks[0]
        # 与 openai_adapter.merge_chunks 一致：返回 AIMessage（非 Chunk），可直接入历史/持久化
        return AIMessage(
            content=c.content,
            tool_calls=c.tool_calls,
            invalid_tool_calls=c.invalid_tool_calls,
            usage_metadata=c.usage_metadata,
            response_metadata=c.response_metadata,
        )


@pytest.fixture
def fake_ui():
    return FakeUI()


@pytest.fixture
def scripted(monkeypatch):
    """用法：agent, fake = scripted([turn1, turn2]) → patch 好 model，返回 (agent, mock)。

    fake.requests 记录了每次模型调用收到的 messages/tools，供轨迹断言。
    """

    def _make(turns, ui=None, cwd=None, **agent_kwargs):
        fake = ScriptedModel(turns)
        monkeypatch.setattr(agent_module, "model", fake)
        kwargs = {"ui": ui or FakeUI(), "persist": False}
        if cwd:
            kwargs["cwd"] = cwd
        kwargs.update(agent_kwargs)
        fake.ui = kwargs["ui"]  # 供 tool_names 等轨迹断言
        return agent_module.Agent(**kwargs), fake

    return _make
