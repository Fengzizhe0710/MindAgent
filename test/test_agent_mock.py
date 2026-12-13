"""Agent 核心循环（mock model 场景测试，与 claude-code-from-scratch 的 steps/scenarios 同构）。

每个测试是一个"剧本"：ScriptedModel 按序返回 AI 响应，断言 Agent 的行为轨迹
（工具调用序列、消息流转、权限判定、历史持久化），全程不触网。
"""

import json
import os

import pytest

from src import agent as agent_module
from src import memory as memory_module
from src import session as session_module
from src.message import AIMessage, HumanMessage, ToolMessage

from .conftest import FakeUI, ScriptedModel, make_usage, tc


def _text(msg):
    return msg.text if hasattr(msg, "text") else ""


class TestReactLoop:
    def test_plain_answer_no_tools(self, scripted):
        agent, fake = scripted([AIMessage(content="答案是 42", usage_metadata=make_usage())])
        ai = agent.chat("1+1?")
        assert ai.text == "答案是 42"
        assert len(fake.requests) == 1
        # 消息流：system + context + human + ai
        assert agent.messages[-1].text == "答案是 42"

    def test_single_tool_call_then_answer(self, scripted, cwd):
        f = cwd / "a.txt"
        f.write_text("hello file")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("read_file", {"file_path": str(f)}, id="c1")], usage_metadata=make_usage()),
            AIMessage(content="文件说 hello", usage_metadata=make_usage()),
        ])
        ai = agent.chat("读一下")
        assert ai.text == "文件说 hello"
        assert agent.messages[-2].name == "read_file"  # 最后一条 AI 之前是工具结果
        assert "hello file" in _text(agent.messages[-2])
        assert fake.requests[1]["messages"][-1].tool_call_id == "c1"  # 结果回喂配对

    def test_parallel_readonly_tools(self, scripted, cwd):
        (cwd / "a.txt").write_text("A")
        (cwd / "b.txt").write_text("B")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[
                tc("read_file", {"file_path": str(cwd / "a.txt")}, id="c1"),
                tc("read_file", {"file_path": str(cwd / "b.txt")}, id="c2"),
            ], usage_metadata=make_usage()),
            AIMessage(content="done"),
        ])
        agent.chat("读两个文件")
        assert fake.ui.tool_names == ["read_file", "read_file"]
        tool_msgs = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 2
        assert {m.tool_call_id for m in tool_msgs} == {"c1", "c2"}  # 按原顺序配对

    def test_invalid_tool_call_feedback(self, scripted):
        agent, fake = scripted([
            AIMessage(content="", invalid_tool_calls=[{"type": "invalid_tool_call", "name": "read_file", "args": "{bad", "error": "参数 JSON 解析失败", "id": "c1"}]),
            AIMessage(content="fixed"),
        ])
        ai = agent.chat("go")
        assert ai.text == "fixed"
        err_msgs = [m for m in agent.messages if isinstance(m, ToolMessage) and m.status == "error"]
        assert any("Invalid tool call arguments" in _text(m) for m in err_msgs)

    def test_unknown_tool_becomes_error_message(self, scripted):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("no_such_tool", {}, id="c1")]),
            AIMessage(content="ok moving on"),
        ])
        ai = agent.chat("go")
        assert ai.text == "ok moving on"
        texts = [_text(m) for m in agent.messages if isinstance(m, ToolMessage)]
        assert any("未知工具" in t for t in texts)

    def test_max_turns_stops_loop(self, scripted):
        agent, fake = scripted(
            [AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*"})])] * 5,
            max_turns=2,
        )
        agent.chat("loop")
        assert len(fake.requests) == 2

    def test_usage_accumulated(self, scripted):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*"})], usage_metadata=make_usage(100, 20)),
            AIMessage(content="done", usage_metadata=make_usage(300, 40)),
        ])
        agent.chat("work")
        assert agent.total_in == 400 and agent.total_out == 60

    def test_tool_exception_wrapped_not_raised(self, scripted):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("read_file", {"file_path": "/missing/x.txt"}, id="c1")]),
            AIMessage(content="handled"),
        ])
        ai = agent.chat("go")  # FileNotFoundError 应被包成 error ToolMessage
        assert ai.text == "handled"
        tool_msgs = [m for m in agent.messages if isinstance(m, ToolMessage)]
        assert tool_msgs[0].status == "error"
        assert "FileNotFoundError" in _text(tool_msgs[0])


class TestRetry:
    def test_retryable_error_retries(self, scripted, monkeypatch):
        monkeypatch.setattr(agent_module.Agent, "_sleep_before_retry", lambda self, attempt, err: None)
        err = agent_module.model.ProviderError("server boom", status=500, retryable=True)
        agent, fake = scripted([
            err,
            AIMessage(content="recovered"),
        ])
        ai = agent.chat("hi")
        assert ai.text == "recovered"
        assert len(fake.requests) == 2

    def test_non_retryable_raises_immediately(self, scripted):
        err = agent_module.model.ProviderError("bad request", status=400, retryable=False)
        agent, fake = scripted([err])
        with pytest.raises(agent_module.model.ProviderError):
            agent.chat("hi")
        assert len(fake.requests) == 1

    def test_retry_exhausted_raises(self, scripted, monkeypatch):
        monkeypatch.setattr(agent_module.Agent, "_sleep_before_retry", lambda self, attempt, err: None)
        err = agent_module.model.ProviderError("down", status=500, retryable=True)
        agent, fake = scripted([err] * 4)  # MAX_RETRIES=3 → 共 4 次尝试
        with pytest.raises(agent_module.model.ProviderError):
            agent.chat("hi")
        assert len(fake.requests) == 4


class TestMemoryInjection:
    def test_recall_injected_before_user_input(self, scripted, cwd):
        memory_module.save_memory(str(cwd), "部署地址", "staging", "project", "deploy to staging.example.com")
        agent, fake = scripted([AIMessage(content="部署到 staging.example.com", usage_metadata=make_usage())])
        agent.chat("staging 部署到哪？")
        # 记忆消息应在用户输入之前、metadata.source == memory
        sources = [(m.metadata or {}).get("source") for m in agent.messages]
        assert "memory" in sources
        mem_idx = sources.index("memory")
        assert isinstance(agent.messages[mem_idx + 1], HumanMessage)
        assert "staging 部署到哪" in _text(agent.messages[mem_idx + 1])

    def test_recall_dedup_within_session(self, scripted, cwd):
        memory_module.save_memory(str(cwd), "kw", "kw", "user", "uniquekw fact")
        agent, fake = scripted([
            AIMessage(content="a"),
            AIMessage(content="b"),
        ])
        agent.chat("uniquekw 是什么？")
        agent.chat("uniquekw 再说一遍")
        mem_injections = [m for m in agent.messages if (m.metadata or {}).get("source") == "memory"]
        assert len(mem_injections) == 1  # 第二次不重复注入

    def test_no_recall_when_no_match(self, scripted, cwd):
        memory_module.save_memory(str(cwd), " unrelated ", "x", "user", "nothing relevant here")
        agent, fake = scripted([AIMessage(content="ans")])
        agent.chat("完全无关的问题 zzz")
        assert not any((m.metadata or {}).get("source") == "memory" for m in agent.messages)


class TestCompact:
    def test_compact_replaces_history_with_summary(self, scripted, monkeypatch):
        agent, fake = scripted([AIMessage(content="SUMMARY: did stuff")])
        agent.messages.append(HumanMessage("old conversation"))
        assert agent.compact()
        texts = [_text(m) for m in agent.messages]
        assert any("SUMMARY: did stuff" in t for t in texts)
        assert not any(t == "old conversation" for t in texts)
        # 前缀保留：system + context + 摘要
        assert len(agent.messages) == 3
        assert (agent.messages[-1].metadata or {}).get("source") == "compact"

    def test_compact_fails_gracefully_on_empty_summary(self, scripted):
        agent, fake = scripted([AIMessage(content="")])
        agent.messages.append(HumanMessage("keep me"))
        assert not agent.compact()
        assert any(_text(m) == "keep me" for m in agent.messages)  # 历史保留


class TestPersistence:
    def test_chat_saves_session(self, scripted, cwd):
        agent, fake = scripted([AIMessage(content="hi", usage_metadata=make_usage())], persist=True)
        agent.chat("hello")
        data = session_module.load_session(str(cwd), agent.session_id)
        assert data is not None
        assert data["turns"] == 1
        human_texts = [
            m.get("content") for m in data["messages"]
            if m.get("type") == "human" and (m.get("metadata") or {}).get("source") not in ("context", "memory")
        ]
        assert "hello" in human_texts

    def test_restore_rebuilds_agent(self, scripted, cwd):
        agent, fake = scripted([AIMessage(content="saved answer", usage_metadata=make_usage(100, 20))], persist=True)
        agent.chat("remember me")
        data = session_module.load_session(str(cwd), agent.session_id)
        restored = agent_module.Agent.restore(data, ui=FakeUI())
        assert restored.session_id == agent.session_id
        assert restored.turns == 1
        assert restored.total_in == 100
        assert any(_text(m) == "remember me" for m in restored.messages)

    def test_fork_switches_session(self, scripted, cwd):
        agent, fake = scripted(
            [AIMessage(content="one"), AIMessage(content="two")], persist=True
        )
        agent.chat("first")
        agent.chat("second")
        original_id = agent.session_id
        target = agent.messages[-2]  # 最后一条用户消息（"second"）
        at = target.metadata.get("event_uuid")
        assert at
        agent.fork(at)
        assert agent.session_id != original_id
        texts = [_text(m) for m in agent.messages]
        # 分叉点（含）之前的历史保留，之后的不含
        assert "first" in texts and "second" in texts
        assert "two" not in texts
        assert session_module.load_session(str(cwd), original_id) is not None


class TestPermissionModes:
    def test_default_mode_confirm_denied(self, scripted, cwd):
        ui = FakeUI(confirm_answer="n")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("write_file", {"file_path": str(cwd / "n.txt"), "content": "x"}, id="c1")]),
            AIMessage(content="user said no"),
        ], ui=ui)
        ai = agent.chat("create")
        assert ai.text == "user said no"
        assert not (cwd / "n.txt").exists()
        assert ui.called("confirm")
        denied = [_text(m) for m in agent.messages if isinstance(m, ToolMessage) and "User denied" in _text(m)]
        assert denied

    def test_default_mode_confirm_approved(self, scripted, cwd):
        ui = FakeUI(confirm_answer="y")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("write_file", {"file_path": str(cwd / "y.txt"), "content": "ok"}, id="c1")]),
            AIMessage(content="written"),
        ], ui=ui)
        agent.chat("create")
        assert (cwd / "y.txt").read_text() == "ok"

    def test_plan_mode_denies_write_via_permission(self, scripted, cwd):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("write_file", {"file_path": str(cwd / "x.py"), "content": "x"}, id="c1")]),
            AIMessage(content="blocked"),
        ], permission_mode="plan")
        ai = agent.chat("edit")
        assert ai.text == "blocked"
        assert not (cwd / "x.py").exists()
        denied = [_text(m) for m in agent.messages if isinstance(m, ToolMessage) and "Permission denied" in _text(m)]
        assert any("Plan mode" in t for t in denied)


class TestPlanMode:
    def _plan_agent(self, scripted, cwd, ui):
        return scripted(
            [
                AIMessage(content="", tool_calls=[tc("exit_plan_mode", {}, id="c1")]),
                AIMessage(content="plan approved, implementing"),
            ],
            ui=ui, permission_mode="plan", persist=False,
        )

    def test_execute_choice(self, scripted, cwd):
        ui = FakeUI(plan_choice="execute")
        agent, fake = self._plan_agent(scripted, cwd, ui)
        assert agent.plan_file is not None
        with open(agent.plan_file, "w") as f:
            f.write("THE PLAN")
        ai = agent.chat("做吧")
        assert ai.text == "plan approved, implementing"
        assert agent.permission_mode == "acceptEdits"  # execute → acceptEdits
        assert "THE PLAN" in _text(agent.messages[-2])  # 工具结果带计划内容

    def test_clear_and_execute_rebuilds_history(self, scripted, cwd):
        ui = FakeUI(plan_choice="clear-and-execute")
        agent, fake = self._plan_agent(scripted, cwd, ui)
        with open(agent.plan_file, "w") as f:
            f.write("CLEAN PLAN")
        agent.messages.append(HumanMessage("noisy exploration"))
        ai = agent.chat("go")
        assert agent.permission_mode == "acceptEdits"
        # 历史重建：system + context + 批准消息，噪声消失
        texts = [_text(m) for m in agent.messages]
        assert not any(t == "noisy exploration" for t in texts)
        assert any("CLEAN PLAN" in t for t in texts)

    def test_keep_planning_feeds_back(self, scripted, cwd):
        ui = FakeUI(plan_choice="keep-planning", plan_feedback="再加测试")
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[tc("exit_plan_mode", {}, id="c1")]),
                AIMessage(content="", tool_calls=[tc("exit_plan_mode", {}, id="c2")]),
                AIMessage(content="revised"),
            ],
            ui=ui, permission_mode="plan",
        )
        ai = agent.chat("审计划")
        assert ai.text == "revised"
        assert agent.permission_mode == "plan"  # 仍处计划模式
        feedbacks = [_text(m) for m in agent.messages if isinstance(m, ToolMessage)]
        assert any("再加测试" in t for t in feedbacks)

    def test_manual_execute_keeps_default_mode(self, scripted, cwd):
        ui = FakeUI(plan_choice="manual-execute")
        agent, fake = self._plan_agent(scripted, cwd, ui)
        with open(agent.plan_file, "w") as f:
            f.write("P")
        agent.chat("go")
        assert agent.permission_mode == "default"  # 逐条确认 = default 模式

    def test_exit_plan_mode_outside_plan_errors(self, scripted):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("exit_plan_mode", {}, id="c1")]),
            AIMessage(content="not in plan"),
        ])
        agent.chat("x")
        texts = [_text(m) for m in agent.messages if isinstance(m, ToolMessage)]
        assert any("Not in plan mode" in t for t in texts)


class TestToolSearch:
    def test_deferred_tool_activation(self, scripted, cwd):
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("tool_search", {"query": "fetch"}, id="c1")]),
            AIMessage(content="done"),
        ])
        agent.chat("x")
        # fetch_url 仍是 deferred：tool_search 返回其 schema 供激活
        search_results = [_text(m) for m in agent.messages if isinstance(m, ToolMessage)]
        assert any('"fetch_url"' in t for t in search_results)

    def test_agent_directly_available(self, scripted, monkeypatch):
        import src.subagent as subagent_module

        monkeypatch.setattr(subagent_module, "run_subagent", lambda *a, **k: "sub-report")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("agent", {"description": "d", "prompt": "p"}, id="c1")]),
            AIMessage(content="delegated"),
        ])
        ai = agent.chat("delegate")
        assert ai.text == "delegated"
        # agent 不再 deferred：schema 直接可见，无需 tool_search 激活
        assert "agent" in [s["name"] for s in agent._active_tool_schemas()]
        assert any("sub-report" in _text(m) for m in agent.messages if isinstance(m, ToolMessage))

    def test_active_schemas_exclude_deferred(self, scripted):
        agent, fake = scripted([AIMessage(content="x")])
        schemas = agent._active_tool_schemas()
        names = [s["name"] for s in schemas]
        assert "fetch_url" not in names  # deferred 未激活
        assert "tool_search" in names
        assert "read_file" in names


class TestDisabledTools:
    def test_disabled_tool_removed(self, scripted, monkeypatch):
        monkeypatch.setattr(agent_module.config, "DISABLED_TOOLS", frozenset({"fetch_url"}))
        agent, fake = scripted([AIMessage(content="x")])
        assert all(t.name != "fetch_url" for t in agent.tools)
        assert "fetch_url" not in [s["name"] for s in agent._active_tool_schemas()]
        assert "fetch_url" not in agent.system  # 也不出现在 deferred 清单里
