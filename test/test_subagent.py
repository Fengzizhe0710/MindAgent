"""子 Agent：explore/plan 只读工具集（端到端验证）、防递归、自定义类型、agent 工具委托。"""

from src import subagent
from src.message import AIMessage


def _tc(name, args, id="c1"):
    return {"type": "tool_call", "name": name, "args": args, "id": id}


class TestRunSubagent:
    def test_explore_blocks_write_tools_end_to_end(self, cwd, scripted):
        """explore 子 agent 的工具表不含写工具：模型尝试 run_shell 会收到"未知工具"错误。"""
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[_tc("run_shell", {"command": "ls"})], usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
                AIMessage(content="cannot run shell, here is the answer"),
            ],
            cwd=str(cwd),
        )
        out = subagent.run_subagent("search", kind="explore", cwd=str(cwd), permission_mode="bypassPermissions")
        assert out == "cannot run shell, here is the answer"
        # 第二次模型调用里应包含"未知工具"错误反馈
        second_call_msgs = fake.requests[1]["messages"]
        texts = [m.text if hasattr(m, "text") else "" for m in second_call_msgs]
        assert any("未知工具" in t for t in texts)

    def test_general_allows_tools(self, cwd, scripted):
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[_tc("run_shell", {"command": "echo hi"})], usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
                AIMessage(content="shell said hi"),
            ],
            cwd=str(cwd),
        )
        out = subagent.run_subagent("run it", kind="general", cwd=str(cwd), permission_mode="bypassPermissions")
        assert out == "shell said hi"

    def test_max_turns_capped(self, cwd, scripted):
        # run_subagent 内部 Agent(max_turns=10)：给 11 轮全工具调用，验证第 10 轮后停
        turns = [
            AIMessage(content="", tool_calls=[_tc("list_files", {"pattern": "*"})], usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        ] * 11
        agent, fake = scripted(turns, cwd=str(cwd))
        out = subagent.run_subagent("loop", kind="general", cwd=str(cwd), permission_mode="bypassPermissions")
        assert len(fake.requests) == 10

    def test_subagent_cannot_spawn_subagent(self, cwd, scripted):
        """防递归：子 agent 工具表里没有 agent 工具。"""
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[_tc("agent", {"description": "d", "prompt": "p"})], usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
                AIMessage(content="agent tool unavailable"),
            ],
            cwd=str(cwd),
        )
        out = subagent.run_subagent("delegate", kind="general", cwd=str(cwd), permission_mode="bypassPermissions")
        assert out == "agent tool unavailable"
        texts = [m.text if hasattr(m, "text") else "" for m in fake.requests[1]["messages"]]
        assert any("未知工具" in t for t in texts)


class TestCustomAgents:
    def test_load_custom_agents(self, cwd):
        d = cwd / ".mindagent" / "agents"
        d.mkdir(parents=True)
        (d / "security.md").write_text(
            "---\nname: security\ndescription: sec review\nallowed-tools: read_file, grep_search\n---\nYou audit security."
        )
        agents = subagent._load_custom_agents(str(cwd))
        assert agents["security"]["system_prompt"] == "You audit security."
        assert agents["security"]["allowed_tools"] == ["read_file", "grep_search"]

    def test_custom_agent_used_as_kind(self, cwd, scripted):
        d = cwd / ".mindagent" / "agents"
        d.mkdir(parents=True)
        (d / " auditor.md".strip()).write_text("---\nname: auditor\n---\nAUDIT MODE")
        agent, fake = scripted([AIMessage(content="audit done")], cwd=str(cwd))
        out = subagent.run_subagent("check", kind="auditor", cwd=str(cwd), permission_mode="bypassPermissions")
        assert out == "audit done"
        # 自定义提示词应作为 system 出现在首个请求
        assert fake.requests[0]["messages"][0].text == "AUDIT MODE"


class TestAgentTool:
    def test_make_agent_tool_delegates(self, cwd, monkeypatch):
        calls = []

        def fake_run(prompt, **kw):
            calls.append((prompt, kw))
            return "report"

        monkeypatch.setattr(subagent, "run_subagent", fake_run)
        parent = type("P", (), {"context": type("C", (), {"cwd": str(cwd)})(), "permission_mode": "default"})()
        tool = subagent.make_agent_tool(parent)
        assert not tool.deferred  # agent 工具直接可见（不 deferred），schema 随请求下发
        out = tool.execute({"description": "desc", "prompt": "TASK", "type": "explore"})
        assert out == "report"
        assert calls[0][0] == "TASK" and calls[0][1]["kind"] == "explore"
        assert calls[0][1]["permission_mode"] == "default"


class TestPrompts:
    def test_explore_prompt_readonly(self):
        assert "READ-ONLY" in subagent.EXPLORE_PROMPT
        assert "PROHIBITED" in subagent.EXPLORE_PROMPT

    def test_plan_prompt_structure(self):
        assert "READ-ONLY" in subagent.PLAN_PROMPT
        assert "implementation plan" in subagent.PLAN_PROMPT.lower()
