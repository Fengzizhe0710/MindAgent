"""MindAgent 场景测试：ScriptedModel 驱动真实代码，断言行为。

运行：.venv/bin/python test/run_tests.py（零新增依赖，全离线）。
"""

import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config

config.init(
    MEMORY_ROOT=tempfile.mkdtemp(),
    SESSIONS_ROOT=tempfile.mkdtemp(),
)

from src import memory, skills
from src.agent import Agent
from src.context import ContextManager, SNIP_PLACEHOLDER
from src.message import AIMessage, HumanMessage, ToolMessage
from src.permissions import check_permission
from test.mock_model import ScriptedModel


class QuietUI:
    def __getattr__(self, name):
        return lambda *a, **k: None


def make_agent(cwd, **kwargs):
    kwargs.setdefault("persist", False)
    kwargs.setdefault("use_stream", False)
    return Agent(ui=QuietUI(), cwd=cwd, **kwargs)


def test_memory_recall_and_dedup():
    cwd = tempfile.mkdtemp()
    memory.save_memory(cwd, "部署地址", "staging", "project", "The staging deploy target is https://staging.example.com")
    a = make_agent(cwd)
    a.chat("我该部署到哪？")
    assert sum(1 for m in a.messages if m.metadata.get("source") == "memory") == 1
    a.chat("部署还有什么要注意的？")
    assert sum(1 for m in a.messages if m.metadata.get("source") == "memory") == 1, "同记忆不重复注入"
    print("  ✓ 记忆召回 + 会话内去重")


def test_memory_decay_and_freshness():
    cwd = tempfile.mkdtemp()
    memory.save_memory(cwd, "地址", "staging", "project", "The staging deploy target is https://staging.example.com")
    entries = memory.list_memories(cwd)
    old = time.time() - 60 * 86400
    os.utime(os.path.join(memory.memory_dir(cwd), entries[0].filename), (old, old))
    r = memory.recall_memories(cwd, "staging deploy")
    assert "Outdated?" in r and "60 days ago" in r
    print("  ✓ 记忆时间衰减与过期警告")


def test_read_before_write():
    cwd = tempfile.mkdtemp()
    target = os.path.join(cwd, "a.py")
    with open(target, "w") as f:
        f.write("x=1")
    from src.tool import get_tool
    try:
        get_tool("edit_file").execute({"file_path": target, "old_string": "x=1", "new_string": "x=2"})
        raise AssertionError("盲改应被拦截")
    except ValueError as e:
        assert "read_file" in str(e)
    get_tool("read_file").execute({"file_path": target})
    result = get_tool("edit_file").execute({"file_path": target, "old_string": "x=1", "new_string": "x=2"})
    assert "Successfully edited" in result and "+ x=2" in result
    print("  ✓ 先读后写拦截与编辑 diff")


def test_edit_quote_normalization():
    cwd = tempfile.mkdtemp()
    target = os.path.join(cwd, "q.py")
    with open(target, "w") as f:
        f.write('say("hello")')
    from src.tool import get_tool
    get_tool("read_file").execute({"file_path": target})
    result = get_tool("edit_file").execute({"file_path": target, "old_string": "say(“hello”)", "new_string": 'say("hi")'})
    assert "Successfully edited" in result and "quote normalization" in result
    print("  ✓ 弯引号归一化编辑")


def test_permissions_matrix():
    cwd = tempfile.mkdtemp()
    assert check_permission("read_file", {"file_path": "x"}, cwd=cwd)[0] == "allow"
    assert check_permission("run_shell", {"command": "rm -rf /tmp/x"}, cwd=cwd)[0] == "confirm"
    assert check_permission("run_shell", {"command": "npm test"}, cwd=cwd)[0] == "allow"
    assert check_permission("run_shell", {"command": "ls"}, mode="plan", cwd=cwd)[0] == "deny"
    assert check_permission("run_shell", {"command": "rm -rf /tmp/x"}, mode="bypassPermissions", cwd=cwd)[0] == "allow"
    print("  ✓ 权限判定矩阵")


def test_react_loop_and_invalid_call():
    cwd = tempfile.mkdtemp()
    model = ScriptedModel()
    model.push_tool_call("list_files", {"pattern": "**/*"})
    model.push_invalid_tool_call("read_file", "{bad json")
    model.push_text("完成")
    model.install()
    try:
        a = make_agent(cwd)
        a.chat("看看项目")
    finally:
        model.uninstall()
    types = [type(m).__name__ for m in a.messages]
    assert "ToolMessage" in types
    assert a.turns == 1
    print("  ✓ ReAct 循环 + invalid_tool_call 通道")


def test_snip_and_microcompact():
    cm = ContextManager(tempfile.mkdtemp(), context_window=100_000)
    msgs = [HumanMessage("任务")]
    for i in range(5):
        msgs.append(ToolMessage(content="x" * 1000, tool_call_id=f"t{i}", name="read_file"))
    msgs.append(AIMessage(content="好", usage_metadata={"input_tokens": 50_000, "output_tokens": 1, "total_tokens": 50_001}))
    cm.last_call_time = time.time() - 400  # 缓存冷
    released = cm.microcompact(msgs)
    cleared = sum(1 for m in msgs if isinstance(m, ToolMessage) and m.content == SNIP_PLACEHOLDER)
    assert cleared == 2 and released == 2000
    cm2 = ContextManager(tempfile.mkdtemp(), context_window=100_000)
    cm2.last_call_time = time.time() - 10  # 缓存热且 <75%
    msgs2 = [HumanMessage("任务")]
    for i in range(5):
        msgs2.append(ToolMessage(content="x", tool_call_id=f"t{i}", name="read_file"))
    msgs2.append(AIMessage(content="好", usage_metadata={"input_tokens": 45_000, "output_tokens": 1, "total_tokens": 45_001}))
    assert cm2.snip_stale_results(msgs2) == 0
    print("  ✓ snip 与 microcompact 分层触发")


def test_budget_truncation():
    cm = ContextManager(tempfile.mkdtemp(), context_window=100_000)
    cm.last_input_tokens([AIMessage(content="x", usage_metadata={"input_tokens": 40_000, "output_tokens": 1, "total_tokens": 40_001})])
    r = cm.truncate_tool_result("x" * 30_000)
    assert "Full output saved to" in r  # 60% 利用率 → 预算 20.1K
    print("  ✓ budget 动态截断")


def test_session_replay_and_fork():
    from src import session
    cwd = tempfile.mkdtemp()
    os.chdir(cwd)  # restore 默认取 os.getcwd()，与生产 resume 行为一致
    a = Agent(ui=QuietUI(), cwd=cwd)
    for q, r in [("问题一", "回答一"), ("问题二", "回答二")]:
        a.messages.append(HumanMessage(q))
        a.messages.append(AIMessage(content=r))
        a.turns += 1
        a.save()
    data = session.load_session(cwd, a.session_id)
    assert len(data["messages"]) == 6 and data["turns"] == 2
    a._release_lock()
    b = Agent.restore(data, ui=QuietUI())
    n = len(session.read_events(cwd, a.session_id))
    b.messages.append(HumanMessage("问题三"))
    b.save()
    assert len(session.read_events(cwd, a.session_id)) == n + 2, "续写不重复"
    first_uuid = a.messages[2].metadata["event_uuid"]
    a.fork(first_uuid)
    assert len(a.messages) == 3 and a.session_id != b.session_id
    a._release_lock(); b._release_lock()
    print("  ✓ 会话重放、增量续写、分叉")


def test_skills_and_allowed_tools():
    cwd = tempfile.mkdtemp()
    os.makedirs(os.path.join(cwd, ".mindagent", "skills", "ro"))
    with open(os.path.join(cwd, ".mindagent", "skills", "ro", "SKILL.md"), "w") as f:
        f.write("---\nname: ro\ndescription: 只读分析\nallowed-tools: read_file\n---\n分析 $ARGUMENTS")
    a = make_agent(cwd)
    full = list(a.tools)
    model = ScriptedModel()
    model.push_tool_call("skill", {"skill_name": "ro", "args": "项目"}, id="s1")
    model.push_text("完成")
    model.install()
    try:
        a.chat("分析项目")  # 真实流程：模型先调 skill（本轮被限），轮末应还原
    finally:
        model.uninstall()
    assert len(a.tools) == len(full), "轮末还原工具集"
    print("  ✓ 技能渲染 + allowed-tools 本轮强制与还原")


def test_subagent_and_deferred():
    a = make_agent(tempfile.mkdtemp())
    names = {s["name"] for s in a._active_tool_schemas()}
    assert "agent" not in names and "tool_search" in names
    schemas = json.loads(a._tool_search("agent"))
    assert schemas[0]["name"] == "agent"
    assert "agent" in {s["name"] for s in a._active_tool_schemas()}
    print("  ✓ deferred tools + tool_search 激活")


def test_mcp_roundtrip():
    from src import mcp
    server = os.path.join(os.path.dirname(__file__), "mcp_server.py")
    cwd = tempfile.mkdtemp()
    with open(os.path.join(cwd, ".mcp.json"), "w") as f:
        json.dump({"mcpServers": {"demo": {"command": sys.executable, "args": [server]}}}, f)
    tools = mcp.load_mcp_tools(cwd)
    assert len(tools) == 1 and tools[0].name == "mcp_demo_echo"
    assert tools[0].deferred, "MCP 工具默认 deferred"
    assert tools[0].execute({"text": "hi"}) == "ECHO: hi"
    print("  ✓ MCP 服务器发现与调用")


def test_ui_render():
    import io
    from rich.console import Console
    from src import ui
    buf = io.StringIO()
    r = ui.RichUI(Console(file=buf, width=100))
    r.tool_use("read_file", "a.py")
    r.tool_result("失败", True)
    r.info("提示")
    out = buf.getvalue()
    assert "read_file" in out and "a.py" in out and "失败" in out
    print("  ✓ UI 渲染输出")


TESTS = [
    test_memory_recall_and_dedup,
    test_memory_decay_and_freshness,
    test_read_before_write,
    test_edit_quote_normalization,
    test_permissions_matrix,
    test_react_loop_and_invalid_call,
    test_snip_and_microcompact,
    test_budget_truncation,
    test_session_replay_and_fork,
    test_skills_and_allowed_tools,
    test_subagent_and_deferred,
    test_mcp_roundtrip,
    test_ui_render,
]


def main():
    passed = 0
    for fn in TESTS:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(TESTS)} 通过")
    sys.exit(0 if passed == len(TESTS) else 1)


if __name__ == "__main__":
    main()
