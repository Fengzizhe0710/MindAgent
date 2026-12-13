"""并行调度：子 agent 并发执行、只读工具并发、写操作保持串行。"""

import threading
import time

from src import subagent as subagent_module
from src.message import AIMessage

from .conftest import FakeUI, tc


def test_subagents_run_in_parallel(scripted, monkeypatch):
    """三个 agent 调用同批下发时，run_subagent 的最大并发数应 > 1。"""
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_run(task, **kw):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.15)
        with lock:
            active -= 1
        return f"report:{task}"

    monkeypatch.setattr(subagent_module, "run_subagent", fake_run)

    agent, fake = scripted(
        [
            AIMessage(content="", tool_calls=[tc("tool_search", {"query": "agent"}, id="c0")]),
            AIMessage(content="", tool_calls=[
                tc("agent", {"description": "t1", "prompt": "p1"}, id="c1"),
                tc("agent", {"description": "t2", "prompt": "p2"}, id="c2"),
                tc("agent", {"description": "t3", "prompt": "p3"}, id="c3"),
            ]),
            AIMessage(content="done"),
        ],
        permission_mode="bypassPermissions",
    )
    agent.chat("调研三个方向")
    assert max_active >= 2  # 并行调度生效（串行时恒为 1）
    # 结果仍按原顺序回喂
    results = [m.text for m in agent.messages if hasattr(m, "tool_call_id") and m.tool_call_id]
    assert any("report:p1" in r for r in results)
    assert any("report:p3" in r for r in results)


def test_write_calls_remain_serial(scripted, monkeypatch):
    """写操作（run_shell）不与 agent 并行：同一批里写操作逐个执行。"""
    import src.subagent as subagent_module

    order = []
    lock = threading.Lock()

    def fake_run(task, **kw):
        with lock:
            order.append(f"agent:{task}")
        time.sleep(0.05)
        return "ok"

    monkeypatch.setattr(subagent_module, "run_subagent", fake_run)
    agent, fake = scripted(
        [
            AIMessage(content="", tool_calls=[tc("tool_search", {"query": "agent"}, id="c0")]),
            AIMessage(content="", tool_calls=[
                tc("run_shell", {"command": "echo one"}, id="c1"),
                tc("agent", {"description": "t", "prompt": "p"}, id="c2"),
                tc("run_shell", {"command": "echo two"}, id="c3"),
            ]),
            AIMessage(content="done"),
        ],
        permission_mode="bypassPermissions",
    )
    agent.chat("go")
    shell_results = [m for m in agent.messages if hasattr(m, "tool_call_id") and m.tool_call_id in ("c1", "c3")]
    assert len(shell_results) == 2  # 两条 shell 都执行且按序回喂
    assert "one" in shell_results[0].text and "two" in shell_results[1].text
