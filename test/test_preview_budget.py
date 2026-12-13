"""写前 diff 预览与预算预设：preview_change 工具、confirm 预览与 reject 反馈、turn/token 截停。"""

import time

from src import tool
from src.message import AIMessage, ToolMessage

from .conftest import FakeUI, tc, make_usage


class TestPreviewChange:
    def test_write_new_file_all_additions(self, cwd):
        out = tool.preview_change("write_file", {"file_path": str(cwd / "n.txt"), "content": "a\nb"})
        assert out is not None
        assert "+a" in out and "+b" in out
        assert "n.txt (proposed)" in out

    def test_write_existing_diff_replacement(self, cwd):
        f = cwd / "a.txt"
        f.write_text("old\nkeep\n")
        out = tool.preview_change("write_file", {"file_path": str(f), "content": "new\nkeep\n"})
        assert "-old" in out and "+new" in out
        assert f.read_text() == "old\nkeep\n"  # 预览不落盘

    def test_edit_preview_reuses_matching(self, cwd):
        f = cwd / "a.txt"
        f.write_text("alpha\nbeta\n")
        out = tool.preview_change("edit_file", {"file_path": str(f), "old_string": "beta", "new_string": "BETA"})
        assert "-beta" in out and "+BETA" in out
        assert f.read_text() == "alpha\nbeta\n"

    def test_edit_preview_quote_normalization(self, cwd):
        f = cwd / "a.txt"
        f.write_text('say “hi”')
        out = tool.preview_change("edit_file", {"file_path": str(f), "old_string": 'say "hi"', "new_string": "done"})
        assert out is not None and "+done" in out

    def test_non_edit_tool_returns_none(self):
        assert tool.preview_change("run_shell", {"command": "ls"}) is None
        assert tool.preview_change("read_file", {"file_path": "x"}) is None

    def test_failure_degrades_to_none(self, cwd):
        # old_string 找不到 → None，不阻断权限流程
        f = cwd / "a.txt"
        f.write_text("abc")
        assert tool.preview_change("edit_file", {"file_path": str(f), "old_string": "zzz", "new_string": "x"}) is None

    def test_diff_max_lines_cap(self, cwd):
        big = "\n".join(f"line{i}" for i in range(500))
        out = tool.preview_change("write_file", {"file_path": str(cwd / "big.txt"), "content": big})
        assert "more diff lines" in out


class TestConfirmPreview:
    def test_confirm_shows_diff_before_approval(self, scripted, cwd):
        ui = FakeUI(confirm_answer="y")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("write_file", {"file_path": str(cwd / "x.txt"), "content": "new content"}, id="c1")]),
            AIMessage(content="written"),
        ], ui=ui)
        agent.chat("create")
        assert ui.called("show_diff")
        diff_arg = ui.called("show_diff")[0][1][0]
        assert "+new content" in diff_arg
        assert (cwd / "x.txt").read_text() == "new content"

    def test_reject_feedback_blocks_write_and_feeds_model(self, scripted, cwd):
        ui = FakeUI(confirm_answer="reject: 不要覆盖配置文件")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("write_file", {"file_path": str(cwd / "cfg.txt"), "content": "bad"}, id="c1")]),
            AIMessage(content="收到反馈，改用新文件"),
        ], ui=ui)
        ai = agent.chat("create")
        assert ai.text == "收到反馈，改用新文件"
        assert not (cwd / "cfg.txt").exists()
        errors = [m for m in agent.messages if isinstance(m, ToolMessage) and m.status == "error"]
        assert any("不要覆盖配置文件" in m.text for m in errors)
        assert any("Revise your approach" in m.text for m in errors)

    def test_edit_existing_file_allowed_without_confirm(self, scripted, cwd):
        """default 模式语义：编辑已存在文件属本地可逆操作，直接放行、不弹确认（故无 diff 预览）。"""
        f = cwd / "a.txt"
        f.write_text("old line")
        tool.get_tool("read_file").execute({"file_path": str(f)})  # 满足先读后写校验
        ui = FakeUI(confirm_answer="y")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("edit_file", {"file_path": str(cwd / "a.txt"), "old_string": "old line", "new_string": "new line"}, id="c1")]),
            AIMessage(content="edited"),
        ], ui=ui)
        agent.chat("edit")
        assert not ui.called("confirm")
        assert not ui.called("show_diff")
        assert (cwd / "a.txt").read_text() == "new line"

    def test_shell_confirm_has_no_diff(self, scripted, cwd):
        ui = FakeUI(confirm_answer="y")
        agent, fake = scripted([
            AIMessage(content="", tool_calls=[tc("run_shell", {"command": "rm x"}, id="c1")]),
            AIMessage(content="done"),
        ], ui=ui)
        agent.chat("rm")
        assert not ui.called("show_diff")


class TestBudget:
    def test_token_budget_stops_before_next_call(self, scripted):
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*"})], usage_metadata=make_usage(100)),
                AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*"})], usage_metadata=make_usage(100)),
                AIMessage(content="done"),
            ],
            token_budget=150,
        )
        agent.chat("work")
        # 第 3 轮开头累计 200 ≥ 150 → 不再调模型
        assert len(fake.requests) == 2

    def test_turn_timeout_stops_before_next_call(self, scripted):
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[tc("run_shell", {"command": "sleep 0.2"})]),
                AIMessage(content="", tool_calls=[tc("run_shell", {"command": "sleep 0.2"})]),
                AIMessage(content="done"),
            ],
            turn_timeout=0.05,
            permission_mode="bypassPermissions",
        )
        agent.chat("work")
        assert len(fake.requests) == 1  # 工具执行 0.2s 后，下一轮开头超时截停

    def test_no_budget_unlimited(self, scripted):
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[tc("list_files", {"pattern": "*"})], usage_metadata=make_usage(100)),
                AIMessage(content="done", usage_metadata=make_usage(100)),
            ],
        )
        agent.chat("work")
        assert len(fake.requests) == 2

    def test_timeout_message_visible(self, scripted):
        agent, fake = scripted(
            [
                AIMessage(content="", tool_calls=[tc("run_shell", {"command": "sleep 0.2"})]),
                AIMessage(content="done"),
            ],
            turn_timeout=0.05,
            permission_mode="bypassPermissions",
        )
        agent.chat("work")
        infos = [c[1][0] for c in fake.ui.called("info")]
        assert any("超时" in i for i in infos)
