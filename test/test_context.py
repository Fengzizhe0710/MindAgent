"""上下文管理：前缀组装、AGENTS.md 向上查找与子目录惰性注入、结果截断落盘、压缩判定、snip/microcompact。"""

import time
from itertools import count

from src import config
from src.context import SNIP_PLACEHOLDER, ContextManager
from src.message import AIMessage, HumanMessage, ToolMessage


def _ctx(cwd, **kw):
    return ContextManager(str(cwd), **kw)


class TestPrefix:
    def test_prefix_contains_system_and_context(self, cwd):
        ctx = _ctx(cwd)
        msgs = ctx.prefix_messages("SYS")
        assert msgs[0].text == "SYS"
        assert "Current date:" in msgs[1].text

    def test_agents_md_upwards(self, cwd, tmp_path):
        root = tmp_path / "root"
        (root / "sub").mkdir(parents=True)
        (root / "AGENTS.md").write_text("root rules")
        (root / "sub" / "AGENTS.md").write_text("sub rules")
        ctx = _ctx(root / "sub")
        text = ctx.prefix_messages("S")[1].text
        assert "root rules" in text and "sub rules" in text
        assert text.index("root rules") < text.index("sub rules")

    def test_context_message_metadata(self, cwd):
        ctx = _ctx(cwd)
        assert ctx.prefix_messages("S")[1].metadata["source"] == "context"


class TestSubdirContext:
    def test_injects_agents_md_on_first_access(self, cwd):
        deep = cwd / "pkg" / "deep"
        deep.mkdir(parents=True)
        (deep / "AGENTS.md").write_text("deep rules")
        ctx = _ctx(cwd)
        msg = ctx.maybe_subdir_context("pkg/deep/mod.py")
        assert msg is not None and "deep rules" in msg.text
        assert msg.metadata["source"] == "agent_md"

    def test_injected_once_per_dir(self, cwd):
        (cwd / "pkg").mkdir()
        (cwd / "pkg" / "AGENTS.md").write_text("rules")
        ctx = _ctx(cwd)
        assert ctx.maybe_subdir_context("pkg/a.py") is not None
        assert ctx.maybe_subdir_context("pkg/b.py") is None

    def test_outside_cwd_ignored(self, cwd, tmp_path):
        ctx = _ctx(cwd)
        assert ctx.maybe_subdir_context(str(tmp_path / "elsewhere.py")) is None

    def test_no_agents_md_returns_none(self, cwd):
        (cwd / "pkg").mkdir()
        ctx = _ctx(cwd)
        assert ctx.maybe_subdir_context("pkg/x.py") is None

    def test_seen_dirs_restored(self, cwd):
        (cwd / "pkg").mkdir()
        ctx = _ctx(cwd)
        ctx.maybe_subdir_context("pkg/x.py")
        ctx2 = _ctx(cwd)
        ctx2.restore_seen_dirs(ctx.seen_dirs)
        assert ctx2.maybe_subdir_context("pkg/y.py") is None


class TestTruncate:
    def test_small_result_passthrough(self, cwd):
        ctx = _ctx(cwd)
        assert ctx.truncate_tool_result("short", "run_shell") == "short"

    def test_large_result_spills(self, cwd):
        ctx = _ctx(cwd)
        big = "x" * (config.TOOL_RESULT_LIMIT + 1)
        out = ctx.truncate_tool_result(big, "run_shell")
        assert out.startswith("x" * config.TOOL_RESULT_KEEP)
        assert "Full output saved to" in out
        import re

        m = re.search(r"(/[^\s.]+\.txt)", out)
        assert m
        with open(m.group(1)) as f:
            assert f.read() == big  # 截断不丢数据

    def test_dynamic_budget_when_utilized(self, cwd):
        ctx = _ctx(cwd, context_window=100_000)
        ctx._last_input = 40_000  # 利用率 ≈ 60% > 50% → 预算收紧到 30%
        budget = min(config.TOOL_RESULT_LIMIT, int(ctx.effective_window * 0.30))
        big = "y" * (budget + 10)
        out = ctx.truncate_tool_result(big, "run_shell")
        assert "Full output saved to" in out


class TestCompaction:
    def test_needs_compaction_uses_last_usage(self, cwd):
        ctx = _ctx(cwd, threshold=100)
        msgs = [AIMessage(content="a", usage_metadata={"input_tokens": 200, "output_tokens": 1, "total_tokens": 201})]
        assert ctx.needs_compaction(msgs)
        msgs = [AIMessage(content="a", usage_metadata={"input_tokens": 50, "output_tokens": 1, "total_tokens": 51})]
        assert not ctx.needs_compaction(msgs)

    def test_released_chars_offset(self, cwd):
        ctx = _ctx(cwd, threshold=100)
        msgs = [AIMessage(content="a", usage_metadata={"input_tokens": 200, "output_tokens": 1, "total_tokens": 201})]
        # snip 刚释放 400 字符 ≈ 100 tokens → 200-100=100 不超限
        assert not ctx.needs_compaction(msgs, released_chars=400)


_hist_ids = count()


def _history_with_tool_results(n, file_path=None, tool="run_shell"):
    """构造 system+context 前缀 + n 条 AI 工具调用及其结果（tool_call_id 全局唯一，
    避免两次构造的历史出现重复 id 导致 _find_tool_path 回查错位）。"""
    msgs = [HumanMessage("ctx")]
    for i in range(n):
        tcid = f"c{next(_hist_ids)}"
        args = {"file_path": file_path} if file_path else {"command": f"echo {i}"}
        msgs.append(AIMessage(content="", tool_calls=[{"type": "tool_call", "name": tool, "args": args, "id": tcid}]))
        msgs.append(ToolMessage(content=f"result-{i}" * 100, tool_call_id=tcid, name=tool))
    return msgs


class TestSnipAndMicrocompact:
    def test_snip_requires_utilization(self, cwd):
        ctx = _ctx(cwd, context_window=100_000)  # threshold=90% → 利用率始终 < 60%
        ctx._last_input = 1000
        ctx.last_call_time = 0  # 缓存视为冷
        msgs = _history_with_tool_results(10)
        assert ctx.snip_stale_results(msgs) == 0
        assert all(not (isinstance(m, ToolMessage) and m.content == SNIP_PLACEHOLDER) for m in msgs)

    def test_snip_selective_keeps_recent_and_dedupes_file(self, cwd):
        ctx = _ctx(cwd, context_window=100_000)
        ctx._last_input = 70_000  # 利用率 ≥ 60%，缓存冷（last_call_time=0）→ 触发
        msgs = _history_with_tool_results(2, file_path="a.py", tool="read_file")
        msgs += _history_with_tool_results(2, file_path="b.py", tool="read_file")
        released = ctx.snip_stale_results(msgs)
        tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
        placeholders = [m for m in tool_msgs if m.content == SNIP_PLACEHOLDER]
        # 保留最近 3 条 → 只清第 1 条；同文件去重再清 a/b 各自的旧读取（即第 1、3 条）
        assert len(placeholders) == 2
        assert released > 0
        assert tool_msgs[-1].content != SNIP_PLACEHOLDER  # 最近一条保留
        assert tool_msgs[0].content == SNIP_PLACEHOLDER and tool_msgs[2].content == SNIP_PLACEHOLDER

    def test_snip_hot_cache_unless_override(self, cwd):
        ctx = _ctx(cwd, context_window=100_000)
        ctx._last_input = 45_000  # 利用率 ≈ 67%：≥60% 但 <75%
        ctx.last_call_time = time.time()  # 缓存热 → 不动
        msgs = _history_with_tool_results(10)
        assert ctx.snip_stale_results(msgs) == 0

    def test_microcompact_when_cache_cold(self, cwd):
        ctx = _ctx(cwd)
        ctx.last_call_time = time.time() - 400  # 冷
        msgs = _history_with_tool_results(10)
        released = ctx.microcompact(msgs)
        tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
        placeholders = [m for m in tool_msgs if m.content == SNIP_PLACEHOLDER]
        assert len(placeholders) == len(tool_msgs) - config.KEEP_RECENT_RESULTS
        assert released > 0

    def test_microcompact_skips_hot_cache(self, cwd):
        ctx = _ctx(cwd)
        ctx.last_call_time = time.time()
        msgs = _history_with_tool_results(10)
        assert ctx.microcompact(msgs) == 0


class TestFindToolPath:
    def test_resolves_path(self, cwd):
        ai = AIMessage(content="", tool_calls=[{"type": "tool_call", "name": "read_file", "args": {"file_path": "z.py"}, "id": "c1"}])
        from src.context import _find_tool_path

        assert _find_tool_path([ai], "c1") == "z.py"
        assert _find_tool_path([ai], "nope") is None
