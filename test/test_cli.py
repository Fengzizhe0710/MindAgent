"""CLI 入口：参数解析、会话选择辅助函数、错误翻译（不启动 REPL、不触网）。"""

from src.__main__ import _first_user_text, build_parser
from src.openai_adapter import ProviderError
from src.ui import error_hint


class TestParser:
    def test_defaults(self):
        args = build_parser().parse_args([])
        assert args.print_mode is False
        assert args.no_stream is False
        assert args.max_turns is None
        assert args.task == []

    def test_print_mode_and_task(self):
        args = build_parser().parse_args(["-p", "1+1", "等于几"])
        assert args.print_mode and " ".join(args.task) == "1+1 等于几"

    def test_all_flags(self):
        args = build_parser().parse_args([
            "--model", "m", "--base-url", "u", "--api-key", "k",
            "--system-prompt", "s", "--no-stream", "--bypassPermissions",
            "--max-turns", "5", "--plan", "task",
        ])
        assert args.model == "m" and args.base_url == "u" and args.api_key == "k"
        assert args.system_prompt == "s" and args.no_stream and args.bypassPermissions
        assert args.max_turns == 5 and args.plan
        assert args.task == ["task"]

    def test_resume_variants(self):
        assert build_parser().parse_args(["--resume"]).resume is True
        assert build_parser().parse_args(["--resume", "abc"]).resume == "abc"
        assert build_parser().parse_args(["--continue"]).continue_ is True

    def test_budget_flags(self):
        args = build_parser().parse_args(["--turn-timeout", "300", "--token-budget", "500000"])
        assert args.turn_timeout == 300.0
        assert args.token_budget == 500000
        # 默认不限
        args = build_parser().parse_args([])
        assert args.turn_timeout is None and args.token_budget is None


class TestFirstUserText:
    def test_skips_system_messages(self):
        data = {"messages": [
            {"type": "system", "content": "sys"},
            {"type": "human", "content": "real question", "metadata": {}},
        ]}
        assert _first_user_text(data) == "real question"

    def test_skips_context_memory_compact(self):
        for source in ("context", "memory", "compact", "agent_md"):
            data = {"messages": [
                {"type": "human", "content": "noise", "metadata": {"source": source}},
                {"type": "human", "content": "actual", "metadata": {}},
            ]}
            assert _first_user_text(data) == "actual", source

    def test_block_content_extracted(self):
        data = {"messages": [
            {"type": "human", "content": [{"type": "text", "text": "from blocks"}], "metadata": {}},
        ]}
        assert _first_user_text(data) == "from blocks"

    def test_no_user_messages(self):
        assert _first_user_text({"messages": []}) == "(无用户消息)"


class TestErrorHint:
    def test_status_codes(self):
        assert "认证失败" in error_hint(ProviderError("x", status=401))
        assert "限流" in error_hint(ProviderError("x", status=429))
        assert "服务器错误" in error_hint(ProviderError("x", status=500))
        assert "网络错误" in error_hint(ProviderError("x", status=None))
        assert "请求错误" in error_hint(ProviderError("x", status=400))
        assert "API 错误（418）" in error_hint(ProviderError("x", status=418))
