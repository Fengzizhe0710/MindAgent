"""权限系统：模式矩阵、危险命令、复合命令解析、allow/deny 规则、Auto 分类器。"""

import json
import os

import pytest

from src import permissions
from src.permissions import add_allow_rule, check_permission


def _settings_dir(cwd):
    d = cwd / ".mindagent"
    d.mkdir(exist_ok=True)
    return d / "settings.json"


def _write_rules(cwd, *, allow=None, deny=None):
    _settings_dir(cwd).write_text(
        json.dumps({"permissions": {"allow": allow or [], "deny": deny or []}})
    )


class TestModes:
    def test_default_readonly_tools_allowed(self, cwd):
        for tool in ("read_file", "list_files", "grep_search"):
            assert check_permission(tool, {}, mode="default", cwd=str(cwd))[0] == "allow"

    def test_default_edit_new_file_confirms(self, cwd):
        action, msg = check_permission("write_file", {"file_path": "new.txt"}, mode="default", cwd=str(cwd))
        assert action == "confirm" and "新建文件" in msg

    def test_default_dangerous_command_confirms(self, cwd):
        action, msg = check_permission("run_shell", {"command": "rm -rf build"}, mode="default", cwd=str(cwd))
        assert action == "confirm" and "危险" in msg

    def test_accept_edits_allows_writes(self, cwd):
        assert check_permission("write_file", {"file_path": "new.txt"}, mode="acceptEdits", cwd=str(cwd))[0] == "allow"
        # 但 shell 危险命令仍要确认
        assert check_permission("run_shell", {"command": "rm -rf x"}, mode="acceptEdits", cwd=str(cwd))[0] == "confirm"

    def test_bypass_allows_but_deny_rules_win(self, cwd):
        assert check_permission("run_shell", {"command": "rm -rf x"}, mode="bypassPermissions", cwd=str(cwd))[0] == "allow"
        _write_rules(cwd, deny=["run_shell(rm *)"])
        assert check_permission("run_shell", {"command": "rm -rf x"}, mode="bypassPermissions", cwd=str(cwd))[0] == "deny"

    def test_plan_mode_blocks_edits_and_shell(self, cwd):
        assert check_permission("write_file", {"file_path": "x.py"}, mode="plan", cwd=str(cwd), plan_file="/p/plan.md")[0] == "deny"
        assert check_permission("run_shell", {"command": "ls"}, mode="plan", cwd=str(cwd))[0] == "deny"
        assert check_permission("read_file", {"file_path": "x"}, mode="plan", cwd=str(cwd))[0] == "allow"

    def test_plan_mode_allows_plan_file(self, cwd):
        plan = cwd / "plan.md"
        plan.write_text("p")
        action, _ = check_permission(
            "write_file", {"file_path": str(plan)}, mode="plan", cwd=str(cwd), plan_file=str(plan)
        )
        assert action == "allow"

    def test_dontask_auto_denies_dangerous_and_new_files(self, cwd):
        assert check_permission("run_shell", {"command": "rm x"}, mode="dontAsk", cwd=str(cwd))[0] == "deny"
        assert check_permission("write_file", {"file_path": "n.txt"}, mode="dontAsk", cwd=str(cwd))[0] == "deny"
        # 只读照旧放行
        assert check_permission("read_file", {"file_path": "x"}, mode="dontAsk", cwd=str(cwd))[0] == "allow"

    def test_readonly_shell_fast_path(self, cwd):
        for cmd in ("ls -la", "git status", "cat a.txt | head", "echo hi && pwd"):
            assert check_permission("run_shell", {"command": cmd}, mode="default", cwd=str(cwd))[0] == "allow", cmd


class TestDangerousPatterns:
    @pytest.mark.parametrize("cmd", [
        "rm file.txt", "git push origin main", "git reset --hard", "sudo ls",
        "dd if=x of=y", "kill 123", "pkill python", "reboot", "shutdown now",
    ])
    def test_dangerous_confirms(self, cwd, cmd):
        assert check_permission("run_shell", {"command": cmd}, mode="default", cwd=str(cwd))[0] == "confirm"

    @pytest.mark.parametrize("cmd", ["git status", "git log --oneline", "echo rm not first word issue"])
    def test_safe_variants(self, cwd, cmd):
        # git status/log 在只读白名单；echo 只读（rm 只是参数）
        assert check_permission("run_shell", {"command": cmd}, mode="default", cwd=str(cwd))[0] == "allow"


class TestCompoundCommands:
    def test_allow_rule_requires_all_subcommands(self, cwd):
        _write_rules(cwd, allow=["run_shell(npm test *)"])
        assert check_permission("run_shell", {"command": "npm test"}, mode="default", cwd=str(cwd))[0] == "allow"
        # 复合命令里混入未授权子命令 → 不放行
        assert check_permission("run_shell", {"command": "npm test && rm x"}, mode="default", cwd=str(cwd))[0] != "allow"

    def test_deny_any_subcommand_hits(self, cwd):
        _write_rules(cwd, deny=["run_shell(rm *)"])
        assert check_permission("run_shell", {"command": "npm test && rm build"}, mode="default", cwd=str(cwd))[0] == "deny"

    def test_wrapper_stripping(self, cwd):
        _write_rules(cwd, allow=["run_shell(npm test *)"])
        assert check_permission("run_shell", {"command": "timeout 30 npm test"}, mode="default", cwd=str(cwd))[0] == "allow"
        assert check_permission("run_shell", {"command": "NODE_ENV=test npm test"}, mode="default", cwd=str(cwd))[0] == "allow"
        assert check_permission("run_shell", {"command": "time npm test"}, mode="default", cwd=str(cwd))[0] == "allow"

    def test_sensitive_second_token_generalization(self, cwd):
        _write_rules(cwd, allow=["run_shell(git status *)"])
        assert check_permission("run_shell", {"command": "git status"}, mode="default", cwd=str(cwd))[0] == "allow"
        assert check_permission("run_shell", {"command": "git push"}, mode="default", cwd=str(cwd))[0] == "confirm"

    def test_quoted_operators_not_split(self, cwd):
        _write_rules(cwd, allow=["run_shell(echo *)"])
        assert check_permission("run_shell", {"command": 'echo "a && b"'}, mode="default", cwd=str(cwd))[0] == "allow"


class TestRulesForNonShellTools:
    def test_file_rule_prefix(self, cwd):
        _write_rules(cwd, allow=["write_file(src/**)"])
        assert check_permission("write_file", {"file_path": "src/a.py"}, mode="default", cwd=str(cwd))[0] == "allow"
        assert check_permission("write_file", {"file_path": "other/a.py"}, mode="default", cwd=str(cwd))[0] == "confirm"

    def test_bare_tool_rule(self, cwd):
        _write_rules(cwd, allow=["write_file"])
        assert check_permission("write_file", {"file_path": "any.txt"}, mode="default", cwd=str(cwd))[0] == "allow"

    def test_deny_beats_allow(self, cwd):
        _write_rules(cwd, allow=["write_file"], deny=["write_file(secret.txt)"])
        assert check_permission("write_file", {"file_path": "secret.txt"}, mode="default", cwd=str(cwd))[0] == "deny"
        assert check_permission("write_file", {"file_path": "ok.txt"}, mode="default", cwd=str(cwd))[0] == "allow"


class TestAddAllowRule:
    def test_shell_generalization_skips_readonly(self, cwd):
        added = add_allow_rule(str(cwd), {"name": "run_shell", "args": {"command": "git status && npm install"}})
        assert added == ["run_shell(npm install *)"]

    def test_sensitive_verb_two_words(self, cwd):
        added = add_allow_rule(str(cwd), {"name": "run_shell", "args": {"command": "git push origin main"}})
        assert added == ["run_shell(git push *)"]

    def test_edit_tool_rule(self, cwd):
        added = add_allow_rule(str(cwd), {"name": "write_file", "args": {"file_path": "src/a.py"}})
        assert added == ["write_file(src/a.py)"]
        data = json.loads(_settings_dir(cwd).read_text())
        assert data["permissions"]["allow"] == ["write_file(src/a.py)"]

    def test_no_duplicates(self, cwd):
        tc = {"name": "run_shell", "args": {"command": "npm install"}}
        add_allow_rule(str(cwd), tc)
        assert add_allow_rule(str(cwd), tc) == []


class TestAutoClassifier:
    def test_secret_pattern_denies_without_llm(self, cwd, monkeypatch):
        def boom(*a, **kw):
            raise AssertionError("should not call model")

        monkeypatch.setattr("src.openai_adapter.chat", boom)
        action, reason = permissions.classify_command("cat .env", str(cwd))
        assert action == "deny"

    def test_readonly_fast_path(self, cwd, monkeypatch):
        monkeypatch.setattr("src.openai_adapter.chat", lambda *a, **kw: (_ for _ in ()).throw(AssertionError))
        assert permissions.classify_command("ls", str(cwd))[0] == "allow"

    def test_llm_classifier(self, cwd, monkeypatch):
        from src.message import AIMessage

        monkeypatch.setattr(
            "src.openai_adapter.chat",
            lambda *a, **kw: AIMessage(content='{"action": "allow", "reason": "test build"}'),
        )
        assert permissions.classify_command("make build", str(cwd)) == ("allow", "test build")

    def test_classifier_failure_downgrades_to_confirm(self, cwd, monkeypatch):
        monkeypatch.setattr("src.openai_adapter.chat", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("net")))
        assert permissions.classify_command("make build", str(cwd))[0] == "confirm"

    def test_auto_mode_in_check_permission(self, cwd, monkeypatch):
        from src.message import AIMessage

        monkeypatch.setattr(
            "src.openai_adapter.chat",
            lambda *a, **kw: AIMessage(content='{"action": "confirm", "reason": "side effects"}'),
        )
        action, msg = check_permission("run_shell", {"command": "make build"}, mode="auto", cwd=str(cwd))
        assert action == "confirm" and "side effects" in msg

    def test_classifier_result_cached(self, cwd, monkeypatch):
        calls = []

        def fake(*a, **kw):
            calls.append(1)
            return type("M", (), {"text": '{"action": "allow", "reason": "r"}'})()

        monkeypatch.setattr("src.openai_adapter.chat", fake)
        permissions.classify_command("mycmd xyz", str(cwd))
        permissions.classify_command("mycmd xyz", str(cwd))
        assert len(calls) == 1
