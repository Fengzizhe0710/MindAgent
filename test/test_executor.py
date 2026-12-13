"""执行后端：srt（Anthropic Sandbox Runtime）/ Docker / Local 与 cwd 写白名单。"""

import json
import os
import platform
import shutil

import pytest

from src import config, tool
from src.executor import (
    DockerExecutor,
    ExecResult,
    LocalExecutor,
    SrtExecutor,
    _writable_roots,
    get_executor,
)


@pytest.fixture(autouse=True)
def _clear_state():
    from src import executor as ex

    ex._WARNED.clear()
    ex._SETTINGS_FILES.clear()
    yield
    ex._WARNED.clear()
    ex._SETTINGS_FILES.clear()


class TestLocal:
    def test_echo(self, cwd):
        out = LocalExecutor().run("echo hi", timeout=10, cwd=str(cwd)).stdout
        assert "hi" in out

    def test_exit_code(self, cwd):
        out = LocalExecutor().run("exit 3", timeout=10, cwd=str(cwd)).stdout
        assert "[exit code: 3]" in out

    def test_no_output(self, cwd):
        assert LocalExecutor().run("true", timeout=10, cwd=str(cwd)).stdout == "[no output]"

    def test_timeout(self, cwd):
        with pytest.raises(RuntimeError, match="timed out"):
            LocalExecutor().run("sleep 5", timeout=0.2, cwd=str(cwd))


class TestSrtSettings:
    def test_write_roots_include_cwd_memory_plans(self, cwd):
        settings = SrtExecutor().settings(str(cwd))
        allow = settings["filesystem"]["allowWrite"]
        assert os.path.abspath(cwd) in allow
        assert any("plans" in path for path in allow)
        assert any("memory" in path for path in allow)

    def test_deny_read_expands_home(self, cwd):
        settings = SrtExecutor().settings(str(cwd))
        deny = settings["filesystem"]["denyRead"]
        assert any(path.startswith(os.path.expanduser("~")) for path in deny)
        assert not any("~" in path for path in deny)

    def test_network_allowlist_from_config(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_ALLOW_DOMAINS", "example.com,*.example.com")
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "allowlist")
        settings = SrtExecutor().settings(str(cwd))
        assert settings["network"]["allowedDomains"] == ["example.com", "*.example.com"]

    def test_network_off_empties_allowlist(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "off")
        assert SrtExecutor().settings(str(cwd))["network"]["allowedDomains"] == []

    def test_wildcard_star_rejected(self, cwd, monkeypatch):
        # srt 明确拒绝 "*" 这类过宽模式：过滤掉并告警，绝不把非法配置写进文件
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "allowlist")
        monkeypatch.setattr(config, "SANDBOX_ALLOW_DOMAINS", "*,example.com")
        from src.executor import _WARNED

        assert SrtExecutor().settings(str(cwd))["network"]["allowedDomains"] == ["example.com"]
        assert "network" in _WARNED

    def test_settings_file_is_valid_json_and_private(self, cwd):
        path = SrtExecutor()._settings_path(str(cwd))
        assert os.path.exists(path)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        for key in ("network", "filesystem"):
            assert key in payload
        assert {"denyRead", "allowWrite", "denyWrite"} <= set(payload["filesystem"])
        assert oct(os.stat(path).st_mode)[-3:] == "600"

    def test_settings_file_reused_for_same_roots(self, cwd):
        executor = SrtExecutor()
        assert executor._settings_path(str(cwd)) == executor._settings_path(str(cwd))

    def test_argv_construction(self, cwd, monkeypatch):
        captured = {}

        def fake_run(argv, **kw):
            captured["argv"] = argv
            return ExecResult(stdout="ok", returncode=0)

        monkeypatch.setattr("src.executor._subprocess_run", fake_run)
        SrtExecutor().run("echo hi", timeout=10, cwd=str(cwd))
        argv = captured["argv"]
        assert argv[0] == "srt"
        assert argv[1] == "--settings"
        assert argv[2].endswith("settings.json")
        assert argv[3:] == ["-c", "echo hi"]


@pytest.mark.skipif(not shutil.which("srt"), reason="需要 srt（npm i -g @anthropic-ai/sandbox-runtime）")
class TestSrtLive:
    """真实 srt 集成：写白名单、读黑名单、网络默认拒绝。"""

    def test_run_inside_cwd_allowed(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "off")
        out = SrtExecutor().run(
            "echo ok > result.txt && cat result.txt", timeout=20, cwd=str(cwd)
        ).stdout
        assert "ok" in out
        assert (cwd / "result.txt").read_text().strip() == "ok"

    def test_write_outside_cwd_denied(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "off")
        # 用 /etc（一定不在任何白名单），避免 HOME 在测试里被重定向到临时目录后恰好被豁免
        target = "/etc/mindagent-srt-should-not-exist.txt"
        out = SrtExecutor().run(f"echo bad > {target}", timeout=20, cwd=str(cwd)).stdout
        assert "[exit code:" in out  # srt 拦截写入，sh 报错非零退出
        assert not os.path.exists(target)

    def test_deny_read_blocks_credentials(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "off")
        home = os.path.expanduser("~")
        secret_dir = os.path.join(home, ".ssh")
        os.makedirs(secret_dir, exist_ok=True)
        secret = os.path.join(secret_dir, "mindagent-probe-key")
        with open(secret, "w", encoding="utf-8") as f:
            f.write("SECRET")
        try:
            out = SrtExecutor().run(f"cat {secret}", timeout=20, cwd=str(cwd)).stdout
            assert "SECRET" not in out
            assert "Operation not permitted" in out or "exit code" in out
        finally:
            os.remove(secret)

    def test_tmp_writable(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX_NETWORK", "off")
        target = "/tmp/mindagent-srt-test.txt"
        out = SrtExecutor().run(f"echo tmp-ok > {target} && cat {target}", timeout=20, cwd=str(cwd)).stdout
        assert "tmp-ok" in out


class TestDockerCommand:
    def test_argv_construction(self, cwd, monkeypatch):
        captured = {}

        def fake_run(argv, **kw):
            captured["argv"] = argv
            return ExecResult(stdout="ok", returncode=0)

        monkeypatch.setattr("src.executor._subprocess_run", fake_run)
        DockerExecutor().run("echo hi", timeout=10, cwd=str(cwd))
        argv = captured["argv"]
        assert argv[:3] == ["docker", "run", "--rm"]
        assert f"{os.path.abspath(cwd)}:{os.path.abspath(cwd)}" in argv
        assert config.SANDBOX_IMAGE in argv
        assert argv[-3:] == ["sh", "-c", "echo hi"]

    def test_fallback_without_docker(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "docker")
        monkeypatch.setattr("src.executor.shutil.which", lambda name: None)
        assert isinstance(get_executor(), LocalExecutor)


class TestGetExecutor:
    def test_none_mode_local(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "none")
        assert isinstance(get_executor(), LocalExecutor)

    def test_srt_missing_degrades_with_warning(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        monkeypatch.setattr("src.executor.shutil.which", lambda name: None)
        assert isinstance(get_executor(), LocalExecutor)
        from src.executor import _WARNED

        assert "srt" in _WARNED

    def test_legacy_os_mode_maps_to_srt(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
        monkeypatch.setattr("src.executor.shutil.which", lambda name: "/opt/homebrew/bin/srt")
        assert isinstance(get_executor(), SrtExecutor)

    def test_srt_selected_when_available(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        monkeypatch.setattr("src.executor.shutil.which", lambda name: "/opt/homebrew/bin/srt")
        assert isinstance(get_executor(), SrtExecutor)


class TestWriteAllowlist:
    def test_write_outside_cwd_denied(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        with pytest.raises(ValueError, match="outside sandbox"):
            tool._check_write_allowed("/etc/mindagent-outside.txt")

    def test_write_inside_cwd_allowed(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        tool._check_write_allowed(str(cwd / "ok.txt"))

    def test_tmp_allowed(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        tool._check_write_allowed("/tmp/mindagent-ok.txt")

    def test_none_mode_unrestricted(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "none")
        tool._check_write_allowed(os.path.join(os.environ["HOME"], "anywhere.txt"))

    def test_memory_dir_allowed(self, cwd, monkeypatch):
        from src import memory

        monkeypatch.setattr(config, "SANDBOX", "srt")
        tool._check_write_allowed(os.path.join(memory.memory_dir(str(cwd)), "note.md"))

    def test_write_file_enforced_end_to_end(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "srt")
        outside = "/etc/mindagent-e2e.txt"
        with pytest.raises(ValueError, match="outside sandbox"):
            tool._write_file({"file_path": outside, "content": "x"})
        assert not os.path.exists(outside)


class TestRunShellViaExecutor:
    def test_echo(self, cwd):
        out = tool._run_shell({"command": "echo via-executor", "_cwd": str(cwd)})
        assert "via-executor" in out

    def test_timeout(self, cwd):
        with pytest.raises(RuntimeError, match="timed out"):
            tool._run_shell({"command": "sleep 5", "timeout": 0.2, "_cwd": str(cwd)})


class TestWritableRoots:
    def test_contains_cwd_and_memory(self, cwd):
        roots = _writable_roots(str(cwd))
        assert os.path.abspath(cwd) in roots
        assert any("plans" in r for r in roots)

    def test_no_duplicates(self, cwd):
        roots = _writable_roots(str(cwd))
        assert len(roots) == len(set(roots))

    def test_darwin_adds_private_tmp(self, cwd):
        if platform.system() != "Darwin":
            pytest.skip("macOS only")
        assert "/private/tmp" in _writable_roots(str(cwd))
