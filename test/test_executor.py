"""执行后端：Local / seatbelt / bubblewrap / Docker 与 cwd 写白名单。"""

import os
import platform
import subprocess

import pytest

from src import config, tool
from src.executor import (
    BubblewrapExecutor,
    DockerExecutor,
    LocalExecutor,
    SeatbeltExecutor,
    _writable_roots,
    get_executor,
)


@pytest.fixture(autouse=True)
def _clear_warn():
    from src import executor as ex

    ex._WARNED.clear()
    yield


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


@pytest.mark.skipif(platform.system() != "Darwin" or not os.path.exists("/usr/bin/sandbox-exec"), reason="macOS seatbelt only")
class TestSeatbelt:
    def test_run_inside_cwd_allowed(self, cwd):
        out = SeatbeltExecutor().run("echo ok > result.txt && cat result.txt", timeout=10, cwd=str(cwd)).stdout
        assert "ok" in out
        assert (cwd / "result.txt").read_text().strip() == "ok"

    def test_write_outside_cwd_denied(self, cwd):
        # 用 /etc（一定不在任何白名单），避免 HOME 恰好落在系统临时目录下被豁免
        out = SeatbeltExecutor().run(
            "echo bad > /etc/mindagent-should-not-exist.txt", timeout=10, cwd=str(cwd)
        ).stdout
        assert "[exit code:" in out  # seatbelt 拦截写入，sh 报错非零退出
        assert not os.path.exists("/etc/mindagent-should-not-exist.txt")

    def test_tmp_writable(self, cwd):
        out = SeatbeltExecutor().run("echo tmp-ok > /tmp/mindagent-sandbox-test.txt && cat /tmp/mindagent-sandbox-test.txt", timeout=10, cwd=str(cwd)).stdout
        assert "tmp-ok" in out

    def test_profile_contains_roots(self, cwd):
        profile = SeatbeltExecutor()._profile(str(cwd))
        assert "(deny default)" in profile
        assert f'(subpath "{os.path.abspath(cwd)}")' in profile


class TestBubblewrapCommand:
    def test_argv_construction(self, cwd, monkeypatch):
        captured = {}

        def fake_run(argv, **kw):
            captured["argv"] = argv
            from src.executor import ExecResult

            return ExecResult(stdout="ok", returncode=0)

        monkeypatch.setattr("src.executor._subprocess_run", fake_run)
        BubblewrapExecutor().run("echo hi", timeout=10, cwd=str(cwd))
        argv = captured["argv"]
        assert argv[:2] == ["bwrap", "--ro-bind"]
        assert ["--bind", os.path.abspath(cwd), os.path.abspath(cwd)] == argv[argv.index("--bind") : argv.index("--bind") + 3]
        assert argv[-3:] == ["sh", "-c", "echo hi"]


class TestDockerCommand:
    def test_argv_construction(self, cwd, monkeypatch):
        captured = {}

        def fake_run(argv, **kw):
            captured["argv"] = argv
            from src.executor import ExecResult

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

    def test_windows_degrades_with_warning(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        assert isinstance(get_executor(), LocalExecutor)
        from src.executor import _WARNED

        assert "os" in _WARNED

    def test_macos_seatbelt(self, monkeypatch):
        if platform.system() != "Darwin":
            pytest.skip("macOS only")
        monkeypatch.setattr(config, "SANDBOX", "os")
        assert isinstance(get_executor(), SeatbeltExecutor)


class TestWriteAllowlist:
    def test_write_outside_cwd_denied(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
        with pytest.raises(ValueError, match="outside sandbox"):
            tool._check_write_allowed("/etc/mindagent-outside.txt")

    def test_write_inside_cwd_allowed(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
        tool._check_write_allowed(str(cwd / "ok.txt"))

    def test_tmp_allowed(self, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
        tool._check_write_allowed("/tmp/mindagent-ok.txt")

    def test_none_mode_unrestricted(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "none")
        tool._check_write_allowed(os.path.join(os.environ["HOME"], "anywhere.txt"))

    def test_memory_dir_allowed(self, cwd, monkeypatch):
        from src import memory

        monkeypatch.setattr(config, "SANDBOX", "os")
        tool._check_write_allowed(os.path.join(memory.memory_dir(str(cwd)), "note.md"))

    def test_write_file_enforced_end_to_end(self, cwd, monkeypatch):
        monkeypatch.setattr(config, "SANDBOX", "os")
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
