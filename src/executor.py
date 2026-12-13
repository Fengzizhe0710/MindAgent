"""执行后端：run_shell 的可插拔执行环境（本地 / OS 沙箱 / Docker）。

设计：
- 统一接口 run(command, timeout, cwd) -> ExecResult，stdout+stderr 合并、返回码不丢；
- MIND_SANDBOX=none|os|docker（默认 os）。os 模式按平台选 seatbelt（macOS）/
  bubblewrap（Linux）；Windows 无 OS 沙箱等价物，诚实降级为 Local + 警告；
- 沙箱语义：cwd 与记忆/计划/临时目录可写，其余只读；网络放行（调研需要）；
- 任何后端不可用都降级到 Local 并一次性警告——不假装有隔离。
"""

import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from . import config

_WARNED: set[str] = set()


def _warn_once(kind: str, message: str) -> None:
    if kind not in _WARNED:
        _WARNED.add(kind)
        print(f"[sandbox] {message}", flush=True)


@dataclass
class ExecResult:
    stdout: str
    returncode: int


def _subprocess_run(argv: list[str], *, timeout: float, cwd: str, shell: bool = False) -> ExecResult:
    """统一的子进程执行：stdout/stderr 合并、退出码附注，超时抛 RuntimeError。"""
    try:
        proc = subprocess.run(
            argv,  # shell=True 时传命令字符串；shell=False 时传 argv 列表
            shell=shell,
            cwd=cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Command timed out after {timeout}s")
    output = proc.stdout
    if proc.stderr:
        output += ("\n" if output else "") + proc.stderr
    if proc.returncode != 0:
        output += f"\n[exit code: {proc.returncode}]"
    return ExecResult(stdout=output or "[no output]", returncode=proc.returncode)


class LocalExecutor:
    """无沙箱：裸 subprocess（MIND_SANDBOX=none 或降级兜底）。"""

    def run(self, command: str, *, timeout: float, cwd: str) -> ExecResult:
        return _subprocess_run(command, timeout=timeout, cwd=cwd, shell=True)


class SeatbeltExecutor:
    """macOS seatbelt（sandbox-exec）：默认只读，cwd/记忆/计划/临时目录可写。"""

    def _profile(self, cwd: str) -> str:
        roots = _writable_roots(cwd)
        allows = "\n".join(f'(allow file-write* (subpath "{r}"))' for r in roots)
        return f"""(version 1)
(deny default)
(allow file-read*)
(allow process-exec)
(allow process-fork)
(allow network*)
(allow file-write* (literal "/dev/null") (literal "/dev/tty"))
{allows}
"""

    def run(self, command: str, *, timeout: float, cwd: str) -> ExecResult:
        with tempfile.NamedTemporaryFile("w", suffix=".sb", delete=False) as f:
            f.write(self._profile(cwd))
            profile_path = f.name
        try:
            return _subprocess_run(
                ["sandbox-exec", "-f", profile_path, "sh", "-c", command], timeout=timeout, cwd=cwd
            )
        finally:
            os.unlink(profile_path)


class BubblewrapExecutor:
    """Linux bubblewrap：根只读绑定，cwd/记忆/计划目录可写覆盖，/tmp 独立 tmpfs。"""

    def run(self, command: str, *, timeout: float, cwd: str) -> ExecResult:
        argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
        for root in _writable_roots(cwd):
            argv += ["--bind", root, root]
        argv += ["--", "sh", "-c", command]
        return _subprocess_run(argv, timeout=timeout, cwd=cwd)


class DockerExecutor:
    """Docker 容器执行：cwd 与记忆目录同路径挂载，容器内 sh -c。"""

    def run(self, command: str, *, timeout: float, cwd: str) -> ExecResult:
        argv = [
            "docker", "run", "--rm", "-i",
            "-v", f"{cwd}:{cwd}",
            "-w", cwd,
        ]
        for root in _writable_roots(cwd)[1:]:  # 记忆/计划目录也挂载（[0] 是 cwd 本身）
            argv += ["-v", f"{root}:{root}"]
        argv += [config.SANDBOX_IMAGE, "sh", "-c", command]
        return _subprocess_run(argv, timeout=timeout, cwd=cwd)


def _writable_roots(cwd: str) -> list[str]:
    """沙箱内可写的目录：cwd、项目记忆目录、计划目录、系统临时目录。"""
    from . import memory

    roots = [
        os.path.abspath(cwd),
        memory.memory_dir(cwd),
        os.path.abspath(os.path.join(config.SESSIONS_ROOT, "..", "plans")),
        os.path.realpath(tempfile.gettempdir()),
        "/tmp",  # 通用临时目录（macOS 上 TMPDIR 是 /var/folders/...，不等于 /tmp）
    ]
    if platform.system() == "Darwin":
        roots.append("/private/tmp")  # /tmp 是指向 /private/tmp 的符号链接，seatbelt 按真实路径匹配
    return roots


def get_executor() -> LocalExecutor | SeatbeltExecutor | BubblewrapExecutor | DockerExecutor:
    """按 MIND_SANDBOX 与平台选择执行后端；不可用则降级 Local + 一次性警告。"""
    mode = config.SANDBOX
    system = platform.system()
    if mode == "none":
        return LocalExecutor()
    if mode == "docker":
        if shutil.which("docker"):
            return DockerExecutor()
        _warn_once("docker", "未检测到 docker，回退到本地执行（无容器隔离）")
        return LocalExecutor()
    if mode == "os":
        if system == "Darwin" and shutil.which("sandbox-exec"):
            return SeatbeltExecutor()
        if system == "Linux" and shutil.which("bwrap"):
            return BubblewrapExecutor()
        if system == "Windows":
            _warn_once("os", "Windows 无 OS 级沙箱（seatbelt/bwrap 等价物），仅启用 cwd 写白名单")
        else:
            _warn_once("os", f"当前平台（{system}）沙箱后端不可用，回退到本地执行")
        return LocalExecutor()
    _warn_once("mode", f"未知 MIND_SANDBOX={mode}，按本地执行")
    return LocalExecutor()
