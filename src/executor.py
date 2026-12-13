"""执行后端：run_shell 的可插拔执行环境（srt 沙箱 / Docker / 本地）。

设计：
- 统一接口 run(command, timeout, cwd) -> ExecResult，stdout+stderr 合并、返回码不丢；
- MIND_SANDBOX=srt|docker|none（默认 srt）。srt 是 Anthropic Sandbox Runtime
  （https://github.com/anthropics/sandbox-runtime，`npm i -g @anthropic-ai/sandbox-runtime`）：
  macOS 用 sandbox-exec、Linux 用 bubblewrap 做 OS 级隔离，网络走宿主机侧代理
  按域名白名单放行。旧值 "os" 保留为 srt 的别名（向后兼容）；
- 沙箱语义与 srt 的能力对齐：
  * 写：默认全拒，只放行 cwd / 记忆 / 计划 / 临时目录（allowWrite 白名单）；
  * 读：默认放行，凭证目录（~/.ssh、~/.aws、~/.gnupg）显式拒绝（denyRead）；
  * 网络：默认按域名白名单放行（MIND_SANDBOX_NETWORK=off 则完全断网）；
- 任何后端不可用都降级到 Local 并一次性警告——不假装有隔离。
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from . import config

_WARNED: set[str] = set()
_SETTINGS_FILES: dict[str, str] = {}  # 内容哈希 → settings 文件路径（进程内复用，避免每次重写）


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


class SrtExecutor:
    """Anthropic Sandbox Runtime：OS 级文件系统隔离 + 代理级网络白名单。

    每次执行生成一份 srt settings（写白名单/读黑名单/域名白名单），
    用 `srt --settings <file> -c <command>` 跑子进程；settings 按内容哈希缓存复用。
    """

    def settings(self, cwd: str) -> dict:
        """构造 srt 配置：写白名单、凭证目录读黑名单、域名白名单。"""
        allowed = [] if config.SANDBOX_NETWORK == "off" else _domain_list(config.SANDBOX_ALLOW_DOMAINS)
        return {
            "network": {
                "allowedDomains": allowed,
                "deniedDomains": [],
            },
            "filesystem": {
                "denyRead": _path_list(config.SANDBOX_DENY_READ),
                "allowRead": [],
                "allowWrite": _writable_roots(cwd),
                "denyWrite": [],
            },
        }

    def _settings_path(self, cwd: str) -> str:
        """把配置写到临时文件（0600），同内容只写一次。"""
        payload = json.dumps(self.settings(cwd), sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        path = _SETTINGS_FILES.get(digest)
        if path and os.path.exists(path):
            return path
        directory = tempfile.mkdtemp(prefix="mindagent-srt-")
        path = os.path.join(directory, "settings.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
        os.chmod(directory, 0o700)
        os.chmod(path, 0o600)
        _SETTINGS_FILES[digest] = path
        return path

    def run(self, command: str, *, timeout: float, cwd: str) -> ExecResult:
        # -c 直接按 shell 语义执行命令串（等同 sh -c），不做参数转义
        return _subprocess_run(
            ["srt", "--settings", self._settings_path(cwd), "-c", command],
            timeout=timeout,
            cwd=cwd,
        )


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
    """沙箱内可写的目录：cwd、项目记忆目录、计划目录、系统临时目录（去重保序）。

    srt 允许白名单里出现尚未创建的路径（如还没建过的 plans 目录），
    所以这里不做存在性过滤——语义与旧 seatbelt 实现保持一致。"""
    from . import memory

    candidates = [
        os.path.abspath(cwd),
        memory.memory_dir(cwd),
        os.path.abspath(os.path.join(config.SESSIONS_ROOT, "..", "plans")),
        os.path.realpath(tempfile.gettempdir()),
        "/tmp",  # 通用临时目录（macOS 上 TMPDIR 是 /var/folders/...，不等于 /tmp）
    ]
    if platform.system() == "Darwin":
        candidates.append("/private/tmp")  # /tmp 是指向 /private/tmp 的符号链接
    roots: list[str] = []
    for path in candidates:
        if path not in roots:
            roots.append(path)
    return roots


def _split_env(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _domain_list(value: str) -> list[str]:
    """域名白名单：srt 拒绝 "*" 这类过宽模式，只接受具体域名/子域通配（*.example.com）。"""
    domains = _split_env(value)
    kept = []
    for domain in domains:
        if domain in ("*", "*.", "."):
            _warn_once("network", 'srt 不支持全放行（"*"）；该条目已忽略，请写具体域名')
            continue
        kept.append(domain)
    return kept


def _path_list(value: str) -> list[str]:
    """路径列表：展开 ~ 并丢掉不存在的条目（srt 对不存在的写/读路径会报警）。"""
    paths = []
    for item in _split_env(value):
        path = os.path.expanduser(item)
        if path not in paths:
            paths.append(path)
    return paths


def get_executor() -> LocalExecutor | SrtExecutor | DockerExecutor:
    """按 MIND_SANDBOX 选择执行后端；不可用则降级 Local + 一次性警告。"""
    mode = config.SANDBOX
    if mode == "none":
        return LocalExecutor()
    if mode == "docker":
        if shutil.which("docker"):
            return DockerExecutor()
        _warn_once("docker", "未检测到 docker，回退到本地执行（无容器隔离）")
        return LocalExecutor()
    if mode in ("srt", "os"):  # "os" 是旧配置值，等价于 srt
        if shutil.which("srt"):
            return SrtExecutor()
        _warn_once(
            "srt",
            "未检测到 srt（npm i -g @anthropic-ai/sandbox-runtime），回退到本地执行（无 OS 级隔离）",
        )
        return LocalExecutor()
    _warn_once("mode", f"未知 MIND_SANDBOX={mode}，按本地执行")
    return LocalExecutor()
