"""项目配置：所有可调项集中在此，其他模块直接读属性（config.MODEL）。

在这里改值即可；同名环境变量或 .env 项可覆盖（如 MIND_MODEL=gpt-4o-mini）。
API_KEY 例外：密钥只从 .env / 环境变量读取，不写进代码。
CLI 覆盖由 main.py 调 init() 写入，优先级最高。
"""

import os
from pathlib import Path
from typing import Any


def _read_dotenv() -> dict[str, str]:
    """读取 .env：cwd 优先（后读覆盖先读），项目根兜底（全局命令任意目录可用）。"""
    root = Path(__file__).resolve().parent.parent
    values: dict[str, str] = {}
    for path in (root / ".env", Path.cwd() / ".env"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return values


_DOTENV = _read_dotenv()


def _env(key: str, default: Any) -> Any:
    """环境变量 / .env 覆盖，按默认值类型自动转换。"""
    value = os.environ.get(key) or _DOTENV.get(key)
    if value is None:
        return default
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


# ── 模型与连接 ───────────────────────────────────────────────
MODEL = _env("MIND_MODEL", "deepseek-flash")
BASE_URL = _env("OPENAI_BASE_URL", "https://api.deepseek.com/v1")  # OpenAI 兼容端点；None = SDK 默认
API_KEY = _env("OPENAI_API_KEY", None)  # 密钥只从 .env / 环境变量读，不写进代码
PROVIDER = _env("MIND_PROVIDER", "openai")  # 协议路由：openai 兼容 / anthropic 原生
ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY", None)  # PROVIDER=anthropic 时使用
ANTHROPIC_BASE_URL = _env("ANTHROPIC_BASE_URL", None)  # None = SDK 默认官方端点

# ── Agent 运行 ───────────────────────────────────────────────
DISABLED_TOOLS = frozenset(  # 逗号分隔的工具禁用名单（如评测防污染：MIND_DISABLED_TOOLS=fetch_url）
    t.strip() for t in _env("MIND_DISABLED_TOOLS", "").split(",") if t.strip()
)
MAX_TURNS = _env("MIND_MAX_TURNS", 0)  # 单次任务轮次预算：0 = 不限（默认），需要预算时设正整数
TURN_TIMEOUT = _env("MIND_TURN_TIMEOUT", 0)  # 单次任务墙钟上限（秒）：0 = 不限
TOKEN_BUDGET = _env("MIND_TOKEN_BUDGET", 0)  # 单次任务累计输入 token 上限：0 = 不限
MAX_RETRIES = _env("MIND_MAX_RETRIES", 3)  # 可重试 API 错误的最大自动重试次数
ECHO_REASONING = _env("MIND_ECHO_REASONING", "auto")  # auto（收到 400 再补空串）/ always / never

# ── 上下文与压缩 ─────────────────────────────────────────────
# 模型上下文窗口（tokens）；未列出的模型默认 128K 保守兜底，
# 用新模型时建议在此登记或设 MIND_CONTEXT_WINDOW 覆盖
MODEL_WINDOWS = {
    # OpenAI
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-5.5": 1_050_000,
    "gpt-5.5-pro": 1_050_000,
    # DeepSeek（V4.1 Flash / V4 Pro 官方 1M，旧 V3 系 128K）
    "deepseek-chat": 128_000,
    "deepseek-reasoner": 128_000,
    "deepseek-flash": 1_000_000,
    "deepseek-v4-pro": 1_000_000,
    # Anthropic（Opus 4.6 标准 200K / 1M beta；Opus 4.7 起 1M GA）
    "claude-opus-4-6": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-opus-4-7": 1_000_000,
    # Google（3.1 Pro 官方目录 1M，另有 2M 说法，取保守值）
    "gemini-3.1-pro-preview": 1_048_576,
    # 国产主流
    "kimi-k3": 1_048_576,
    "glm-5.3": 1_048_576,
    "glm-4.7": 202_752,
    "qwen3-max": 262_144,
    "minimax-m3": 1_000_000,
}
CONTEXT_WINDOW = _env("MIND_CONTEXT_WINDOW", 0) or MODEL_WINDOWS.get(MODEL, 128_000)
OUTPUT_RESERVE = _env("MIND_OUTPUT_RESERVE", 20_000)  # 新一轮输出预留
SAFETY_MARGIN = _env("MIND_SAFETY_MARGIN", 13_000)  # 计量误差与安全余量
OUTPUT_BUFFER = OUTPUT_RESERVE + SAFETY_MARGIN  # 有效窗口 = 窗口 - 缓冲
COMPACT_RATIO = _env("MIND_COMPACT_RATIO", 0.9)  # 全量压缩触发点（占有效窗口比例）
SNIP_THRESHOLD = _env("MIND_SNIP_THRESHOLD", 0.60)  # 利用率达到 60% 才启动清理
SNIP_HOT_OVERRIDE = _env("MIND_SNIP_HOT_OVERRIDE", 0.75)  # 超过 75% 即使缓存还热也照清
CACHE_COLD_AFTER_S = _env("MIND_CACHE_COLD_AFTER_S", 300)  # 距上次 API 调用 5 分钟视为缓存已冷
KEEP_RECENT_RESULTS = _env("MIND_KEEP_RECENT_RESULTS", 3)  # 最近 N 条工具结果永远保留

# ── 工具输出 ─────────────────────────────────────────────────
TOOL_RESULT_LIMIT = _env("MIND_TOOL_RESULT_LIMIT", 50_000)  # 工具结果超过即截断
TOOL_RESULT_KEEP = _env("MIND_TOOL_RESULT_KEEP", 2_000)  # 截断后保留前 2K 字符预览
MAX_GREP_MATCHES = _env("MIND_MAX_GREP_MATCHES", 100)
MAX_LIST_FILES = _env("MIND_MAX_LIST_FILES", 200)

# ── 会话持久化 ───────────────────────────────────────────────
SESSIONS_ROOT = _env("MIND_SESSIONS_ROOT", os.path.join(os.path.expanduser("~"), ".mindagent", "sessions"))
MAX_SESSIONS_PER_PROJECT = _env("MIND_MAX_SESSIONS_PER_PROJECT", 50)  # 每项目最多保留的会话数
MAX_SESSION_AGE_DAYS = _env("MIND_MAX_SESSION_AGE_DAYS", 30)  # 会话最长保留天数

# ── 沙箱执行 ─────────────────────────────────────────────────
# srt = Anthropic Sandbox Runtime（macOS seatbelt / Linux bubblewrap + 代理级网络白名单）
SANDBOX = _env("MIND_SANDBOX", "srt")  # srt / docker / none（os 为 srt 的旧别名）
SANDBOX_IMAGE = _env("MIND_SANDBOX_IMAGE", "python:3.12-slim")
SANDBOX_NETWORK = _env("MIND_SANDBOX_NETWORK", "allowlist")  # allowlist（域名白名单）/ off（全断网）
SANDBOX_ALLOW_DOMAINS = _env(
    "MIND_SANDBOX_ALLOW_DOMAINS",
    "github.com,*.github.com,api.github.com,raw.githubusercontent.com,"
    "pypi.org,*.pypi.org,files.pythonhosted.org,"
    "registry.npmjs.org,*.npmjs.org,"
    "crates.io,*.crates.io,proxy.golang.org,"
    "huggingface.co,*.huggingface.co",
)  # srt 不支持 "*"，这里写具体域名（子域用 *.example.com）
SANDBOX_DENY_READ = _env(
    "MIND_SANDBOX_DENY_READ", "~/.ssh,~/.aws,~/.gnupg,~/.config/gcloud"
)  # 沙箱内 shell 禁止读的目录（逗号分隔；置空则放行全部）

# ── 记忆系统 ─────────────────────────────────────────────────
MEMORY_ROOT = _env("MIND_MEMORY_ROOT", os.path.join(os.path.expanduser("~"), ".mindagent", "memory"))


_CONFIG_KEYS = {name for name in dir() if name.isupper() and not name.startswith("_")}


def init(**overrides: Any) -> None:
    """写入 CLI 覆盖（main.py 调用，优先级最高）；None 表示未指定、忽略。

    派生量同步：OUTPUT_BUFFER 由 OUTPUT_RESERVE + SAFETY_MARGIN 求和，
    覆盖任一源值后自动重算，避免出现两者不一致的配置。"""
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in _CONFIG_KEYS:
            raise KeyError(f"未知配置项：{key}")
        globals()[key] = value
    if overrides.get("OUTPUT_RESERVE") is not None or overrides.get("SAFETY_MARGIN") is not None:
        globals()["OUTPUT_BUFFER"] = globals()["OUTPUT_RESERVE"] + globals()["SAFETY_MARGIN"]
