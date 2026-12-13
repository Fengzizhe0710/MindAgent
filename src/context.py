"""MindAgent 上下文管理"""

import itertools
import os
import re
import tempfile
import time
from datetime import datetime

from . import config
from .message import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from .prompt import AGENT_MD_FILENAME

SNIP_PLACEHOLDER = "[Content snipped — re-read if needed]"
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files", "run_shell"}

_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

_spill_dir_path: str | None = None
_spill_counter = itertools.count(1)


def _spill_dir() -> str:
    """截断输出的落盘目录（每进程一个，0700 权限，随系统临时目录清理）。"""
    global _spill_dir_path
    if _spill_dir_path is None:
        _spill_dir_path = tempfile.mkdtemp(prefix="mindagent-toolout-")
    return _spill_dir_path


class ContextManager:
    def __init__(
        self,
        cwd: str,
        *,
        threshold: int | None = None,
        context_window: int = config.CONTEXT_WINDOW,
    ):
        self.cwd = os.path.abspath(cwd)
        self.context_window = context_window
        self.effective_window = context_window - config.OUTPUT_BUFFER  # 预留输出与余量
        self.threshold = threshold or int(self.effective_window * config.COMPACT_RATIO)
        self.last_call_time = 0.0  # 上次 API 调用时间（判断缓存冷热）
        self._last_input = 0  # 最近一次真实调用的 input tokens（budget 动态预算用）
        self._seen_dirs: set[str] = set()
        self.reset()

    def reset(self) -> None:
        self._seen_dirs = {self.cwd}

    @property
    def seen_dirs(self) -> list[str]:
        return sorted(self._seen_dirs)

    def restore_seen_dirs(self, dirs: list[str]) -> None:
        self._seen_dirs = set(dirs) | {self.cwd}

    # ---- 前缀组装（会话级稳定，只构建一次） ----

    def prefix_messages(self, system_text: str) -> list[BaseMessage]:
        return [SystemMessage(system_text), self._context_message()]

    def _context_message(self) -> HumanMessage:
        today = datetime.now()
        parts = [f"Current date: {today:%Y-%m-%d} ({_WEEKDAYS[today.weekday()]})"]
        for path in _find_agent_md_upwards(self.cwd):
            with open(path, encoding="utf-8") as f:
                parts.append(f"The following are the project instructions from {path} (follow them):\n\n{f.read().strip()}")
        return HumanMessage(content="\n\n".join(parts), metadata={"source": "context"})

    # ---- 子目录 AGENTS.md：访问到那个目录才加载（惰性，只注入一次） ----

    def maybe_subdir_context(self, path: str | None) -> HumanMessage | None:
        if not path:
            return None
        abs_path = os.path.abspath(os.path.join(self.cwd, path))
        directory = abs_path if os.path.isdir(abs_path) else os.path.dirname(abs_path)
        if directory != self.cwd and not directory.startswith(self.cwd + os.sep):
            return None  # cwd 之外不管（cwd 及祖先已在前缀里）
        chain = []
        cur = directory
        while cur != self.cwd:
            chain.append(cur)
            cur = os.path.dirname(cur)
        found = []
        for d in reversed(chain):  # 自顶向下
            if d in self._seen_dirs:
                continue
            self._seen_dirs.add(d)
            p = os.path.join(d, AGENT_MD_FILENAME)
            if os.path.isfile(p):
                found.append(p)
        if not found:
            return None
        body = "\n\n".join(
            f"Contents of {p}:\n\n{open(p, encoding='utf-8').read().strip()}" for p in found
        )
        return HumanMessage(
            content=f"The directory you just accessed contains additional project instructions:\n\n{body}",
            metadata={"source": "agent_md"},
        )

    # ---- 工具结果截断：固定上限与 budget 动态预算取小 ----

    def truncate_tool_result(self, content: str, tool_name: str = "tool") -> str:
        """超过预算即全量落盘 + 预览 + 路径（截断不丢数据）。
        budget 动态层：利用率 >50% 按窗口 30% 预算、>70% 按 15% 预算，
        与固定上限取小——窗口越满，单个结果允许占的空间越小。"""
        utilization = self._last_input / self.effective_window if self.effective_window else 0
        budget = config.TOOL_RESULT_LIMIT
        if utilization > 0.7:
            budget = min(budget, int(self.effective_window * 0.15))
        elif utilization > 0.5:
            budget = min(budget, int(self.effective_window * 0.30))
        if len(content) <= budget:
            return content
        path = self._spill(content, tool_name)
        keep = min(config.TOOL_RESULT_KEEP, budget)
        return (
            content[:keep]
            + f"\n\n[... Output too large ({len(content)} chars). Full output saved to {path}."
            " Use read_file (offset/limit) to page through it ...]"
        )

    def _spill(self, content: str, tool_name: str) -> str:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", tool_name)
        path = os.path.join(_spill_dir(), f"{next(_spill_counter):03d}-{safe_name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    # ---- 全量压缩判定：用最近一次真实调用的 input_tokens ----

    def last_input_tokens(self, messages: list[BaseMessage]) -> int:
        for m in reversed(messages):
            if isinstance(m, AIMessage) and m.usage_metadata:
                self._last_input = m.usage_metadata["input_tokens"]
                return self._last_input
        return self._last_input

    def needs_compaction(self, messages: list[BaseMessage], *, released_chars: int = 0) -> bool:
        # released_chars：snip 刚释放的字符数。上次 usage 反映的是清理前的大小，
        # 减去释放量（粗估 /4）再判断，避免 snip 完马上又触发全量压缩
        last_input = self.last_input_tokens(messages) - released_chars // 4
        return last_input > self.threshold

    # ---- Snip / Microcompact：两层轻量清理，在全量压缩之前 ----

    def snip_stale_results(self, messages: list[BaseMessage]) -> int:
        """Snip（压力驱动）：利用率 ≥60% 才考虑的选择性清理——同文件去重 + 保留最近 3 条。
        热缓存且 <75% 不动（改历史会废掉还有效的前缀缓存）。"""
        last_input = self.last_input_tokens(messages)
        utilization = last_input / self.effective_window if self.effective_window else 0
        if utilization < config.SNIP_THRESHOLD:
            return 0
        cache_hot = (
            self.last_call_time > 0
            and (time.time() - self.last_call_time) < config.CACHE_COLD_AFTER_S
        )
        if cache_hot and utilization < config.SNIP_HOT_OVERRIDE:
            return 0
        return self._clear_stale_results(messages, selective=True)

    def microcompact(self, messages: list[BaseMessage]) -> int:
        """Microcompact（时间驱动）：缓存已冷（≥5 分钟无调用）时无差别清理——
        除最近 3 条外全清，不问利用率（冷缓存重发全价，清理纯赚）。"""
        if not self.last_call_time or (time.time() - self.last_call_time) < config.CACHE_COLD_AFTER_S:
            return 0
        return self._clear_stale_results(messages, selective=False)

    def _clear_stale_results(self, messages: list[BaseMessage], *, selective: bool) -> int:
        """清理旧工具结果，返回释放的字符数。只改 ToolMessage 内容，
        AIMessage 的 tool_calls 不动——模型仍知道自己读过什么，需要可重读。"""
        results: list[tuple[int, str | None]] = []  # (msg_idx, file_path)
        for i, msg in enumerate(messages):
            if not isinstance(msg, ToolMessage):
                continue
            if msg.name not in SNIPPABLE_TOOLS:
                continue
            if not isinstance(msg.content, str) or msg.content == SNIP_PLACEHOLDER:
                continue
            file_path = (
                _find_tool_path(messages, msg.tool_call_id) if msg.name == "read_file" else None
            )
            results.append((i, file_path))

        if len(results) <= config.KEEP_RECENT_RESULTS:
            return 0

        to_snip: set[int] = set()
        if selective:  # snip：同一文件只留最新一次读取
            seen_files: dict[str, list[int]] = {}
            for idx, (_, file_path) in enumerate(results):
                if file_path:
                    seen_files.setdefault(file_path, []).append(idx)
            for indices in seen_files.values():
                to_snip.update(indices[:-1])
        to_snip.update(range(len(results) - config.KEEP_RECENT_RESULTS))  # 最近 N 条之前的全清

        released = 0
        for idx in to_snip:
            msg = messages[results[idx][0]]
            released += len(msg.content)
            msg.content = SNIP_PLACEHOLDER
        return released


def _find_tool_path(messages: list[BaseMessage], tool_call_id: str) -> str | None:
    """回查 tool_call_id 对应的 file_path 参数（snip 同文件去重用）。"""
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in msg.tool_calls:
                if tc["id"] == tool_call_id:
                    return tc["args"].get("file_path")
    return None


def _find_agent_md_upwards(cwd: str) -> list[str]:
    found = []
    d = os.path.abspath(cwd)
    while True:
        p = os.path.join(d, AGENT_MD_FILENAME)
        if os.path.isfile(p):
            found.append(p)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return list(reversed(found))  # 根目录在前，越靠近 cwd 的越靠后（后读到的优先）
