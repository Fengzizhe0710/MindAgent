"""MindAgent 工具系统"""

import fnmatch
import glob as globmod
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable

from . import config
from . import memory

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}

_read_state: dict[str, float] = {}  # abs path -> mtime，read_file 记录，写/改前校验


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    execute: Callable[[dict[str, Any]], Any]
    deferred: bool = False  # True 时先不发 schema，模型用 tool_search 查询后才纳入后续请求

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def _read_file(args: dict[str, Any]) -> str:
    """
    读取指定文件的内容，支持分页读取，并为每一行添加行号。
    
    该函数主要用于 Agent 框架中，允许大模型按需读取文件片段，
    避免一次性加载大文件导致上下文溢出。同时会记录文件的最后修改时间。

    Args:
        args (dict[str, Any]): 包含读取参数的字典，结构如下：
            - file_path (str): 必填，要读取的文件路径。
            - offset (int): 可选，起始行号（从 1 开始），默认为 1。
            - limit (int): 可选，要读取的行数。如果不传，则读取到文件末尾。

    Returns:
        str: 格式化后的文件内容字符串。
             - 每行格式为：`   行号 | 内容`。
             - 如果是部分读取，会在开头添加 `[lines X-Y of Z]` 的范围提示。

    Raises:
        KeyError: 如果 args 中缺少 'file_path' 键。
        FileNotFoundError: 如果指定的文件路径不存在。
    """
    
    # 解析参数
    path = args["file_path"]
    offset = max(int(args.get("offset", 1)), 1)  
    limit = args.get("limit")
    
    # 读文件 并记录修改时间
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    _read_state[os.path.abspath(path)] = os.stat(path).st_mtime
    
    # 确定选择范围
    total = len(lines)
    start = offset - 1
    end = total if limit is None else min(start + int(limit), total)
    selected = lines[start:end]
    
    # 输出带行号 辅助模型定位
    header = f"[lines {start + 1}-{end} of {total}]\n" if start > 0 or end < total else ""
    return header + "\n".join(f"{i:>4} | {line}" for i, line in enumerate(selected, start + 1))


def _check_fresh(path: str) -> None:
    """先读后写校验：已存在的文件必须读过、且读后被外部修改过要重读。"""
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        return  # 新文件不校验
    if abs_path not in _read_state:
        raise ValueError(f"You must use read_file on this file before modifying it: {path}")
    if os.stat(abs_path).st_mtime != _read_state[abs_path]:
        raise ValueError(f"{path} was modified externally since your last read. Please read_file it again.")


def _check_write_allowed(path: str) -> None:
    """cwd 写白名单（MIND_SANDBOX != none 时生效）：只允许写 cwd/记忆/计划/临时目录。

    文件工具是进程内操作，OS 沙箱管不到——这是与 run_shell 沙箱配套的应用层边界。"""
    if config.SANDBOX == "none":
        return
    from .executor import _writable_roots

    abs_path = os.path.abspath(path)
    for root in _writable_roots(os.getcwd()):
        if abs_path == root or abs_path.startswith(root + os.sep):
            return
    raise ValueError(
        f"Write outside sandbox is not allowed: {path} "
        "(only cwd, memory/plans dirs, and the system temp dir are writable)"
    )
    

# ---- 写前预览：生成 unified diff，不落盘（权限确认时展示给用户） ----


def _diff_preview(old_content: str, new_content: str, path: str, *, max_lines: int = 120) -> str:
    """用 difflib 生成 unified diff（旧文件→拟议新内容）。新文件全部显示为新增。"""
    import difflib

    old_lines = old_content.splitlines(keepends=True)
    new_lines = new_content.splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(old_lines, new_lines, fromfile=path, tofile=path + " (proposed)", lineterm="")
    )
    if len(diff) > max_lines:
        diff = diff[:max_lines] + [f"\n... ({len(diff) - max_lines} more diff lines)"]
    return "".join(diff) if diff else "(no changes)"


def _compute_edit_updated(path: str, old: str, new: str) -> tuple[str, int, str]:
    """edit_file 的匹配与替换计算（不含写盘与校验）：返回 (新全文, 匹配行号, 实际匹配串)。"""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    actual = _find_actual(content, old)
    if actual is None:
        raise ValueError(f"old_string not found in {path}")
    if content.count(actual) > 1:
        raise ValueError(f"old_string occurs {content.count(actual)} times in {path}; it must be unique.")
    updated = content.replace(actual, new)
    line_no = content.split(actual)[0].count("\n") + 1
    return updated, line_no, actual


def preview_change(name: str, args: dict[str, Any]) -> str | None:
    """写类工具（write_file/edit_file）的写前 diff 预览；非写类返回 None。

    不校验先读后写、不落盘——确认预览只负责"将要发生什么"的可视化。
    任何失败都降级为 None（摘要确认兜底），不阻断权限流程。
    """
    if name not in ("write_file", "edit_file"):
        return None
    try:
        path = args["file_path"]
        if name == "edit_file":
            updated, _, _ = _compute_edit_updated(path, args["old_string"], args["new_string"])
            with open(path, encoding="utf-8") as f:
                old_content = f.read()
            return _diff_preview(old_content, updated, path)
        content = args["content"]
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                old_content = f.read()
        else:
            old_content = ""  # 新文件：全部显示为新增
        return _diff_preview(old_content, content, path)
    except Exception:
        return None


def _write_file(args: dict[str, Any]) -> str:
    """
    将指定内容写入目标文件，必要时自动创建父级目录。

    该函数主要用于 Agent 框架中，允许大模型将生成的内容持久化到磁盘。
    写入前会通过先读后写校验机制，防止意外覆盖他人修改。
    写入完成后返回一段带有行数统计和内容预览的结果摘要。

    Args:
        args (dict[str, Any]): 包含写入参数的字典，结构如下：
            - file_path (str): 必填，目标文件的路径。
            - content (str): 必填，要写入文件的全部文本内容。

    Returns:
        str: 写入结果的摘要字符串。
             - 开头包含写入成功提示及总行数。
             - 随后附带最多前 30 行的带行号预览。
             - 若总行数超过 30 行，末尾会追加省略提示。

    Raises:
        KeyError: 如果 args 中缺少 'file_path' 或 'content' 键。
        ValueError: 如果先读后写校验未通过。
    """
    
    path, content = args["file_path"], args["content"]
    _check_write_allowed(path)  # 沙箱：只许写 cwd/记忆/计划/临时目录
    _check_fresh(path)  # 写之前必须读 并防止读取文件写之前已被修改
    
    # 创建目录并写入
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    memory.maybe_update_index(path)

    # 保存最新修改信息
    _read_state[os.path.abspath(path)] = os.stat(path).st_mtime
    lines = content.split("\n")
    preview = "\n".join(f"{i:>4} | {line}" for i, line in enumerate(lines[:30], 1))
    note = f"\n  ... ({len(lines)} lines total)" if len(lines) > 30 else ""
    return f"Successfully wrote to {path} ({len(lines)} lines)\n\n{preview}{note}"


def _normalize_quotes(s: str) -> str:
    """
    将文本中的各种特殊引号（如全角引号、弯引号、撇号）统一归一化为标准 ASCII 引号。
    
    主要用于解决大模型在生成替换文本时，可能将文件中的特殊符号“翻译”成常规符号，
    导致精确匹配失败的问题。
    """
    return (
        s.replace("‘", "'")
        .replace("’", "'")
        .replace("′", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("″", '"')
    )


def _find_actual(content: str, old: str) -> str | None:
    """先精确匹配，失败后弯引号归一化兜底；返回文件中的原始串。"""
    if old in content:
        return old
    norm_old = _normalize_quotes(old)
    norm_content = _normalize_quotes(content)
    idx = norm_content.find(norm_old)
    if idx != -1:
        return content[idx : idx + len(old)]
    return None


def _edit_file(args: dict[str, Any]) -> str:
    """
    在指定文件中查找并替换唯一的字符串片段，并返回类似 Git Diff 格式的修改摘要。
    
    该函数主要用于 Agent 框架中，允许大模型对文件进行局部精确修改。
    内置了先读后写校验、唯一性校验以及引号归一化容错机制。

    Args:
        args (dict[str, Any]): 包含编辑参数的字典，结构如下：
            - file_path (str): 必填，要编辑的文件路径。
            - old_string (str): 必填，要被替换的原始字符串（必须在文件中唯一）。
            - new_string (str): 必填，替换后的新字符串。

    Returns:
        str: 编辑结果的摘要字符串。
             - 包含成功提示及是否使用了归一化匹配的说明。
             - 附带类似 Git Diff 格式的修改前后对比（以 - 和 + 开头）。

    Raises:
        KeyError: 如果 args 中缺少必要的键。
        ValueError: 如果先读后写校验失败，或 old_string 未找到/不唯一。
    """
    
    path, old, new = args["file_path"], args["old_string"], args["new_string"]
    _check_write_allowed(path)
    _check_fresh(path)

    updated, line_no, actual = _compute_edit_updated(path, old, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write(updated)
    memory.maybe_update_index(path)
    _read_state[os.path.abspath(path)] = os.stat(path).st_mtime

    old_lines, new_lines = actual.split("\n"), new.split("\n")
    diff = [f"@@ -{line_no},{len(old_lines)} +{line_no},{len(new_lines)} @@"]
    diff += [f"- {line}" for line in old_lines]
    diff += [f"+ {line}" for line in new_lines]
    note = " (matched via quote normalization)" if actual != old else ""
    return f"Successfully edited {path}{note}\n\n" + "\n".join(diff)


def _list_files(args: dict[str, Any]) -> str:
    """
    根据通配符模式递归搜索项目中的文件，并返回过滤与截断后的文件路径列表。

    该函数主要用于 Agent 框架中，允许大模型在修改代码前探索项目结构。
    内置了垃圾目录过滤（如 .git、node_modules）、文件类型校验以及结果截断机制，
    以防止返回过多无关内容导致大模型的上下文窗口（Token）爆炸。

    Args:
        args (dict[str, Any]): 包含搜索参数的字典，结构如下：
            - pattern (str): 必填，用于匹配文件的通配符模式（如 "**/*.py"）。
            - path (str): 选填，搜索的根目录路径。若未提供，默认为当前目录 ("."）。

    Returns:
        str: 搜索结果的摘要字符串。
             - 若未找到匹配项，返回 "No files found matching the pattern."。
             - 若找到，返回按字母排序的文件路径列表（每行一个）。
             - 若结果数量超过 config.MAX_LIST_FILES，末尾会追加 "... and X more" 提示。
    """
    
    pattern = args["pattern"]
    root = args.get("path") or "."
    hits = globmod.glob(pattern, root_dir=root, recursive=True)
    hits = [
        h
        for h in hits
        if not any(p in SKIP_DIRS or p.startswith(".git") for p in h.split(os.sep))
    ]
    hits = sorted(h for h in hits if os.path.isfile(os.path.join(root, h)))
    if not hits:
        return "No files found matching the pattern."
    shown, extra = hits[:config.MAX_LIST_FILES], len(hits) - config.MAX_LIST_FILES
    return "\n".join(shown) + (f"\n... and {extra} more" if extra > 0 else "")


def _grep_search(args: dict[str, Any]) -> str:
    """
    在指定目录中递归搜索匹配正则表达式的文件内容，并返回带行号的匹配结果。

    该函数主要用于 Agent 框架中，允许大模型通过正则表达式快速定位代码片段。
    内置了正则预编译校验、垃圾目录过滤、文件类型过滤、单行长度截断以及结果数量截断机制，
    以确保搜索的高效性并防止返回过多内容导致大模型的上下文窗口（Token）爆炸。

    Args:
        args (dict[str, Any]): 包含搜索参数的字典，结构如下：
            - pattern (str): 必填，用于匹配文件内容的正则表达式模式。
            - path (str): 选填，搜索的根目录路径。若未提供，默认为当前目录 ("."）。
            - include (str): 选填，用于过滤文件名的通配符模式（如 "*.py"）。若未提供，则搜索所有文件。

    Returns:
        str: 搜索结果的摘要字符串。
             - 若未找到匹配项，返回 "No matches found."。
             - 若找到，返回格式为 "文件路径:行号: 匹配内容" 的列表（每行一个）。
             - 若单行内容超过 200 个字符，会被截断。
             - 若结果数量超过 config.MAX_GREP_MATCHES，末尾会追加 "... and X more matches" 提示。

    Raises:
        KeyError: 如果 args 中缺少必要的 'pattern' 键。
        ValueError: 如果提供的正则表达式模式无效（无法编译）。
    """
    
    try:
        pattern = re.compile(args["pattern"])
    except re.error as e:
        raise ValueError(f"Invalid regex pattern: {e}")
    root = args.get("path") or "."
    include = args.get("include")
    
    matches: list[str] = []
    extra = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            if include and not fnmatch.fnmatch(name, include):
                continue
            fp = os.path.join(dirpath, name)
            try:
                with open(fp, encoding="utf-8") as f:
                    for i, line in enumerate(f, 1):
                        if pattern.search(line):
                            if len(matches) < config.MAX_GREP_MATCHES:
                                matches.append(f"{fp}:{i}: {line.rstrip()[:200]}")
                            else:
                                extra += 1
            except (OSError, UnicodeDecodeError):
                continue
    if not matches:
        return "No matches found."
    return "\n".join(matches) + (f"\n... and {extra} more matches" if extra else "")


def _fetch_url(args: dict[str, Any]) -> str:
    """拉取 URL 内容并转为可读文本（参考 claude-code-from-scratch 的 web_fetch）。

    HTML 剥壳：script/style 整块删除 → 去标签 → 实体还原 → 空白压缩；
    JSON/纯文本原样返回。max_length 默认 50000 字符截断（大结果由 agent 层 spill 落盘）。
    失败（超时/网络/HTTP 错误）返回错误文本而非抛异常——模型据此换 URL 或放弃，
    不中断 ReAct 循环。网络读取无本地副作用，列入 READ_TOOLS 可并行。
    """
    import httpx

    url = args["url"]
    max_length = int(args.get("max_length", 50000))
    try:
        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "mindagent/1.0"},
        ) as client:
            res = client.get(url)
        if res.status_code >= 400:
            return f"HTTP error: {res.status_code} {res.reason_phrase}"
        content_type = res.headers.get("content-type", "")
        text = res.text
        if "html" in content_type:
            text = re.sub(r"<script[\s\S]*?</script>", "", text, flags=re.IGNORECASE)
            text = re.sub(r"<style[\s\S]*?</style>", "", text, flags=re.IGNORECASE)
            text = re.sub(r"<[^>]*>", " ", text)
            for entity, ch in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"')):
                text = text.replace(entity, ch)
            text = re.sub(r"[ \t]{2,}", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > max_length:
            text = text[:max_length] + f"\n\n[... truncated at {max_length} characters]"
        return text or "(empty response)"
    except httpx.TimeoutException:
        return "Error: Request timed out (30s)"
    except Exception as e:
        return f"Error fetching {url}: {e}"


def _run_shell(args: dict[str, Any]) -> str:
    """
    在系统的 Shell 环境中执行命令，并捕获其标准输出、标准错误及退出状态码。

    该函数主要用于 Agent 框架中，赋予大模型执行系统命令（如 git、ls、python 脚本等）的能力。
    内置了超时保护、输出流合并、非零退出码标记以及空输出兜底机制，
    以确保命令执行的安全性，并向大模型提供完整、连贯的执行上下文。

    Args:
        args (dict[str, Any]): 包含执行参数的字典，结构如下：
            - command (str): 必填，要执行的完整 Shell 命令字符串（支持管道符等复杂语法）。
            - timeout (int): 选填，命令执行的最大等待时间（秒）。若未提供，默认为 120 秒。

    Returns:
        str: 命令执行的完整输出摘要字符串。
             - 包含标准输出（stdout）和标准错误（stderr）的合并内容。
             - 若命令异常退出（returncode != 0），末尾会追加 "[exit code: X]" 提示。
             - 若命令无任何输出，返回 "[no output]" 以避免大模型产生幻觉。

    Raises:
        KeyError: 如果 args 中缺少必要的 'command' 键。
        RuntimeError: 如果命令执行时间超过了设定的 timeout 限制，进程被强制终止。
    """
    
    command = args["command"]
    timeout = args.get("timeout", 120)
    cwd = args.get("_cwd") or os.getcwd()  # agent 注入的工作目录，缺省为进程 cwd
    from .executor import get_executor

    return get_executor().run(command, timeout=timeout, cwd=cwd).stdout


TOOLS: list[Tool] = [
    Tool(
        name="read_file",
        description="Read a file's contents with line numbers. You must read a file before modifying it. Use offset/limit to page through large files.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file"},
                "offset": {"type": "number", "description": "Starting line number (1-based, default 1)"},
                "limit": {"type": "number", "description": "Maximum number of lines to read (default: all)"},
            },
            "required": ["file_path"],
        },
        execute=_read_file,
    ),
    Tool(
        name="write_file",
        description="Write content to a file (creates it if missing, overwrites if it exists, creates parent directories). You must read an existing file before overwriting it.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file"},
                "content": {"type": "string", "description": "The full content to write"},
            },
            "required": ["file_path", "content"],
        },
        execute=_write_file,
    ),
    Tool(
        name="edit_file",
        description="Replace an exact string in a file. old_string must match the file content exactly (including whitespace) and be unique. Read the file first.",
        input_schema={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the file"},
                "old_string": {"type": "string", "description": "The exact string to replace"},
                "new_string": {"type": "string", "description": "The replacement string"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
        execute=_edit_file,
    ),
    Tool(
        name="list_files",
        description="List files matching a glob pattern (e.g. **/*.py, src/**/*). Returns matching file paths.",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern"},
                "path": {"type": "string", "description": "Base directory (default: current directory)"},
            },
            "required": ["pattern"],
        },
        execute=_list_files,
    ),
    Tool(
        name="grep_search",
        description="Search file contents with a regex pattern. Returns path:line:content (up to 100 matches). Use include to filter by filename (e.g. *.py).",
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern"},
                "path": {"type": "string", "description": "Directory or file to search (default: current directory)"},
                "include": {"type": "string", "description": "Filename filter, e.g. *.py"},
            },
            "required": ["pattern"],
        },
        execute=_grep_search,
    ),
    Tool(
        name="run_shell",
        description="Run a shell command and return stdout/stderr (default 120s timeout, non-zero exit codes annotated, long output truncated with a saved copy).",
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to execute"},
                "timeout": {"type": "number", "description": "Timeout in seconds (default 120)"},
            },
            "required": ["command"],
        },
        execute=_run_shell,
    ),
    Tool(
        name="fetch_url",
        description=(
            "Fetch a URL and return its content as text. For HTML pages, tags are stripped "
            "to return readable text. For JSON/text responses, content is returned directly. "
            "Use for web research and documentation lookups."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL to fetch"},
                "max_length": {
                    "type": "number",
                    "description": "Maximum content length in characters (default 50000)",
                },
            },
            "required": ["url"],
        },
        execute=_fetch_url,
        deferred=True,  # 默认不激活：tool_search("fetch"/"web"/"url") 后才纳入请求
    ),
]


def get_tool(name: str) -> Tool | None:
    for tool in TOOLS:
        if tool.name == name:
            return tool
    return None
