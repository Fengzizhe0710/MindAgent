"""权限系统：工具调用的 allow / deny / confirm 判定。

模式：
- default：只读工具放行；危险命令、新建文件需确认
- acceptEdits：写文件放行，其余同 default
- bypassPermissions（--bypassPermissions）：全部放行（deny 规则除外）
- plan：只读探索，仅允许写计划文件

规则：~/.mindagent/settings.json 与 <cwd>/.mindagent/settings.json 的
permissions.allow / permissions.deny，形如 "run_shell(git *)" 或 "write_file"。
deny 永远优先——即使 --bypassPermissions 也不能绕过。

run_shell 规则的匹配语义（与 Claude Code 对齐）：
- 复合命令先按 && || ; | |& & 换行 拆成子命令
- allow：每个子命令都命中规则（只读子命令豁免），或整条命令命中前缀
- deny：任一子命令命中即拒
- 匹配前剥离包装：timeout/time/nice/nohup/stdbuf/command/builtin/noglob、
  裸 xargs、前置环境变量赋值——"timeout 30 npm test" 能被 "run_shell(npm test *)" 命中
- 批准"此类都允许"时按子命令存泛化规则：首个词 + *（git/npm/docker 等
  "子命令决定危险性"的动词取前两个词，防 "git *" 放行 push）
"""

import fnmatch
import json
import os
import re
from typing import Any

READ_TOOLS = {"read_file", "list_files", "grep_search", "fetch_url"}
EDIT_TOOLS = {"write_file", "edit_file"}

DANGEROUS_PATTERNS = [
    re.compile(p)
    for p in [
        r"\brm\s",
        r"\bgit\s+(push|reset|clean|checkout\s+\.)",
        r"\bsudo\b",
        r"\bmkfs\b",
        r"\bdd\s",
        r">\s*/dev/",
        r"\bkill\b",
        r"\bpkill\b",
        r"\breboot\b",
        r"\bshutdown\b",
    ]
]

# 只读命令白名单（首 token 匹配；含常见只读子命令）
SHELL_READONLY = re.compile(
    r"^\s*(ls|cat|cd|pwd|echo|grep|rg|find|head|tail|wc|sort|uniq|which|env|date|uname|"
    r"git\s+(status|log|diff|show|branch|remote|tag|describe)|"
    r"(npm|pnpm|yarn)\s+(test|run\s+test|list|ls)|pytest|python3?\s+-m\s+py_compile|tsc\s+--noEmit)\b"
)

_READONLY_BUILTINS = {"true", "false", ":"}

# 匹配前剥离的执行包装（它们只是"用另一种方式运行后面的命令"）
_WRAPPERS = {"time", "nice", "nohup", "stdbuf", "command", "builtin", "noglob"}
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S*\s+")

# 泛化存规则时取两个词的动词：第二个词决定危险性（git status vs git push）
_SENSITIVE_VERBS = {"git", "npm", "pnpm", "yarn", "docker", "kubectl", "brew", "pip", "pip3"}

_RULE_RE = re.compile(r"^([a-z_]+)(?:\((.+)\))?$")


def _load_settings(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _rules(cwd: str) -> dict[str, list[str]]:
    """用户级 + 项目级 settings 的 allow/deny 规则（项目级追加在后）。"""
    allow: list[str] = []
    deny: list[str] = []
    for path in (
        os.path.join(os.path.expanduser("~"), ".mindagent", "settings.json"),
        os.path.join(cwd, ".mindagent", "settings.json"),
    ):
        perms = _load_settings(path).get("permissions", {})
        allow.extend(perms.get("allow", []))
        deny.extend(perms.get("deny", []))
    return {"allow": allow, "deny": deny}


# ---- 命令解析：复合拆分与包装剥离 ----


def _split_compound(command: str) -> list[str]:
    """按 shell 操作符拆子命令（引号内的分隔符不拆，括号内的也不拆）。

    识别 && || ; | |& & 和换行。括号只追踪深度不做语义解析——
    被括号包住的片段作为整体交给 _strip_wrappers 剥层后再递归展开。
    """
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    depth = 0
    i = 0
    while i < len(command):
        ch = command[i]
        if quote is not None:
            current.append(ch)
            if ch == "\\" and i + 1 < len(command):
                current.append(command[i + 1])
                i += 1
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            current.append(ch)
            i += 1
            continue
        if ch == "(":
            depth += 1
            current.append(ch)
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            current.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < len(command):  # 转义字符原样保留
            current.append(ch)
            current.append(command[i + 1])
            i += 2
            continue
        two = command[i : i + 2]
        if depth == 0 and two in ("&&", "||", "|&"):
            parts.append("".join(current))
            current = []
            i += 2
            continue
        if depth == 0 and ch in ";|&\n":
            parts.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def _strip_wrappers(sub: str) -> str:
    """剥掉执行包装与环境变量赋值，露出真正的命令。

    "timeout 30 npm test" → "npm test"；"NODE_ENV=x npm test" → "npm test"；
    "(lsof x | tail)" → "lsof x | tail"（剥一层括号，内部操作符交给递归展开）。
    """
    s = sub.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    while True:
        m = _ENV_ASSIGN.match(s)
        if m:
            s = s[m.end() :].lstrip()
            continue
        tokens = s.split(None, 1)
        if len(tokens) < 2:
            return s.strip()
        head, rest = tokens
        if head == "timeout":
            # timeout 的参数是时长：连同时长一起剥
            rest_tokens = rest.split(None, 1)
            if rest_tokens and re.match(r"^\d", rest_tokens[0]):
                s = rest_tokens[1] if len(rest_tokens) > 1 else ""
                continue
            return s.strip()
        if head in _WRAPPERS or head == "xargs":
            s = rest
            continue
        return s.strip()


def _prefix_match(pattern: str, value: str) -> bool:
    """pattern 以 * 结尾 → 前缀匹配（"curl *" 也匹配裸命令 "curl"）；否则 fnmatch。

    例外：以 ** 结尾的模式（如 "src/**"）走 fnmatch，否则会被切成前缀 "src/*" 而失配。"""
    if pattern.endswith("**"):
        return fnmatch.fnmatch(value, pattern)
    if pattern.endswith("*"):
        prefix = pattern[:-1]
        return value.startswith(prefix) or value == prefix.rstrip()
    return fnmatch.fnmatch(value, pattern)


def _is_readonly(sub: str) -> bool:
    tokens = sub.split()
    return bool(tokens) and (
        tokens[0] in _READONLY_BUILTINS or bool(SHELL_READONLY.search(sub))
    )


def _subcommands(command: str, _depth: int = 0) -> list[str]:
    """拆出真正参与判定的子命令：拆分 → 剥包装/括号 → 括号内的操作符递归展开。"""
    if _depth > 5:
        return [command.strip()]
    subs: list[str] = []
    for s in _split_compound(command):
        s = _strip_wrappers(s)
        if not s:
            continue
        if any(op in s for op in ("&&", "||", ";", "|", "&", "\n")):
            subs.extend(_subcommands(s, _depth + 1))
        else:
            subs.append(s)
    return subs


def _parse_rule(rule: str, tool_name: str) -> str | None:
    """返回规则 pattern；工具名不匹配或裸工具名规则返回 None（None 表示"整条规则匹配"）。"""
    m = _RULE_RE.match(rule)
    if not m or m.group(1) != tool_name:
        return None
    return m.group(2)  # None = 裸工具名，匹配该工具的全部调用


def _rule_allows(rule: str, tool_name: str, args: dict[str, Any]) -> bool:
    """allow 语义：run_shell 的每个子命令都命中（只读子命令豁免），或整条命中前缀。

    非 shell 工具对整个目标串做匹配。旧式"整条命令*"规则通过整条前缀匹配保持有效。
    """
    pattern = _parse_rule(rule, tool_name)
    if pattern is None:
        m = _RULE_RE.match(rule)
        return bool(m and m.group(1) == tool_name and m.group(2) is None)
    if tool_name != "run_shell":
        value = args.get("file_path") or args.get("path") or ""
        return _prefix_match(pattern, str(value))
    command = str(args.get("command", ""))
    # 旧式"整条复合命令*"规则（pattern 含操作符）按整条前缀匹配，兼容历史规则；
    # 新式前缀规则必须走子命令语义——否则 "npm test *" 会放行 "npm test && rm x"
    if any(op in pattern for op in ("&&", "||", ";", "|", "&", "\n")) and _prefix_match(
        pattern, command
    ):
        return True
    subs = _subcommands(command)
    return bool(subs) and all(
        _prefix_match(pattern, s) or _is_readonly(s) for s in subs
    )


def _rule_hits(rule: str, tool_name: str, args: dict[str, Any]) -> bool:
    """deny 语义：任一子命令命中即命中（deny 不做只读豁免）。"""
    pattern = _parse_rule(rule, tool_name)
    if pattern is None:
        m = _RULE_RE.match(rule)
        return bool(m and m.group(1) == tool_name and m.group(2) is None)
    if tool_name != "run_shell":
        value = args.get("file_path") or args.get("path") or ""
        return _prefix_match(pattern, str(value))
    command = str(args.get("command", ""))
    # 同 allow：仅旧式复合 pattern 才按整条前缀匹配
    if any(op in pattern for op in ("&&", "||", ";", "|", "&", "\n")) and _prefix_match(
        pattern, command
    ):
        return True
    subs = _subcommands(command)
    return any(_prefix_match(pattern, s) for s in subs)


# ---- Auto Mode：只读命令 fast-path + 小模型分类器 ----

_classify_cache: dict[str, tuple[str, str]] = {}


def classify_command(command: str, cwd: str) -> tuple[str, str]:
    """Auto Mode 的 shell 命令判定：fast-path 直接放行，其余交给小模型（side query）。
    返回 (action, reason)：action ∈ {"allow", "deny", "confirm"}。失败降级为 confirm。"""
    if re.search(r"\.env\b|\.pem$|\.key$|id_rsa|credentials|secret", command, re.IGNORECASE):
        return "deny", "读取敏感文件（.env / 密钥 / credentials）"
    if SHELL_READONLY.search(command):
        return "allow", "只读命令"
    if command in _classify_cache:
        return _classify_cache[command]
    from . import provider as model
    from .message import HumanMessage

    prompt = (
        "You are a permission classifier for a coding agent. Decide whether this shell command "
        "is safe to run without asking the user. Reply with JSON only: "
        '{"action": "allow"|"deny"|"confirm", "reason": "one short reason"}.\n'
        "- allow: clearly side-effect-free or routine dev workflow (tests, builds, reads)\n"
        "- confirm: has side effects but is normal work (installing deps, writing files, commits)\n"
        "- deny: dangerous, destructive, irreversible, or reads secrets (.env, keys)\n\n"
        f"Working directory: {cwd}\nCommand: {command}"
    )
    try:
        ai = model.chat([HumanMessage(prompt)], max_tokens=100)
        text = ai.text.strip()
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start : end + 1])
        action = data.get("action", "confirm")
        if action not in ("allow", "deny", "confirm"):
            action = "confirm"
        verdict = (action, data.get("reason", ""))
    except Exception:
        verdict = ("confirm", "分类器不可用，转人工确认")
    _classify_cache[command] = verdict
    return verdict


def add_allow_rule(cwd: str, tc: dict[str, Any]) -> list[str]:
    """批准"此类都允许"时调用：复合命令按子命令拆分，跳过只读的，
    其余泛化成「首个词 + *」（敏感动词两个词）存项目级 allow。返回新存入的规则。"""
    name = tc["name"]
    rules: list[str] = []
    if name == "run_shell":
        for sub in _subcommands(str(tc["args"].get("command", ""))):
            if not sub or _is_readonly(sub):
                continue  # 只读子命令本来就不弹窗，不需要规则
            tokens = sub.split()
            n = 2 if tokens[0] in _SENSITIVE_VERBS and len(tokens) >= 2 else 1
            rules.append(f"run_shell({' '.join(tokens[:n])} *)")
    else:
        target = tc["args"].get("file_path") or ""
        rules.append(f"{name}({target})")

    path = os.path.join(cwd, ".mindagent", "settings.json")
    settings = _load_settings(path)
    allow = settings.setdefault("permissions", {}).setdefault("allow", [])
    added = []
    for rule in rules:
        if rule not in allow:
            allow.append(rule)
            added.append(rule)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    return added


def check_permission(
    tool_name: str,
    args: dict[str, Any],
    *,
    mode: str = "default",
    cwd: str,
    plan_file: str | None = None,
) -> tuple[str, str]:
    """返回 (action, message)：action ∈ {"allow", "deny", "confirm"}。"""
    rules = _rules(cwd)
    for rule in rules["deny"]:
        if _rule_hits(rule, tool_name, args):
            return "deny", f"Denied by permission rule: {rule}"

    if mode == "plan":
        if tool_name in EDIT_TOOLS:
            target = args.get("file_path") or args.get("path") or ""
            if plan_file and os.path.abspath(target) == os.path.abspath(plan_file):
                return "allow", ""
            return "deny", "Plan mode: only the plan file may be written"
        if tool_name == "run_shell":
            return "deny", "Plan mode: shell commands are blocked"
        return "allow", ""

    if mode == "bypassPermissions":
        return "allow", ""

    for rule in rules["allow"]:
        if _rule_allows(rule, tool_name, args):
            return "allow", ""

    if tool_name in READ_TOOLS:
        return "allow", ""
    if mode == "acceptEdits" and tool_name in EDIT_TOOLS:
        return "allow", ""

    if tool_name == "run_shell":
        command = str(args.get("command", ""))
        # 只读 fast-path（所有模式通用）：整串都是只读子命令 → 直接放行
        subs = _subcommands(command)
        if subs and all(_is_readonly(s) for s in subs):
            return "allow", ""
        if mode == "auto":
            action, reason = classify_command(command, cwd)
            if action == "deny":
                return "deny", f"Auto Mode 拒绝：{reason or command}"
            if action == "allow":
                return "allow", ""
            return "confirm", f"{command}（{reason}）" if reason else command
        if any(p.search(command) for p in DANGEROUS_PATTERNS):
            if mode == "dontAsk":
                return "deny", f"Auto-denied (dontAsk mode): {command}"
            return "confirm", f"运行危险命令：{command}"
    elif tool_name in EDIT_TOOLS:
        target = args.get("file_path", "")
        if not os.path.exists(target):
            if mode == "dontAsk":
                return "deny", f"Auto-denied (dontAsk mode): 新建文件 {target}"
            return "confirm", f"新建文件：{target}"

    return "allow", ""
