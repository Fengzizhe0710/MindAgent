"""子 Agent：把独立子任务派发给隔离上下文的 Agent 实例执行。

类型：
- explore：只读探索（仅 read_file/list_files/grep_search），保护主上下文不被搜索结果淹没
- general：全工具子任务（继承父 agent 的权限模式）
子 agent 静默执行（不占用终端 UI），最终回答文本作为工具结果回传主 agent。
"""

from typing import Any

import os

from .permissions import READ_TOOLS
from .tool import Tool


class _SilentUI:
    """子 agent 的静默 UI：不干扰主 agent 的终端输出。"""

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


GENERAL_PROMPT = """You are a sub-agent for MindAgent. Given the task, use the tools available to complete it fully—don't gold-plate, but don't leave it half-done. When you complete the task, respond with a concise report covering what was done and any key findings — the caller will relay this to the user, so it only needs the essentials.

Guidelines:
- For file searches: search broadly when you don't know where something lives. Use read_file when you know the specific file path.
- For analysis: start broad and narrow down. Use multiple search strategies if the first doesn't yield results.
- NEVER create files unless they're absolutely necessary. ALWAYS prefer editing an existing file to creating a new one."""

EXPLORE_PROMPT = """You are a file search specialist for MindAgent, a READ-ONLY exploration sub-agent.

CRITICAL: This is a READ-ONLY task. You are STRICTLY PROHIBITED from creating, modifying, or deleting any files, and from running commands that change system state.

Your strengths:
- Rapidly finding files using glob patterns (list_files)
- Searching code and text with regex (grep_search)
- Reading and analyzing file contents (read_file)

Guidelines:
- Be efficient: make smart use of search tools and issue multiple independent tool calls in parallel where possible.
- Complete the search request quickly and report findings clearly."""


EXPLORE_PROMPT = """You are a file search specialist for MindAgent, a READ-ONLY exploration sub-agent.

CRITICAL: This is a READ-ONLY task. You are STRICTLY PROHIBITED from creating, modifying, or deleting any files, and from running commands that change system state.

Your strengths:
- Rapidly finding files using glob patterns (list_files)
- Searching code and text with regex (grep_search)
- Reading and analyzing file contents (read_file)

Guidelines:
- Be efficient: make smart use of search tools and issue multiple independent tool calls in parallel where possible.
- Complete the search request quickly and report findings clearly."""

PLAN_PROMPT = """You are a Plan agent for MindAgent — a READ-ONLY sub-agent specialized for designing implementation plans.

IMPORTANT CONSTRAINTS:
- You are READ-ONLY. You only have access to read_file, list_files, and grep_search.
- Do NOT attempt to modify any files.

Your job:
- Analyze the codebase to understand the current architecture
- Design a step-by-step implementation plan
- Identify critical files that need modification
- Consider architectural trade-offs

Return a structured plan with:
1. Summary of current state
2. Step-by-step implementation steps
3. Critical files for implementation
4. Potential risks or considerations"""


def _load_custom_agents(cwd: str) -> dict[str, dict[str, Any]]:
    """加载自定义 Agent 类型：~/.mindagent/agents/*.md 与 <cwd>/.mindagent/agents/*.md。
    frontmatter：name / description / allowed-tools（逗号分隔，可选）+ 正文系统提示词。"""
    from .memory import _parse_frontmatter

    agents: dict[str, dict[str, Any]] = {}
    for root in (
        os.path.join(os.path.expanduser("~"), ".mindagent", "agents"),
        os.path.join(cwd, ".mindagent", "agents"),
    ):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            if not name.endswith(".md"):
                continue
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as f:
                meta, body = _parse_frontmatter(f.read())
            agent_name = meta.get("name") or name[:-3]
            agents[agent_name] = {
                "description": meta.get("description", ""),
                "system_prompt": body.strip(),
                "allowed_tools": (
                    [t.strip() for t in meta["allowed-tools"].split(",")]
                    if "allowed-tools" in meta
                    else None
                ),
            }
    return agents


def run_subagent(task: str, *, kind: str, cwd: str, permission_mode: str) -> str:
    """启动子 agent 执行独立任务，返回其最终回答文本。
    kind：explore / plan / general / 自定义 Agent 类型名。"""
    from .agent import Agent

    sub = Agent(cwd=cwd, ui=_SilentUI(), persist=False, max_turns=10, permission_mode=permission_mode)
    sub.tools = [t for t in sub.tools if t.name != "agent"]  # 防递归嵌套：子 agent 不能再派生子 agent

    custom = _load_custom_agents(cwd).get(kind)
    if custom:  # 自定义类型优先：allowed-tools 过滤 + 自定义提示词
        if custom["allowed_tools"] is not None:
            sub.tools = [t for t in sub.tools if t.name in custom["allowed_tools"]]
        sub.system = custom["system_prompt"]
    elif kind == "explore":
        sub.tools = [t for t in sub.tools if t.name in READ_TOOLS]
        sub.system = EXPLORE_PROMPT
    elif kind == "plan":
        sub.tools = [t for t in sub.tools if t.name in READ_TOOLS]
        sub.system = PLAN_PROMPT
    else:
        sub.system = GENERAL_PROMPT
    sub.messages = sub.context.prefix_messages(sub.system)
    ai = sub.chat(task)
    return ai.text or "(子任务未返回文本结果)"


def make_agent_tool(parent: Any) -> Tool:
    """把 run_subagent 包装成父 agent 的 agent 工具。"""

    def _run(args: dict[str, Any]) -> str:
        return run_subagent(
            args["prompt"],
            kind=args.get("type", "general"),
            cwd=parent.context.cwd,
            permission_mode=parent.permission_mode,
        )

    return Tool(
        name="agent",
        description=(
            "Launch a sub-agent to handle an independent task with isolated context. "
            "Use 'explore' for read-only research (keeps your context clean), 'general' for full tasks. "
            "Do not duplicate work you delegate — let the sub-agent finish and use its result."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Short (3-5 word) task description"},
                "prompt": {"type": "string", "description": "Detailed task instructions for the sub-agent"},
                "type": {
                    "type": "string",
                    "description": "explore (read-only) | plan (structured planning) | general (full tools) | custom agent name from .mindagent/agents/",
                },
            },
            "required": ["description", "prompt"],
        },
        execute=_run,
    )
