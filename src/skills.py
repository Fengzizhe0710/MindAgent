"""MindAgent 技能系统

加载：~/.mindagent/skills 与 <cwd>/.mindagent/skills（项目级覆盖同名技能）。
格式：frontmatter（name/description）+ 正文提示词，$ARGUMENTS 占位符替换。
调用：/name [args] —— 渲染后作为用户消息走正常 chat；/skills 列出全部。
"""

import os
from dataclasses import dataclass
from typing import Any

from .memory import _parse_frontmatter
from .tool import Tool


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: str
    when_to_use: str = ""
    allowed_tools: list[str] | None = None
    context: str = "inline"  # inline（注入主对话）或 fork（子 Agent 执行）
    skill_dir: str = ""


def _skill_dirs(cwd: str) -> list[str]:
    return [
        os.path.join(os.path.expanduser("~"), ".mindagent", "skills"),
        os.path.join(cwd, ".mindagent", "skills"),
    ]


def list_skills(cwd: str) -> list[Skill]:
    skills: dict[str, Skill] = {}
    for root in _skill_dirs(cwd):
        if not os.path.isdir(root):
            continue
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name, "SKILL.md")
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                meta, body = _parse_frontmatter(f.read())
            skill_name = meta.get("name", name)
            skills[skill_name] = Skill(
                name=skill_name,
                description=meta.get("description", ""),
                body=body.strip(),
                path=path,
                when_to_use=meta.get("when_to_use") or meta.get("when-to-use", ""),
                allowed_tools=(
                    [t.strip() for t in meta["allowed-tools"].split(",")]
                    if "allowed-tools" in meta
                    else None
                ),
                context="fork" if meta.get("context") == "fork" else "inline",
                skill_dir=os.path.dirname(path),
            )
    return list(skills.values())


def get_skill(cwd: str, name: str) -> Skill | None:
    for skill in list_skills(cwd):
        if skill.name == name:
            return skill
    return None


def render(skill: Skill, args: str) -> str:
    """渲染技能提示词：$ARGUMENTS/${ARGUMENTS} 替换，${MIND_SKILL_DIR} 指向技能目录。"""
    import re

    prompt = re.sub(r"\$ARGUMENTS|\$\{ARGUMENTS\}", args, skill.body)
    prompt = prompt.replace("${MIND_SKILL_DIR}", skill.skill_dir)
    return prompt


def make_skill_tool(parent: Any) -> Tool:
    """把技能调用包装成 skill 工具，供模型自主使用（inline 返回提示词，fork 派生子 Agent）。"""

    def _run(args: dict[str, Any]) -> str:
        skill = get_skill(parent.context.cwd, args["skill_name"])
        if skill is None:
            return f"Unknown skill: {args['skill_name']}"
        prompt = render(skill, args.get("args", ""))
        if skill.allowed_tools is not None:  # allowed-tools 强制：本轮限制工具集
            parent.tools = [t for t in parent.tools if t.name in skill.allowed_tools]
        if skill.context == "fork":
            from .subagent import run_subagent

            return run_subagent(
                prompt,
                kind="general",
                cwd=parent.context.cwd,
                permission_mode=parent.permission_mode,
            )
        return prompt

    return Tool(
        name="skill",
        description="Invoke a registered skill by name. Returns the skill's resolved prompt to follow.",
        input_schema={
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The name of the skill to invoke"},
                "args": {"type": "string", "description": "Optional arguments to pass to the skill"},
            },
            "required": ["skill_name"],
        },
        execute=_run,
    )


def build_skill_descriptions(cwd: str) -> str:
    """生成注入 system prompt 的技能清单（含 when_to_use），供模型自主调用。"""
    entries = list_skills(cwd)
    if not entries:
        return ""
    lines = ["# Available Skills", ""]
    for s in entries:
        lines.append(f"- **{s.name}**: {s.description}")
        if s.when_to_use:
            lines.append(f"  When to use: {s.when_to_use}")
    lines.append("")
    lines.append("To invoke a skill, use the `skill` tool with the skill name and optional arguments.")
    return "\n".join(lines)
