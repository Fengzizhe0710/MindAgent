"""基础执行循环（ablation baseline）：极简 ReAct，不含任何 harness 增强。

仅用于消融评测与教学对照：模型调用 → 工具执行 → 结果回喂，直到最终回答。
不含记忆/技能/子 Agent/计划模式/上下文压缩/权限系统/会话持久化，
工具只有 read_file / write_file / list_files / run_shell 四个。

用法：python -m src.basic_agent "任务描述"（在评测沙箱内使用，无权限确认）。
"""

import json
import os
import sys
import time

from . import provider as model
from .message import AIMessage, HumanMessage, SystemMessage, ToolMessage
from .tool import TOOLS

BASIC_TOOLS = {"read_file", "write_file", "list_files", "run_shell"}
TOOL_RESULT_CAP = 50_000  # 唯一保护措施：硬截断，无落盘、无动态预算

SYSTEM_PROMPT = """You are a coding agent working in a local repository. Solve the user's task using the tools available to you.

- Inspect the repository before making changes.
- Make the smallest change that solves the task.
- Run relevant tests to verify your change when possible.
- When finished, give a brief summary of what you changed."""


class BasicAgent:
    """最小 ReAct 循环：消息列表 + 四个工具 + 串行执行，无其他机制。"""

    def __init__(self, *, max_steps: int = 100, timeout: float = 3300.0, cwd: str | None = None):
        self.tools = [t for t in TOOLS if t.name in BASIC_TOOLS]
        self.max_steps = max_steps
        self.timeout = timeout
        self.cwd = cwd or os.getcwd()
        self.steps = 0
        self.total_in = 0
        self.total_out = 0
        self.total_cache_read = 0
        self.stop_reason = "completed"

    def run(self, task: str) -> AIMessage:
        started = time.time()
        messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(task)]
        schemas = [t.schema() for t in self.tools]
        ai = AIMessage()
        while self.steps < self.max_steps:
            if time.time() - started > self.timeout:
                self.stop_reason = "timeout"
                break
            self.steps += 1
            ai = model.chat(messages, tools=schemas)
            self._accumulate(ai)
            messages.append(ai)
            if not ai.tool_calls and not ai.invalid_tool_calls:
                break
            for bad in ai.invalid_tool_calls:
                messages.append(
                    ToolMessage(
                        content=f"Invalid tool call arguments: {bad.get('error', 'JSON parse error')}. Please fix and retry.",
                        tool_call_id=bad.get("id", ""),
                        name=bad.get("name"),
                        status="error",
                    )
                )
            for tc in ai.tool_calls:
                print(f"step {self.steps} | {tc['name']} {_brief(tc['args'])}", flush=True)
                messages.append(self._execute(tc))
        else:
            self.stop_reason = "max_steps"
        return ai

    def _execute(self, tc: dict) -> ToolMessage:
        tool = next((t for t in self.tools if t.name == tc["name"]), None)
        try:
            if tool is None:
                raise ValueError(f"Unknown tool: {tc['name']}")
            args = dict(tc["args"])
            if tc["name"] == "run_shell":
                args["_cwd"] = self.cwd
            result = tool.execute(args)
            content, artifact = result if isinstance(result, tuple) else (result, None)
            if len(content) > TOOL_RESULT_CAP:
                content = content[:TOOL_RESULT_CAP] + "\n[... truncated ...]"
            return ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"], artifact=artifact)
        except Exception as e:
            return ToolMessage(
                content=f"{type(e).__name__}: {e}",
                tool_call_id=tc["id"],
                name=tc["name"],
                status="error",
            )

    def _accumulate(self, ai: AIMessage) -> None:
        usage = ai.usage_metadata
        if not usage:
            return
        self.total_in += usage["input_tokens"]
        self.total_out += usage["output_tokens"]
        self.total_cache_read += (usage.get("input_token_details") or {}).get("cache_read", 0)

    def stats(self) -> dict:
        return {
            "steps": self.steps,
            "input_tokens": self.total_in,
            "output_tokens": self.total_out,
            "cache_read_tokens": self.total_cache_read,
            "stop_reason": self.stop_reason,
        }


def _brief(args: dict) -> str:
    for key in ("file_path", "command", "pattern"):
        if key in args:
            text = str(args[key]).replace("\n", " ")
            return text[:80] + ("..." if len(text) > 80 else "")
    return str(args)[:80]


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
    agent = BasicAgent(
        max_steps=int(os.environ.get("MIND_BASIC_MAX_STEPS", "100")),
        timeout=float(os.environ.get("MIND_BASIC_TIMEOUT", "3300")),
    )
    started = time.time()
    ai = agent.run(task)
    print(ai.text, flush=True)
    stats = {**agent.stats(), "wall_seconds": round(time.time() - started, 1)}
    print("BASIC_AGENT_STATS=" + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
