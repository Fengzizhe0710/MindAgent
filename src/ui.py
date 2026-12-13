"""MindAgent 交互式命令行（rich 版）：启动页、流式渲染、斜杠命令。

RichUI 实现 agent 的 UI 钩子（src/agent.py 的 Agent 通过 ui= 注入），替换原 cli.py。

用法：
    .venv/bin/python -m src.ui       # 进入交互模式
    .venv/bin/python main.py          # 不带任务时也会进入这里
"""

import os
import threading
import time

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import config
from .agent import Agent
from .message import HumanMessage, SystemMessage
from .provider import ProviderError


class RichUI:
    """agent 的 rich 显示层：实现 agent 的 UI 钩子。"""

    _SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        self._spin_thread: threading.Thread | None = None
        self._spin_stop: threading.Event | None = None

    # ---- 模型调用 ----

    def model_start(self) -> None:
        if self._spin_thread is not None:
            return
        self._spin_stop = threading.Event()

        def _run() -> None:
            i = 0
            while not self._spin_stop.is_set():
                frame = self._SPINNER_FRAMES[i % len(self._SPINNER_FRAMES)]
                self.console.file.write(f"\r  {frame} 思考中…")
                self.console.file.flush()
                i += 1
                time.sleep(0.1)

        self._spin_thread = threading.Thread(target=_run, daemon=True)
        self._spin_thread.start()

    def model_end(self) -> None:
        if self._spin_thread is not None:
            self._spin_stop.set()
            self._spin_thread.join(timeout=1)
            self._spin_thread = None
            self.console.file.write("\r\033[K")  # 清掉 spinner 行
            self.console.file.flush()

    def ai_text(self, text: str) -> None:
        self.console.print(Markdown(text))

    def text_chunk(self, text: str) -> None:
        self.model_end()  # 第一个文本 chunk 到达就停掉 spinner，否则 Live 刷新会冲掉已打印内容
        self.console.print(text, end="", markup=False, highlight=False)

    def text_done(self) -> None:
        self.console.print()

    # ---- 工具调用 ----

    def tool_use(self, name: str, brief: str) -> None:
        self.console.print(f"⚙ [bold yellow]{escape(name)}[/bold yellow][dim]({escape(brief)})[/dim]")

    def tool_result(self, preview: str, is_error: bool) -> None:
        style = "bold red" if is_error else "dim"
        self.console.print(f"  ⎿ [{style}]{escape(preview)}[/{style}]")

    def invalid_tool_call(self, name: str, error: str) -> None:
        self.console.print(f"[bold yellow]⚠ 工具调用参数错误 {escape(name)}：{escape(error)}[/bold yellow]")

    def info(self, message: str) -> None:
        self.console.print(f"[dim]{escape(message)}[/dim]")

    def plan_approval(self, plan_content: str) -> dict[str, str | None]:
        """计划批准交互：展示计划与四个选项，返回 {"choice": ..., "feedback": ...}。
        choice ∈ {"clear-and-execute", "execute", "manual-execute", "keep-planning"}。"""
        self.console.print("[cyan]━━━ Plan for Approval ━━━[/cyan]")
        lines = plan_content.split("\n")
        for line in lines[:60]:
            self.console.print(f"  {escape(line)}")
        if len(lines) > 60:
            self.console.print(f"[dim]  ... ({len(lines) - 60} more lines)[/dim]")
        self.console.print("[cyan]━━━━━━━━━━━━━━━━━━━━━━━━[/cyan]")
        self.console.print("  [yellow]选择执行方式：[/yellow]")
        self.console.print("    1) 清空上下文执行（自动接受编辑）")
        self.console.print("    2) 保留上下文执行（自动接受编辑）")
        self.console.print("    3) 保留上下文，逐条确认编辑")
        self.console.print("    4) 不批准，继续规划（附修改意见）")
        try:
            choice = self.console.input("输入序号 [1/2/3/4]：").strip()
        except (EOFError, KeyboardInterrupt):
            choice = "4"
        if choice == "1":
            return {"choice": "clear-and-execute", "feedback": None}
        if choice == "2":
            return {"choice": "execute", "feedback": None}
        if choice == "3":
            return {"choice": "manual-execute", "feedback": None}
        feedback = self.console.input("修改意见：").strip()
        return {"choice": "keep-planning", "feedback": feedback or "请修订计划"}

    def show_diff(self, diff: str) -> None:
        """写前 unified diff 预览：删行红、增行绿、块头青色、上下文暗色。"""
        self.console.print("[cyan]━━━ 写入前预览（unified diff）━━━[/cyan]")
        for line in diff.splitlines():
            if line.startswith("+++") or line.startswith("---"):
                self.console.print(f"[dim]{escape(line)}[/dim]")
            elif line.startswith("+"):
                self.console.print(f"[green]{escape(line)}[/green]")
            elif line.startswith("-"):
                self.console.print(f"[red]{escape(line)}[/red]")
            elif line.startswith("@@"):
                self.console.print(f"[cyan]{escape(line)}[/cyan]")
            else:
                self.console.print(f"[dim]{escape(line)}[/dim]")
        self.console.print("[cyan]━━━━━━━━━━━━━━━━━━━━[/cyan]")

    def confirm(self, message: str) -> str:
        """危险操作确认。返回：
        y 允许一次 / a 此类都允许（写 allow 规则）/ n 拒绝 /
        "reject: <反馈>"（拒绝并要求模型按反馈重做）。默认拒绝。"""
        self.console.print(f"[bold yellow]⚠ 需要确认：{escape(message)}[/bold yellow]")
        self.console.print("[dim]y = 允许一次 · n = 拒绝 · a = 此类命令都允许 · r = 拒绝并给反馈[/dim]")
        try:
            answer = self.console.input("允许执行吗？[y/N/a/r] ").strip()
        except (EOFError, KeyboardInterrupt):
            return "n"
        option = answer.lower()
        if option in ("y", "a"):
            return option
        if option in ("r", "reject"):
            feedback = self.console.input("反馈给模型：").strip() or "请重新考虑该操作"
            return f"reject: {feedback}"
        if option.startswith("reject:") or option.startswith("r:"):
            feedback = answer.split(":", 1)[1].strip() or "请重新考虑该操作"
            return f"reject: {feedback}"
        return "n"


# ---- 启动页与命令 ----


def print_banner(console: Console, agent: Agent | None = None) -> None:
    body = Text()
    body.append("✻ 欢迎使用 MindAgent！\n\n", style="bold cyan")
    body.append("输入任务开始对话，/help 查看可用命令\n\n")
    body.append(f"model: {config.MODEL}\n", style="dim")
    if agent is not None:
        body.append(f"权限模式: {agent.permission_mode}（/mode 切换）\n", style="dim")
    body.append(f"cwd: {os.getcwd()}", style="dim")
    if not config.API_KEY:
        body.append("\n\n⚠ 未检测到 OPENAI_API_KEY，对话前请先写入 .env", style="yellow")
    console.print(Panel(body, border_style="cyan", padding=(1, 2)))


def print_help(console: Console) -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    for cmd, desc in [
        ("/help", "显示本帮助"),
        ("/status", "模型、目录、流式、轮数、压缩阈值"),
        ("/cost", "用量统计（输入/输出/缓存命中/推理输出）"),
        ("/clear", "清空对话历史"),
        ("/memory", "查看记忆（/memory delete N 删除第 N 条）"),
        ("/skills", "列出可用技能（/技能名 [参数] 调用）"),
        ("/rewind", "从某条用户消息分叉新会话（原会话保留）"),
        ("/bypassPermissions", "切换免确认模式（危险操作仍需 deny 规则）"),
        ("/mode", "查看/切换权限模式"),
        ("/compact", "手动压缩上下文（达到阈值会自动触发）"),
        ("/q /quit /exit", "退出（exit、quit 亦可）"),
    ]:
        table.add_row(f"[cyan]{cmd}[/cyan]", desc)
    console.print(table)


def print_status(console: Console, agent: Agent) -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    for key, value in [
        ("model", config.MODEL),
        ("cwd", os.getcwd()),
        ("会话", agent.session_id),
        ("权限模式", agent.permission_mode),
        ("stream", "on" if agent.use_stream else "off"),
        ("轮数", str(agent.turns)),
        ("历史消息", f"{len(agent.messages)} 条"),
        ("压缩阈值", f"{agent.context.threshold} input tokens"),
    ]:
        table.add_row(f"[dim]{key}[/dim]", value)
    console.print(table)


def print_cost(console: Console, agent: Agent) -> None:
    if agent.turns == 0 and agent.total_in == 0:
        console.print("[dim]还没有用量记录——先聊一句，再用 /cost 查看。[/dim]")
        return
    hit_rate = (
        f"{agent.total_cache_read / agent.total_in * 100:.1f}%" if agent.total_in else "-"
    )
    table = Table(
        title="用量统计",
        box=box.SIMPLE,
        show_header=False,
        padding=(0, 2),
    )
    for key, value in [
        ("输入 tokens", str(agent.total_in)),
        ("输出 tokens", str(agent.total_out)),
        ("缓存命中输入", f"{agent.total_cache_read}（命中率 {hit_rate}）"),
        ("缓存未命中输入", str(agent.total_in - agent.total_cache_read)),
        ("思考 tokens（reasoning）", str(agent.total_reasoning)),
        ("对话轮数", str(agent.turns)),
    ]:
        table.add_row(f"[dim]{key}[/dim]", value)
    console.print(table)
    if agent.total_reasoning:
        console.print("[dim]思考 tokens = 推理模型在正式回答前的内部推理消耗，已计入输出 tokens[/dim]")


def error_hint(e: ProviderError) -> str:
    """把归一化错误翻译成人话。"""
    if e.status == 401:
        return "认证失败（401）：请检查 OPENAI_API_KEY 与 OPENAI_BASE_URL 是否匹配"
    if e.status == 400:
        return f"请求错误（400）：{e}（检查模型名与参数）"
    if e.status == 429:
        return "限流（429）：自动重试后仍失败，请稍后再试"
    if e.status is not None and e.status >= 500:
        return f"服务器错误（{e.status}）：自动重试后仍失败，请稍后再试"
    if e.status is None:
        return f"网络错误：{e}（检查网络连接与 OPENAI_BASE_URL）"
    return f"API 错误（{e.status}）：{e}"


def _handle_command(cmd: str, agent: Agent, console: Console) -> bool:
    """处理斜杠命令。返回 True 继续 REPL，False 退出。"""
    if cmd in ("/q", "/quit", "/exit"):
        return False
    if cmd == "/help":
        print_help(console)
    elif cmd == "/status":
        print_status(console, agent)
    elif cmd == "/cost":
        print_cost(console, agent)
    elif cmd == "/clear":
        agent.clear()
        console.print("[dim]对话历史已清空[/dim]")
    elif cmd == "/rewind":
        _rewind(agent, console)
    elif cmd == "/approve":
        if agent.permission_mode == "plan":
            agent.set_permission_mode("default")
            console.print("[dim]已退出计划模式，开始执行。[/dim]")
        else:
            console.print("[dim]当前不在计划模式。[/dim]")
    elif cmd.startswith("/mode"):
        _handle_mode(cmd, agent, console)
    elif cmd == "/bypassPermissions":
        if agent.permission_mode == "bypassPermissions":
            agent.permission_mode = "default"
            console.print("[dim]已恢复默认：危险命令与新建文件需要确认。[/dim]")
        else:
            agent.permission_mode = "bypassPermissions"
            console.print("[yellow]已跳过权限确认（deny 规则仍生效）。[/yellow]")
    elif cmd == "/memory":
        _list_memories(agent, console)
    elif cmd.startswith("/memory delete "):
        _delete_memory(cmd, agent, console)
    elif cmd == "/compact":
        agent.compact()
    elif cmd == "/skills":
        _list_skills(agent, console)
    else:
        # 未命中内置命令则尝试作为技能调用：/name [args]
        from . import skills

        name = cmd.split()[0][1:]
        skill = skills.get_skill(agent.context.cwd, name)
        if skill is not None:
            original = agent.tools
            if skill.allowed_tools is not None:  # 用户调用也强制 allowed-tools（本轮有效）
                agent.tools = [t for t in agent.tools if t.name in skill.allowed_tools]
            try:
                _chat_with_summary(agent, console, skills.render(skill, cmd[len(name) + 1 :].strip()))
            finally:
                agent.tools = original
        else:
            console.print(f"[yellow]未知命令：{escape(cmd)}（/help 查看可用命令）[/yellow]")
    return True


def _rewind(agent: Agent, console: Console) -> None:
    """列出最近的用户消息，选一条分叉为新会话（含该消息，不含其后的回答）。"""
    candidates = [
        m for m in agent.messages
        if isinstance(m, HumanMessage) and (m.metadata or {}).get("source") not in ("context", "compact", "memory")
    ]
    recent = candidates[-5:]
    if not recent:
        console.print("[dim]还没有可回退的用户消息[/dim]")
        return
    console.print("[cyan]从哪条消息分叉？（原会话保留，新会话包含该消息及之前的历史）[/cyan]")
    for i, m in enumerate(recent, 1):
        console.print(f"  {i}. {escape(m.text[:50])}")
    choice = console.input("输入序号（直接回车取消）: ").strip()
    if not choice:
        return
    try:
        target = recent[int(choice) - 1]
    except (ValueError, IndexError):
        console.print("[yellow]无效序号[/yellow]")
        return
    at = (target.metadata or {}).get("event_uuid")
    if not at:
        console.print("[yellow]该消息尚未持久化，无法分叉[/yellow]")
        return
    agent.fork(at)
    console.print(f"[dim]已分叉到新会话 {agent.session_id}（{len(agent.messages)} 条消息），原会话已保留[/dim]")


def _chat_with_summary(agent: Agent, console: Console, text: str) -> None:
    """执行一轮对话，结束后打印一行耗时与本轮 token 增量。"""
    started = time.monotonic()
    before = (agent.total_in, agent.total_out)
    agent.chat(text)
    elapsed = time.monotonic() - started
    delta_in = agent.total_in - before[0]
    delta_out = agent.total_out - before[1]
    console.print(f"[dim]— {elapsed:.1f}s · {delta_in:,} in / {delta_out:,} out[/dim]")


def _list_memories(agent: Agent, console: Console) -> None:
    """列出本项目的记忆（编号供 /memory delete 使用）。"""
    from . import memory

    entries = memory.list_memories(agent.context.cwd)
    if not entries:
        console.print("[dim]还没有记忆。直接说「记住……」让我写入。[/dim]")
        return
    for i, m in enumerate(entries, 1):
        console.print(f"  {i}. [cyan]({m.type})[/cyan] [bold]{escape(m.name)}[/bold] [dim]{escape(m.description)}[/dim]")
        console.print(f"     [dim]{escape(m.content[:80])}[/dim]")


def _delete_memory(cmd: str, agent: Agent, console: Console) -> None:
    """/memory delete N：删除第 N 条记忆并重建索引。"""
    from . import memory

    entries = memory.list_memories(agent.context.cwd)
    try:
        target = entries[int(cmd.split()[-1]) - 1]
    except (ValueError, IndexError):
        console.print("[yellow]用法：/memory delete 序号（先用 /memory 查看编号）[/yellow]")
        return
    if memory.delete_memory(agent.context.cwd, target.filename):
        console.print(f"[dim]已删除记忆：{escape(target.name)}[/dim]")


def _list_skills(agent: Agent, console: Console) -> None:
    """列出全局与项目级技能。"""
    from . import skills

    entries = skills.list_skills(agent.context.cwd)
    if not entries:
        console.print("[dim]还没有技能。在 .mindagent/skills/<名称>/SKILL.md 中创建。[/dim]")
        return
    for s in entries:
        console.print(f"  [cyan]/{s.name}[/cyan]  [dim]{escape(s.description)}[/dim]")


def _handle_mode(cmd: str, agent: Agent, console: Console) -> None:
    """/mode 查看当前模式；/mode <名称> 切换。可选：default/acceptEdits/bypassPermissions/plan/dontAsk/auto。"""
    parts = cmd.split()
    if len(parts) == 1:
        console.print(f"[cyan]当前权限模式：{agent.permission_mode}[/cyan]")
        console.print("[dim]切换：/mode default | acceptEdits | bypassPermissions | plan | dontAsk | auto[/dim]")
        return
    agent.set_permission_mode(parts[1])


def repl(
    *,
    use_stream: bool = True,
    agent: Agent | None = None,
    initial: str | None = None,
) -> None:
    # prompt_toolkit 提供行编辑：彩色提示符、方向键、历史记录（readline 的兼容问题一并解决）
    from prompt_toolkit import prompt as pt_prompt
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory

    history = FileHistory(os.path.join(os.path.expanduser("~"), ".mindagent", "history"))

    console = Console()
    agent = agent or Agent(use_stream=use_stream, ui=RichUI(console))
    print_banner(console, agent)
    if initial:
        try:
            _chat_with_summary(agent, console, initial)
        except KeyboardInterrupt:
            console.print("\n[yellow]已中断当前任务[/yellow]")
        except ProviderError as e:
            console.print(f"[bold red]{error_hint(e)}[/bold red]")
        except SystemExit as e:
            console.print(f"[bold red]{e}[/bold red]")
            return
    while True:
        try:
            line = pt_prompt(HTML("<b><ansigreen>&gt; </ansigreen></b>"), history=history).strip()
        except EOFError:  # Ctrl+D
            break
        except KeyboardInterrupt:  # Ctrl+C 在输入时：不退出，提示用法
            console.print("[dim]（输入 /q 退出）[/dim]")
            continue

        if not line:
            continue
        if line in ("exit", "quit"):
            break
        if line.startswith("/"):
            if not _handle_command(line, agent, console):
                break
            continue

        try:
            _chat_with_summary(agent, console, line)
        except KeyboardInterrupt:  # Ctrl+C 在任务执行中：中断本轮，历史已回滚
            console.print("\n[yellow]已中断当前任务[/yellow]")
        except ProviderError as e:  # API 错误：干净提示，REPL 继续
            console.print(f"[bold red]{error_hint(e)}[/bold red]")
        except SystemExit as e:  # 缺 API key 等致命错误
            console.print(f"[bold red]{e}[/bold red]")
            break
    console.print("[dim]再见！[/dim]")
    _trim_history(history.filename)


def _trim_history(path: str, max_entries: int = 1000) -> None:
    """history 文件按条目截断（prompt_toolkit 每条以 # 开头，保留最近 max_entries 条）。"""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    entries: list[list[str]] = []
    for line in lines:
        if line.startswith("#"):
            entries.append([line])
        elif entries:
            entries[-1].append(line)
    if len(entries) > max_entries:
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(line for entry in entries[-max_entries:] for line in entry)


if __name__ == "__main__":
    repl()
