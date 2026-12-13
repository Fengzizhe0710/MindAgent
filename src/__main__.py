"""MindAgent 命令行入口。

用法：
    mindagent                        # 进入交互式 REPL
    mindagent "先帮我看看项目结构"   # 进入 REPL 并立即执行该任务
    mindagent -p "1+1 等于几"        # 一次性问答，打印回答后退出
    mindagent --model deepseek-flash --system-prompt "你是翻译官" -p "你好"
"""

import argparse
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mindagent",
        description="MindAgent — 从零手写的 coding agent",
    )
    p.add_argument("task", nargs="*", help="任务内容（不给则进入 REPL）")
    p.add_argument("-p", "--print", dest="print_mode", action="store_true",
                   help="一次性问答：打印回答后退出，不进入 REPL")
    p.add_argument("--model", help="模型名（覆盖 MIND_MODEL）")
    p.add_argument("--base-url", help="OpenAI 兼容端点（覆盖 OPENAI_BASE_URL）")
    p.add_argument("--api-key", help="API key（覆盖 OPENAI_API_KEY）")
    p.add_argument("--system-prompt", help="完全替换默认系统提示词")
    p.add_argument("--append-system-prompt", help="在默认系统提示词之后追加内容")
    p.add_argument("--no-stream", action="store_true", help="关闭流式输出")
    p.add_argument("--bypassPermissions", action="store_true", help="跳过所有权限确认（deny 规则仍生效）")
    p.add_argument("--dont-ask", action="store_true", help="CI 模式：需要确认的操作自动拒绝")
    p.add_argument("--auto", action="store_true", help="Auto Mode：shell 命令由分类器自动判定权限")
    p.add_argument("--accept-edits", action="store_true", help="写文件操作放行，其余确认规则不变")
    p.add_argument("--plan", action="store_true", help="计划模式：只读探索 + 写计划文件，/approve 批准执行")
    p.add_argument("--max-turns", type=int, default=None,
                   help="单次任务轮次预算（默认不限，达到后停止本轮可继续）")
    p.add_argument("--turn-timeout", type=float, default=None,
                   help="单次任务墙钟上限（秒，默认不限）")
    p.add_argument("--token-budget", type=int, default=None,
                   help="单次任务累计输入 token 上限（默认不限）")
    p.add_argument("--compact-threshold", type=int, default=None,
                   help="自动压缩阈值（input tokens，默认为有效窗口的 90%%）")
    p.add_argument("--resume", nargs="?", const=True, default=False, metavar="SESSION_ID",
                   help="恢复会话：不带值时列出本项目会话供选择，带值时直接恢复")
    p.add_argument("--continue", dest="continue_", action="store_true",
                   help="恢复本项目最近一次会话")
    p.add_argument("--delete", nargs="?", const=True, default=False, metavar="SESSION_ID",
                   help="删除会话：不带值时列出本项目会话供选择，带值时直接删除")
    p.add_argument("--version", action="version", version="mindagent 0.1.0")
    return p


def main() -> None:
    args = build_parser().parse_args()

    from . import config

    # CLI 覆盖注册为最高优先级；config 惰性求值，不再要求"import src 之前写环境变量"
    config.init(MODEL=args.model, BASE_URL=args.base_url, API_KEY=args.api_key)

    from .agent import Agent
    from .prompt import build_system
    from .ui import RichUI, repl

    if args.delete:
        from . import session as sess

        session_id = args.delete
        if session_id is True:  # 不带 id：交互选择 + 确认，可连续删除
            while True:
                sessions = [s for s in sess.list_sessions(os.getcwd()) if s.get("turns", 0) > 0]
                if not sessions:
                    print("没有更多可删除的会话")
                    return
                session_id = _pick_session(sessions, action="删除")
                if not session_id:
                    return
                if session_id == "__all__":  # 全删：二次确认后批量删除（锁定的跳过）
                    if input(f"确认删除全部 {len(sessions)} 个会话？此操作不可恢复 [y/N] ").strip().lower() != "y":
                        continue
                    deleted = sum(
                        1 for s in sessions if sess.delete_session(os.getcwd(), s["id"])
                    )
                    print(f"已删除全部 {deleted} 个会话")
                    return
                if input(f"确认删除会话 {session_id}？此操作不可恢复 [y/N] ").strip().lower() != "y":
                    continue  # 未确认则回到选择器，可改选其他或 q 退出
                ok = sess.delete_session(os.getcwd(), session_id)
                print(f"已删除会话 {session_id}" if ok else f"删除失败：会话 {session_id} 不存在或正在使用中")
            return
        ok = sess.delete_session(os.getcwd(), session_id)
        print(f"已删除会话 {session_id}" if ok else f"删除失败：会话 {session_id} 不存在或正在使用中")
        return

    system = None
    if args.system_prompt:
        system = args.system_prompt
    elif args.append_system_prompt:
        system = build_system() + "\n\n" + args.append_system_prompt

    agent = None
    if args.resume or args.continue_:
        agent = _restore_agent(args, use_stream=not args.no_stream)
    if agent is None:
        agent = Agent(
            use_stream=not args.no_stream,
            max_turns=args.max_turns or config.MAX_TURNS,
            compact_threshold=args.compact_threshold,
            turn_timeout=args.turn_timeout,
            token_budget=args.token_budget,
            system=system,
            ui=RichUI(),
            session_mode="print" if args.print_mode else "repl",
            permission_mode=(
                "plan" if args.plan
                else "bypassPermissions" if args.bypassPermissions
                else "acceptEdits" if args.accept_edits
                else "dontAsk" if args.dont_ask
                else "auto" if args.auto
                else "default"
            ),
        )
    task = " ".join(args.task).strip()

    if args.print_mode:
        if not task:
            print("错误：-p/--print 需要任务内容", file=sys.stderr)
            sys.exit(1)
        from .provider import ProviderError
        from .ui import error_hint

        try:
            agent.chat(task)
        except ProviderError as e:
            print(f"错误：{error_hint(e)}", file=sys.stderr)
            sys.exit(1)
        return

    repl(agent=agent, initial=task or None)


def _restore_agent(args: argparse.Namespace, *, use_stream: bool):
    from . import session as sess

    cwd = os.getcwd()
    session_id = None
    if args.continue_:
        session_id = sess.latest_session_id(cwd)
        if not session_id:
            print("本项目没有可恢复的会话，开始新会话")
    elif args.resume is True:
        sessions = [s for s in sess.list_sessions(cwd) if s.get("turns", 0) > 0]  # 空会话不进选择器
        if not sessions:
            print("本项目没有历史会话，开始新会话")
        else:
            session_id = _pick_session(sessions)
    else:
        session_id = args.resume

    if not session_id:
        return None
    if sess.is_locked(cwd, session_id):
        print(f"会话 {session_id} 正在另一个进程中使用，无法恢复")
        return None
    data = sess.load_session(cwd, session_id)
    if not data:
        print(f"找不到会话 {session_id}，开始新会话")
        return None
    if data.get("version", 1) != sess.SNAPSHOT_VERSION:
        print(f"会话 {session_id} 的格式版本（{data.get('version')}）与当前（{sess.SNAPSHOT_VERSION}）不兼容，开始新会话")
        return None
    from . import config
    from .agent import Agent
    from .ui import RichUI

    current_model = config.MODEL
    if data.get("model") and data["model"] != current_model:
        print(f"注意：该会话当时使用模型 {data['model']}，当前为 {current_model}")
    agent = Agent.restore(data, use_stream=use_stream, ui=RichUI())
    print(f"已恢复会话 {agent.session_id}（{len(agent.messages)} 条消息，{agent.turns} 轮）")
    return agent


def _pick_session(sessions: list[dict], *, action: str = "恢复") -> str | None:
    print("本项目的历史会话：")
    for i, s in enumerate(sessions, 1):
        tag = "[print] " if s.get("mode") == "print" else ""
        print(f"  {i}. [{s.get('updated_at', '?')}] {s.get('turns', 0)} 轮 · {tag}{_first_user_text(s)}")
    suffix = "开始新会话" if action == "恢复" else "退出"
    extra = "a 全删，" if action == "删除" else ""
    choice = input(f"输入序号{action}（{extra}q 或直接回车{suffix}）: ").strip().lower()
    if action == "删除" and choice == "a":
        return "__all__"
    if choice in ("", "q"):
        return None
    try:
        return sessions[int(choice) - 1]["id"]
    except (ValueError, IndexError):
        print("无效序号")
        return None


def _first_user_text(data: dict) -> str:
    for m in data.get("messages", []):
        if m.get("type") != "human":
            continue
        if (m.get("metadata") or {}).get("source") in ("context", "compact", "agent_md", "memory"):
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        return content[:40] or "(无文本)"
    return "(无用户消息)"


if __name__ == "__main__":
    main()
