"""MindAgent 核心循环（ReAct 范式）：模型调用 → 工具执行 → 结果返回，直到最终回答。"""

import atexit
import os
import random
import time
from typing import Any

from . import config
from . import provider as model
from .context import ContextManager
from .message import AIMessage, BaseMessage, HumanMessage, ToolMessage
from .session import (
    acquire_lock,
    append_events,
    fork_session,
    load_session,
    new_event_id,
    new_session_id,
    prune_sessions,
    release_lock,
    session_exists,
)
from .prompt import COMPACT_PROMPT, build_system
from .tool import TOOLS, Tool

_PRUNED_THIS_PROCESS = False


def _make_exit_plan_tool(agent: Any) -> Tool:
    return Tool(
        name="exit_plan_mode",
        description="Exit plan mode after you have finished writing your plan to the plan file. The user will review and approve it before you proceed with implementation.",
        input_schema={"type": "object", "properties": {}},
        execute=agent._exit_plan_mode,
    )

_TOOL_SEARCH_SCHEMA = {
    "name": "tool_search",
    "description": "Search for available deferred tools by name or keyword. Returns full schema definitions for matching deferred tools so you can use them.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "Tool name or search keywords"}},
        "required": ["query"],
    },
}


def _prune_once(cwd: str, keep_id: str) -> None:
    """每个进程启动时自动清理一次旧会话（超龄/超量）。"""
    global _PRUNED_THIS_PROCESS
    if _PRUNED_THIS_PROCESS:
        return
    _PRUNED_THIS_PROCESS = True
    try:
        prune_sessions(cwd, keep_id=keep_id)
    except OSError:
        pass


class Agent:
    """多轮对话代理：持有消息历史、上下文管理器与累计用量，chat() 跑一轮 ReAct 循环。

    ui 是必填的显示层钩子（model_start/model_end/ai_text/text_chunk/text_done/
    tool_use/tool_result/invalid_tool_call/info），见 src/ui.py 的 RichUI。
    """

    def __init__(
        self,
        *,
        use_stream: bool = True,
        max_turns: int | None = None,
        system: str | None = None,
        cwd: str | None = None,
        compact_threshold: int | None = None,
        ui: Any,
        session_id: str | None = None,
        persist: bool = True,
        session_mode: str = "repl",
        permission_mode: str = "default",
        turn_timeout: float | None = None,
        token_budget: int | None = None,
    ):
        """组装 agent：上下文、提示词、消息前缀、用量统计、会话锁与持久化游标。

        启动只拿锁不落盘（首次 save 才建会话文件）；锁被占则降级为不保存模式。
        permission_mode：default / acceptEdits / bypassPermissions(--bypassPermissions) / plan。
        """
        self.permission_mode = permission_mode
        self.plan_file: str | None = None
        self.use_stream = use_stream
        self.max_turns = max_turns or config.MAX_TURNS or None  # None = 不限轮次（默认）
        self.turn_timeout = turn_timeout if turn_timeout is not None else config.TURN_TIMEOUT
        self.token_budget = token_budget if token_budget is not None else config.TOKEN_BUDGET
        from . import mcp, skills, subagent

        self.tools = TOOLS + [subagent.make_agent_tool(self), skills.make_skill_tool(self), _make_exit_plan_tool(self)] + mcp.load_mcp_tools(cwd or os.getcwd())
        self.tools = [t for t in self.tools if t.name not in config.DISABLED_TOOLS]
        self._activated: set[str] = set()  # tool_search 已激活的 deferred 工具
        self.context = ContextManager(cwd or os.getcwd(), threshold=compact_threshold)
        self.system = system or build_system(self.context.cwd)
        self._base_system = self.system  # 无计划模式附加内容的基准提示词（/approve 时还原）
        self.messages: list[BaseMessage] = self.context.prefix_messages(self.system)
        deferred_names = [t.name for t in self.tools if t.deferred]
        if deferred_names:
            self.system += (
                f"\n\n# Deferred Tools\nThe following deferred tools are available via tool_search: "
                f"{', '.join(deferred_names)}. Use tool_search to fetch their full schemas when needed."
            )
            self.messages = self.context.prefix_messages(self.system)
        self.ui = ui
        self.session_id = session_id or new_session_id()
        if permission_mode == "plan":
            from .prompt import PLAN_MODE_PROMPT

            plans_dir = os.path.join(config.SESSIONS_ROOT, "..", "plans")
            os.makedirs(plans_dir, exist_ok=True)
            self.plan_file = os.path.join(plans_dir, f"{self.session_id}.md")
            self.system += PLAN_MODE_PROMPT.format(plan_file=self.plan_file)
            self.messages = self.context.prefix_messages(self.system)
            self.ui.info(f"计划模式：只读探索 + 写计划文件（/approve 批准执行）")
        self.persist = persist
        self.session_mode = session_mode
        self._locked = False
        self._last_uuid: str | None = None
        self._persisted = 0  # 已写入日志的消息数（追加式持久化的游标）
        self._surfaced_memories: dict[str, float] = {}  # 本会话已注入的记忆（filename → mtime，去重用）
        self._surfaced_memory_bytes = 0  # 本会话累计注入的记忆字节数（60KB 会话预算）
        self.created_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.total_in = 0
        self.total_out = 0
        self.total_cache_read = 0
        self.total_reasoning = 0
        self.turns = 0
        if persist and acquire_lock(self.context.cwd, self.session_id):
            self._locked = True
            atexit.register(self._release_lock)
            # 会话文件延迟到首次 save() 才创建：启动但没聊的会话不落盘
        elif persist:
            self.persist = False
            self.ui.info(f"会话 {self.session_id} 正被另一个进程使用，本次对话不保存")
        _prune_once(self.context.cwd, self.session_id)

    def chat(self, user_input: str) -> AIMessage:
        """跑一轮 ReAct 循环。Ctrl+C 回滚本轮未完成的 messages，历史保持可继续。
        本轮的工具集在结束时还原（技能 allowed-tools 限制只在当轮生效）。"""
        original_tools = self.tools
        try:
            return self._chat_inner(user_input)
        finally:
            self.tools = original_tools

    def _chat_inner(self, user_input: str) -> AIMessage:
        from . import memory  # 延迟导入：与 prompt.py 的引用保持解耦

        if self._surfaced_memory_bytes >= 60_000:  # 会话预算用尽：不再召回
            entries = []
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    memory.select_relevant_memories, self.context.cwd, user_input, surfaced=self._surfaced_memories
                )
                try:
                    entries = future.result(timeout=15)  # 异步预取，超时按无结果处理
                except Exception:
                    entries = []
            if not entries:  # 主模型选择失败或为空 → 确定性召回降级
                entries = memory.recall_memory_entries(self.context.cwd, user_input, surfaced=self._surfaced_memories)
        if entries:
            text = memory.format_recall(entries)
            self.ui.info(f"已召回 {len(entries)} 条相关记忆")
            self.messages.append(HumanMessage(text, metadata={"source": "memory"}))
            self._surfaced_memory_bytes += len(text.encode("utf-8"))
            for e in entries:
                self._surfaced_memories[e.filename] = e.mtime
        self.messages.append(HumanMessage(user_input))
        snapshot = len(self.messages)
        self._turn_started = time.time()  # 本轮任务的预算基准（墙钟 + 输入 token）
        self._turn_start_in = self.total_in
        try:
            ai = self._run_loop()
        except KeyboardInterrupt:
            del self.messages[snapshot:]  # 回滚未完成的轮次，历史保持可继续
            raise
        self.turns += 1
        self.save()
        return ai

    def set_permission_mode(self, mode: str) -> None:
        """切换权限模式（/mode 与 /approve 共用）。进出 plan 时同步增删计划提示词与计划文件。"""
        if mode not in ("default", "acceptEdits", "bypassPermissions", "plan", "dontAsk", "auto"):
            self.ui.info(f"未知模式：{mode}（可选 default/acceptEdits/bypassPermissions/plan/dontAsk/auto）")
            return
        if mode == self.permission_mode:
            self.ui.info(f"当前已是 {mode} 模式")
            return
        if self.permission_mode == "plan":  # 离开 plan：还原基准提示词
            from .message import SystemMessage

            self.system = self._base_system
            self.messages[0] = SystemMessage(self.system)
            self.plan_file = None
        self.permission_mode = mode
        if mode == "plan":  # 进入 plan：追加计划提示词与计划文件
            from .message import SystemMessage
            from .prompt import PLAN_MODE_PROMPT

            plans_dir = os.path.join(config.SESSIONS_ROOT, "..", "plans")
            os.makedirs(plans_dir, exist_ok=True)
            self.plan_file = os.path.join(plans_dir, f"{self.session_id}.md")
            self.system = self._base_system + PLAN_MODE_PROMPT.format(plan_file=self.plan_file)
            self.messages[0] = SystemMessage(self.system)
        self.ui.info(f"已切换到 {mode} 模式")

    def clear(self) -> None:
        """清空对话历史（保留系统前缀），写 reset 事件。"""
        self.context.reset()
        self._surfaced_memories = {}
        self._surfaced_memory_bytes = 0
        self.messages = self.context.prefix_messages(self.system)
        self._save_reset()

    # ---- 持久化：JSONL 事件日志（追加式） ----

    def _meta_event(self) -> dict[str, Any]:
        """会话首行：id、模式、当时的模型与完整 system prompt。"""
        return {
            "type": "meta",
            "id": self.session_id,
            "mode": self.session_mode,
            "model": config.MODEL,
            "system": self.system,
            "created_at": self.created_at,
        }

    def _state_event(self) -> dict[str, Any]:
        """累计统计快照：轮数、四项用量、已加载 AGENTS.md 的目录（重放时取最后一条）。"""
        return {
            "type": "state",
            "turns": self.turns,
            "total_in": self.total_in,
            "total_out": self.total_out,
            "total_cache_read": self.total_cache_read,
            "total_reasoning": self.total_reasoning,
            "seen_dirs": self.context.seen_dirs,
        }

    def _append_new_messages(self) -> None:
        """把游标之后的新消息追加为 message 事件，event_uuid 写进消息元数据（供分叉定位）。"""
        events = []
        for m in self.messages[self._persisted:]:
            eid = new_event_id()
            m.metadata["event_uuid"] = eid
            events.append({"type": "message", "uuid": eid, "message": m.to_dict()})
        if events:
            self._last_uuid = append_events(
                self.context.cwd, self.session_id, events, self._last_uuid
            )[-1]
        self._persisted = len(self.messages)

    def _ensure_meta(self) -> None:
        """首次保存时才创建会话文件（meta 事件）。"""
        if not session_exists(self.context.cwd, self.session_id):
            self._last_uuid = append_events(
                self.context.cwd, self.session_id, [self._meta_event()]
            )[0]

    def save(self) -> None:
        """常规保存：确保 meta 存在 → 追加新消息 → 追加一条 state。失败静默，不打断对话。"""
        if not self.persist:
            return
        try:
            self._ensure_meta()
            self._append_new_messages()
            self._last_uuid = append_events(
                self.context.cwd, self.session_id, [self._state_event()], self._last_uuid
            )[-1]
        except OSError:
            pass  # 持久化失败不打断对话

    def _save_reset(self) -> None:
        """压缩/清空后的整体替换：写 reset 事件（全量消息）+ state。"""
        if not self.persist:
            return
        try:
            self._ensure_meta()
            events = [
                {"type": "reset", "messages": [m.to_dict() for m in self.messages]},
                self._state_event(),
            ]
            self._last_uuid = append_events(
                self.context.cwd, self.session_id, events, self._last_uuid
            )[-1]
            self._persisted = len(self.messages)
        except OSError:
            pass

    def fork(self, at_uuid: str | None = None) -> None:
        """从当前会话的某个事件点分叉为新会话（原会话保留），并切换到新会话。"""
        cwd = self.context.cwd
        new_id = fork_session(cwd, self.session_id, at_uuid)
        self._release_lock()
        data = load_session(cwd, new_id)
        self.session_id = new_id
        if self.persist and acquire_lock(cwd, new_id):
            self._locked = True
        if data:
            self.created_at = data.get("created_at", self.created_at)
            self.messages = [BaseMessage.from_dict(d) for d in data["messages"]]
            self.turns = data["turns"]
            self.total_in = data["total_in"]
            self.total_out = data["total_out"]
            self.total_cache_read = data["total_cache_read"]
            self.total_reasoning = data["total_reasoning"]
            self.context.restore_seen_dirs(data.get("seen_dirs", []))
            self._last_uuid = data.get("last_uuid")
            self._persisted = len(self.messages)

    def _release_lock(self) -> None:
        """释放本进程持有的会话锁（atexit 注册，fork 换会话时也会调）。"""
        if self._locked:
            release_lock(self.context.cwd, self.session_id)
            self._locked = False

    @classmethod
    def restore(
        cls,
        data: dict[str, Any],
        *,
        use_stream: bool = True,
        ui: Any,
        max_turns: int | None = None,
        compact_threshold: int | None = None,
    ) -> "Agent":
        """从重放后的会话数据重建 agent：消息、统计、seen_dirs 全量恢复，游标对齐到末尾（续写不重复）。"""
        agent = cls(
            use_stream=use_stream,
            max_turns=max_turns,
            system=data.get("system") or None,
            compact_threshold=compact_threshold,
            ui=ui,
            session_id=data.get("id"),
        )
        agent.created_at = data.get("created_at", agent.created_at)
        agent.session_mode = data.get("mode", agent.session_mode)
        agent.messages = [BaseMessage.from_dict(d) for d in data.get("messages", [])]
        agent.turns = data.get("turns", 0)
        agent.total_in = data.get("total_in", 0)
        agent.total_out = data.get("total_out", 0)
        agent.total_cache_read = data.get("total_cache_read", 0)
        agent.total_reasoning = data.get("total_reasoning", 0)
        agent.context.restore_seen_dirs(data.get("seen_dirs", []))
        agent._last_uuid = data.get("last_uuid")
        agent._persisted = len(agent.messages)
        return agent

    def compact(self) -> bool:
        """全量压缩：让模型把历史总结成摘要，用摘要替换对话部分。返回是否成功。"""
        ai = model.chat([*self.messages, HumanMessage(COMPACT_PROMPT)])
        self._accumulate_usage(ai.usage_metadata)
        summary = ai.text
        if not summary:
            self.ui.info("压缩失败：模型未返回摘要，历史已保留")
            return False
        self.messages = self.context.prefix_messages(self.system) + [
            HumanMessage(
                f"[Prior context summary] The earlier conversation was compacted into the summary below. Continue the work based on it:\n\n{summary}",
                metadata={"source": "compact"},
            )
        ]
        self.ui.info(f"上下文已压缩：{len(summary)} 字符摘要")
        self._save_reset()
        return True

    def _active_tool_schemas(self) -> list[dict[str, Any]]:
        """当前生效的工具 schema：非 deferred 全量 + tool_search 已激活的 deferred + tool_search 本身。"""
        return [
            t.schema()
            for t in self.tools
            if not t.deferred or t.name in self._activated
        ] + [_TOOL_SEARCH_SCHEMA]

    def _tool_search(self, query: str) -> str:
        """按名称/描述搜索 deferred 工具并激活，返回完整 schema（JSON）。"""
        query = query.lower()
        matches = [
            t for t in self.tools
            if t.deferred and (query in t.name.lower() or query in t.description.lower())
        ]
        if not matches:
            return "No matching deferred tools found."
        self._activated.update(t.name for t in matches)
        import json

        return json.dumps([t.schema() for t in matches], ensure_ascii=False, indent=1)

    def _run_loop(self) -> AIMessage:
        """ReAct 主循环：清理（snip/microcompact）→ 压缩判定 → 调模型 → 执行工具并喂回。
        模型不再调工具即返回；max_turns 兜底防死循环。"""
        tool_schemas = self._active_tool_schemas()
        ai = AIMessage()
        iterations = 0
        while self.max_turns is None or iterations < self.max_turns:
            iterations += 1
            # 预算检查：墙钟超时与输入 token 超限都在下一轮模型调用前截停
            if self.turn_timeout and time.time() - self._turn_started > self.turn_timeout:
                self.ui.info(f"单任务超时（{self.turn_timeout:g}s），停止本轮（输入「继续」可接着做）")
                return ai
            if self.token_budget and self.total_in - self._turn_start_in >= self.token_budget:
                self.ui.info(f"已达本轮输入 token 预算（{self.token_budget}），停止本轮")
                return ai
            released = self.context.snip_stale_results(self.messages)
            released += self.context.microcompact(self.messages)  # 先 snip 后 microcompact
            if released:
                self.ui.info(f"已清理过时工具结果（释放约 {released // 4} tokens）")
            if self.context.needs_compaction(self.messages, released_chars=released):
                self.ui.info("上下文达到阈值，自动压缩")
                self.compact()

            ai = self._call_model(tool_schemas)
            self.messages.append(ai)
            self._accumulate_usage(ai.usage_metadata)

            if not ai.tool_calls and not ai.invalid_tool_calls:
                return ai

            for bad in ai.invalid_tool_calls:
                self.ui.invalid_tool_call(bad.get("name", "?"), bad.get("error", "参数解析失败"))
                self.messages.append(
                    ToolMessage(
                        content=f"Invalid tool call arguments: {bad.get('error', 'JSON parse error')}. Please fix the arguments and try again.",
                        tool_call_id=bad.get("id", ""),
                        name=bad.get("name"),
                        status="error",
                    )
                )

            subdir_contexts: list[HumanMessage] = []
            for tc in ai.tool_calls:
                self.ui.tool_use(tc["name"], _brief(tc["args"]))
            results = self._execute_tools(ai.tool_calls)  # 只读并行，其余串行
            for tc, tm in zip(ai.tool_calls, results):
                if tm is None:  # clear-and-execute 的 exit_plan_mode 无返回结果（历史已重建）
                    continue
                self.ui.tool_result(tm.text.replace("\n", " ")[:200] + ("..." if len(tm.text) > 200 else ""), tm.status == "error")
                self.messages.append(tm)
                ctx_msg = self.context.maybe_subdir_context(
                    tc["args"].get("file_path") or tc["args"].get("path")
                )
                if ctx_msg is not None:
                    subdir_contexts.append(ctx_msg)
            # 子目录 AGENTS.md 在所有 tool 结果之后统一注入（OpenAI 要求 tool 消息紧跟 tool_calls）
            for ctx_msg in subdir_contexts:
                self.ui.info("加载子目录项目说明（AGENTS.md）")
                self.messages.append(ctx_msg)
        if self.max_turns is not None:
            self.ui.info(f"已达轮次预算 {self.max_turns}，停止本轮（输入「继续」可按当前进度接着做）")
        return ai

    def _accumulate_usage(self, usage: dict[str, Any] | None) -> None:
        """累计一次调用的 token 用量：输入/输出/缓存命中/推理（/cost 与压缩判定的数据源）。"""
        if not usage:
            return
        self.total_in += usage["input_tokens"]
        self.total_out += usage["output_tokens"]
        in_details = usage.get("input_token_details") or {}
        self.total_cache_read += in_details.get("cache_read", 0)
        out_details = usage.get("output_token_details") or {}
        self.total_reasoning += out_details.get("reasoning", 0)

    def _call_model(self, tool_schemas: list[dict[str, Any]]) -> AIMessage:
        """带重试的模型调用：仅 retryable 错误重试（指数退避+抖动），已流式输出则放弃重试。
        finally 里停 spinner，异常路径（如 Ctrl+C）也不例外。"""
        self.ui.model_start()
        self._streamed_text = False
        try:
            for attempt in range(config.MAX_RETRIES + 1):
                try:
                    if self.use_stream:
                        return self._stream_once(tool_schemas)
                    return self._chat_once(tool_schemas)
                except model.ProviderError as e:
                    # 已打印部分内容则无法干净重试；不可重试或次数用尽则抛出
                    if self._streamed_text or not e.retryable or attempt == config.MAX_RETRIES:
                        raise
                    self._sleep_before_retry(attempt, e)
            raise AssertionError("unreachable")
        finally:
            self.ui.model_end()  # 异常路径（如 Ctrl+C）也必须停掉 spinner

    def _chat_once(self, tool_schemas: list[dict[str, Any]]) -> AIMessage:
        """非流式调用：整段返回后停 spinner、记录调用时间（缓存冷热判定）、渲染 Markdown。"""
        ai = model.chat(self.messages, tools=tool_schemas)
        self.ui.model_end()
        self.context.last_call_time = time.time()
        if ai.text:
            self.ui.ai_text(ai.text)
        return ai

    def _stream_once(self, tool_schemas: list[dict[str, Any]]) -> AIMessage:
        """流式调用：逐 chunk 打印，结束后合并为完整 AIMessage；有输出过文本就标记不可重试。"""
        chunks = []
        for chunk in model.stream_chat(self.messages, tools=tool_schemas):
            chunks.append(chunk)
            if chunk.text:
                self._streamed_text = True
                self.ui.text_chunk(chunk.text)
        self.ui.model_end()
        if self._streamed_text:
            self.ui.text_done()
        self.context.last_call_time = time.time()
        return model.merge_chunks(chunks)

    def _sleep_before_retry(self, attempt: int, err: Exception) -> None:
        """重试前等待：2^attempt + 随机抖动，并告知用户第几次重试。"""
        delay = 2**attempt + random.uniform(0, 0.5)
        status = getattr(err, "status", None)
        self.ui.info(f"API 暂时不可用（{status or '网络错误'}），{delay:.1f}s 后重试（{attempt + 1}/{config.MAX_RETRIES}）…")
        time.sleep(delay)

    def _execute_tools(self, tool_calls: list[dict[str, Any]]) -> list[ToolMessage]:
        """批量执行工具调用：无副作用的调用用线程池并行，写操作与 shell 保持串行。

        并行集合 = READ_TOOLS（含 fetch_url）∪ {agent}——子 agent 各自持有独立
        Agent 实例与隔离上下文，天然可并行；结果按原顺序返回。"""
        from concurrent.futures import ThreadPoolExecutor

        from .permissions import READ_TOOLS

        parallel_tools = READ_TOOLS | {"agent"}
        readonly = [i for i, tc in enumerate(tool_calls) if tc["name"] in parallel_tools]
        others = [i for i, tc in enumerate(tool_calls) if tc["name"] not in parallel_tools]
        results: list[ToolMessage] = [None] * len(tool_calls)  # type: ignore[list-item]
        if len(readonly) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(readonly))) as pool:
                for i, tm in zip(readonly, pool.map(lambda i: self._execute_tool(tool_calls[i]), readonly)):
                    results[i] = tm
        else:
            for i in readonly:
                results[i] = self._execute_tool(tool_calls[i])
        for i in others:
            results[i] = self._execute_tool(tool_calls[i])
        return results

    def _execute_tool(self, tc: dict[str, Any]) -> ToolMessage | None:
        """执行单个工具调用：tool_search / exit_plan_mode 特殊通道 → 权限判定 → 执行。
        任何异常都包成 status=error 的 ToolMessage 回喂模型，绝不外抛。"""
        if tc["name"] == "tool_search":
            return ToolMessage(
                content=self._tool_search(tc["args"].get("query", "")),
                tool_call_id=tc["id"],
                name="tool_search",
            )
        if tc["name"] == "exit_plan_mode":
            return self._exit_plan_mode(tc)
        tool = next((t for t in self.tools if t.name == tc["name"]), None)
        from .permissions import check_permission

        verdict, message = check_permission(
            tc["name"], tc["args"], mode=self.permission_mode, cwd=self.context.cwd, plan_file=self.plan_file
        )
        if verdict == "deny":
            return ToolMessage(
                content=f"Permission denied: {message}",
                tool_call_id=tc["id"],
                name=tc["name"],
                status="error",
            )
        if verdict == "confirm":
            from .tool import preview_change

            diff = preview_change(tc["name"], tc["args"])  # 写类工具：先看 diff 再决定
            if diff:
                self.ui.show_diff(diff)
            answer = self.ui.confirm(message)
            if isinstance(answer, str) and answer.startswith("reject:"):
                feedback = answer[len("reject:") :].strip() or "请重新考虑"
                return ToolMessage(
                    content=(
                        f"User rejected this change with feedback: {feedback}\n"
                        "Revise your approach based on this feedback before retrying."
                    ),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    status="error",
                )
            if answer not in ("y", "a", True):
                return ToolMessage(
                    content="User denied this tool call. Do not retry the same call; adjust your approach.",
                    tool_call_id=tc["id"],
                    name=tc["name"],
                    status="error",
                )
            if answer == "a":  # 此类都允许：按子命令泛化写项目级 allow 规则
                from .permissions import add_allow_rule

                rules_added = add_allow_rule(self.context.cwd, tc)
                if rules_added:
                    self.ui.info(f"已加入 allow 规则：{'、'.join(rules_added)}")
        try:
            if tool is None:
                raise ValueError(f"未知工具：{tc['name']}")
            if tc["name"] == "run_shell":
                tc["args"] = {**tc["args"], "_cwd": self.context.cwd}  # 沙箱以 agent cwd 为边界
            result = tool.execute(tc["args"])
            content, artifact = result if isinstance(result, tuple) else (result, None)
            return ToolMessage(
                content=self.context.truncate_tool_result(content, tc["name"]),
                tool_call_id=tc["id"],
                name=tc["name"],
                artifact=artifact,
            )
        except Exception as e:
            return ToolMessage(
                content=f"{type(e).__name__}: {e}",
                tool_call_id=tc["id"],
                name=tc["name"],
                status="error",
            )

    def _exit_plan_mode(self, tc: dict[str, Any]) -> ToolMessage:
        """模型发起的计划审批：读计划文件 → UI 展示四选项 → 回喂批准结果。
        clear-and-execute 时清空对话历史（保留 system），仅注入批准的计划。"""
        if self.permission_mode != "plan":
            return ToolMessage(content="Not in plan mode.", tool_call_id=tc["id"], name="exit_plan_mode", status="error")
        plan_content = "(No plan file found)"
        if self.plan_file and os.path.exists(self.plan_file):
            with open(self.plan_file, encoding="utf-8") as f:
                plan_content = f.read()

        result = self.ui.plan_approval(plan_content)
        choice = result.get("choice")
        if choice == "keep-planning":
            feedback = result.get("feedback") or "Please revise the plan."
            return ToolMessage(
                content=(
                    f"User rejected the plan and wants to keep planning.\n\n"
                    f"User feedback: {feedback}\n\n"
                    "Please revise your plan based on this feedback. When done, call exit_plan_mode again."
                ),
                tool_call_id=tc["id"],
                name="exit_plan_mode",
            )

        target = "acceptEdits" if choice in ("clear-and-execute", "execute") else "default"
        self.set_permission_mode(target)
        if choice == "clear-and-execute":
            # 清空后不能把 ToolMessage 留在没有 tool_calls 的历史里（API 400）。
            # 改为仅注入"批准的计划"作为新的 user 消息，本工具不再返回结果。
            self.messages = self.context.prefix_messages(self.system) + [
                HumanMessage(
                    f"User approved the plan. Permission mode: {target}\n\n"
                    f"## Approved Plan:\n{plan_content}\n\nProceed with implementation."
                )
            ]
            self._surfaced_memories = {}
            self._save_reset()
            return None
        # execute / manual-execute：正常返回工具结果，与 assistant 的 exit_plan_mode 调用配对
        return ToolMessage(
            content=(
                f"User approved the plan. Permission mode: {target}\n\n"
                f"## Approved Plan:\n{plan_content}\n\nProceed with implementation."
            ),
            tool_call_id=tc["id"],
            name="exit_plan_mode",
        )


def _brief(args: dict[str, Any]) -> str:
    """工具调用的单行摘要：优先显示关键参数（路径/命令/模式），截断到 80 字符。"""
    for key in ("file_path", "command", "pattern"):
        if key in args:
            text = str(args[key]).replace("\n", " ")
            return text[:80] + ("..." if len(text) > 80 else "")
    text = str(args)
    return text[:80] + ("..." if len(text) > 80 else "")
