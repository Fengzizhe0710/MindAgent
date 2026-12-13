# 第三章 ReAct 核心循环：从 while 循环到 Agent 类

> 本章目标：理解 `src/agent.py` 如何把"模型调用 → 工具执行 → 结果喂回"组织成一台健壮的状态机，以及三重预算如何防失控。
> 配套源码：`src/agent.py`；测试：`test/test_agent_mock.py`、`test/test_preview_budget.py`。

## 1. 从问题开始

ReAct 循环的骨架人人会写：

```python
while True:
    ai = model.chat(messages, tools=tools)
    if not ai.tool_calls: return ai
    for tc in ai.tool_calls:
        messages.append(execute(tc))
```

但生产级的循环要回答更多问题：中断了怎么办？API 挂了怎么办？上下文满了怎么办？跑飞烧钱了怎么办？会话怎么存？Agent 类就是这些答案的集合。

## 2. 循环本体：`_run_loop`

```python
while max_turns 未用尽:
    检查预算（轮超时 / token 预算）                 # 见第 3 节
    released = snip_stale_results() + microcompact()  # 轻量清理（第 5 章）
    if needs_compaction(...): compact()              # 全量压缩兜底

    ai = self._call_model(tool_schemas)             # 调模型（带重试）
    self.messages.append(ai)

    if not ai.tool_calls and not ai.invalid_tool_calls:
        return ai                                    # 不再调工具 = 最终回答

    results = self._execute_tools(ai.tool_calls)     # 只读并行，其余串行
    for tc, tm in zip(ai.tool_calls, results):
        self.messages.append(tm)
```

四个关键决策：

- **结束条件**：模型不再调工具即为终点，`max_turns` 兜底防死循环；
- **先清理后调用**：每轮开头先 snip/microcompact，撑到 90% 阈值才全量压缩；
- **无副作用调用并行**：`READ_TOOLS ∪ {agent}` 用线程池并行（子 agent 各持独立实例与隔离上下文，天然可并行），写操作与 shell 串行；MCP 客户端的请求用锁串行化防 id 错位；
- **子目录 AGENTS.md 攒到最后统一注入**：OpenAI 要求 tool 消息紧跟 tool_calls，中间插 HumanMessage 会破坏配对。

## 3. 三重预算：轮次、墙钟、token

单次任务（`chat()` 一次）的失控防线，全部在每轮模型调用**之前**检查：

| 预算 | 配置 | 语义 |
|---|---|---|
| `max_turns` | `MIND_MAX_TURNS` / `--max-turns` | 轮次上限（0=不限） |
| `turn_timeout` | `MIND_TURN_TIMEOUT` / `--turn-timeout` | 墙钟上限（秒），防 shell 卡死/模型 hang |
| `token_budget` | `MIND_TOKEN_BUDGET` / `--token-budget` | 本轮累计输入 token 上限，成本闸门 |

`_chat_inner` 记录本轮基准（开始时间 + 起始输入量），每轮开头比对；超限即停止本轮并提示"输入「继续」可接着做"——**截停不毁进度**，历史已落盘。

## 4. 中断与回滚：`chat()`

```python
snapshot = len(self.messages)
try:
    ai = self._run_loop()
except KeyboardInterrupt:
    del self.messages[snapshot:]   # 回滚本轮，历史保持可继续
    raise
self.turns += 1
self.save()
```

Ctrl+C 时把本轮未跑完的消息（包括半截工具调用）全部撤掉——**永远不会存下"半个轮次"**。

## 5. 重试纪律：`_call_model`

```python
for attempt in range(config.MAX_RETRIES + 1):
    try: ...
    except model.ProviderError as e:
        if self._streamed_text or not e.retryable or attempt == MAX_RETRIES:
            raise                       # 三种情况不重试
        self._sleep_before_retry(attempt, e)   # 指数退避 + 抖动
finally:
    self.ui.model_end()                 # 异常也停 spinner
```

- **已流式输出过内容就不重试**——终端已打印半截，重试会重复输出；
- 只有 `retryable` 的错误（网络/408/429/5xx）才试；
- `2**attempt + random(0, 0.5)` 退避防惊群。

## 6. 工具执行通道：`_execute_tool`

单个工具调用的完整路径（也是第 8 章权限的接入点）：

```
tool_search / exit_plan_mode → 特殊通道
↓
self.tools 里按名字查（权威工具表，无全局兜底）
↓
check_permission → deny → error ToolMessage 回喂
                 → confirm → 写类工具先 show_diff → y/a 执行 / n 拒绝 / reject:反馈
                 → allow → 直接执行
↓
执行结果截断（第 5 章）→ ToolMessage 回喂
任何异常 → 包成 status="error" 的 ToolMessage（异常消息即修复指令）
```

**权威工具表是 `self.tools`**：子 Agent 的 explore 只读、技能的 allowed-tools 限制、防递归排除，全靠从这张表移除实现——不存在从全局注册表"复活"被移除工具的兜底通道。

## 7. 持久化游标：只追加，不重复

Agent 用 `_persisted` 游标记录"多少消息已写入 JSONL 日志"：

```python
def save(self):
    self._ensure_meta()            # 首次保存才创建会话文件（空会话不落盘）
    self._append_new_messages()    # 只追加游标之后的新消息
    append_events([self._state_event()])
```

恢复（restore）时游标对齐到消息末尾，所以**续写不会重复**；压缩/清空写 reset 事件（第 5 章）。

## 8. 端到端追踪：一轮完整的 ReAct

```
用户：帮我看看项目结构
循环1：模型 → list_files(**/*) → 结果回喂
循环2：模型 → read_file(README.md) + read_file(pyproject.toml)（并行）→ 回喂
循环3：模型 → "项目是一个 Python coding agent，共 10 个模块..."（无 tool_calls）
      → return，turns=1，save()
```

## 9. 练习

1. 读 `test_agent_mock.py` 的 `TestReactLoop`：理解 mock model 如何按脚本驱动循环，以及 `max_turns` 如何截停；
2. 读 `TestBudget`：理解 token 预算"第 3 轮开头截停"的时序；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_agent_mock.py test/test_preview_budget.py -q`。

## 10. 小结

Agent 类 = 状态机 + 协调者：循环推进与终止、三重预算、失败韧性、中断回滚、增量持久化，而"具体怎么办"都委托给周围模块。下一章看驱动它的提示词。
