# 第九章 技能与子 Agent：流程复用与任务分发

> 本章目标：理解 `src/skills.py` 的可复用提示词包和 `src/subagent.py` 的隔离子任务执行。
> 配套源码：`src/skills.py`、`src/subagent.py`；测试：`test/test_skills.py`、`test/test_subagent.py`。

## 1. 技能系统：SKILL.md 提示词包

技能是**可复用的流程提示词**，和记忆系统互补（记忆管事实，技能管流程）。

```
~/.mindagent/skills/commit/SKILL.md     # 用户级
<项目>/.mindagent/skills/commit/SKILL.md # 项目级（覆盖同名）
```

格式：frontmatter（name/description/when_to_use/allowed-tools/context）+ 正文，`$ARGUMENTS` 占位符。调用方式：

```
/commit 修复登录 bug
# → 渲染成"请为以下改动生成提交信息：修复登录 bug"
# → 作为用户消息走正常 ReAct
```

`/skills` 列出全部技能；未命中内置命令的 `/名称` 会先尝试按技能解析，找不到才报未知命令。

两个进阶机制：

- **allowed-tools**：技能可限定本轮可用工具集（`chat()` 结束时还原）；
- **context: fork**：技能在子 Agent 中执行而非注入主对话（用于长流程或需隔离的任务）。

## 2. 子 Agent：fork-return 模式

`agent` 工具把独立子任务派给隔离上下文的 Agent 实例：

```python
def run_subagent(task, *, kind, cwd, permission_mode):
    sub = Agent(cwd=cwd, ui=_SilentUI(), persist=False, max_turns=10)
    sub.tools = [t for t in sub.tools if t.name != "agent"]  # 防递归嵌套！
    if kind == "explore":
        sub.tools = [t for t in sub.tools if t.name in READ_TOOLS]
        sub.system = EXPLORE_PROMPT    # 只读搜索专家
    else:
        sub.system = GENERAL_PROMPT    # 完整任务指南
    return sub.chat(task).text
```

三个设计要点：

- **隔离上下文**：子 Agent 不继承主对话历史，主上下文不被搜索结果淹没；
- **防递归**：子 Agent 的工具集统一排除 `agent` 工具，嵌套封顶；
- **专属提示词**：explore 有只读专家设定，与工具过滤双重约束。

类型：`explore`（只读调研）/ `plan`（只读规划）/ `general`（全工具，继承父权限模式）/ 自定义（`.mindagent/agents/*.md`）。`agent` 工具本身是 deferred——模型需先用 `tool_search` 激活（第 3 章的工具表机制）。

## 3. 端到端追踪：一次子任务分发

```
主 agent：用户问"这个项目有哪些设计模式？"
主 agent：调 agent 工具 {type:"explore", prompt:"调研 src/ 下用到的设计模式"}
子 agent：只读搜索 → 返回"观察到 ReAct、适配器、注册表、钩子注入四种"
主 agent：把子任务结论组织成回答
```

主 Agent 的上下文里只有一条工具结果，而不是几十条搜索记录。

## 4. 练习

1. 读 `test_subagent.py` 的 `test_explore_blocks_write_tools_end_to_end`：理解"explore 工具表里没有写工具"如何端到端验证（模型尝试 run_shell 收到"未知工具"）；
2. 读 `test_skills.py` 的 `test_inline_returns_prompt_and_restricts_tools`：理解 allowed-tools 如何裁剪当轮工具集；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_skills.py test/test_subagent.py -q`。

## 5. 小结

技能解决"同样的话不用写两遍"，子 Agent 解决"独立任务不污染主线"。下一章看 MCP 如何接入外部工具世界。
