# 第四章 提示词分层：静态与动态的缓存艺术

> 本章目标：理解 `src/prompt.py` 为什么把系统提示词拆成静态模板、动态环境和独立的上下文消息。
> 配套源码：`src/prompt.py`。

## 1. 从问题开始

系统提示词是 agent 的"人格与规矩"，但它里的内容寿命完全不同：

| 内容 | 寿命 |
|------|------|
| 角色、工作方式、工具纪律 | 跨会话、跨项目、跨天不变 |
| 工作目录、平台、Shell、git 状态 | 会话内不变，换项目就变 |
| 日期、AGENTS.md | 每天变 / 每个项目不同 |

厂商的 prompt 缓存按"前缀逐字节相同"命中——**把易变内容混进静态提示词，缓存就天天失效**。这就是分层的理由。

## 2. 三层结构

```
STATIC_SYSTEM_PROMPT（静态常量，逐字节稳定）
    ↓ 拼接
DYNAMIC_SYSTEM_PROMPT 模板（{cwd}/{platform}/{shell}/{git_context}）
    ↓ 再拼
MEMORY_PROMPT_TEMPLATE（记忆说明 + 索引）
    ↓ 独立 HumanMessage（不进 system！）
Current date + AGENTS.md（context.py 生成）
```

- **静态层**：ReAct 工作方式、工具纪律（含"不要用 cat/sed/find/grep 替代专用工具"的黑名单）、安全原则、输出风格——所有用户所有会话共享同一份，缓存友好；
- **动态层**：每会话启动时算一次的环境块 + git 上下文（分支、最近 5 条提交、工作区状态，3 秒超时降级）+ 记忆段；
- **上下文消息**：日期和 AGENTS.md 被"流放"到独立的 HumanMessage（`metadata.source="context"`），不进 system prompt——项目差异和日期变化不会打碎静态缓存。

## 3. 提示词即软约束

静态层的每条规则都和工具层的硬防护对应：

```
提示词：Always use read_file on a file before modifying it.   ← 软约束（大部分时候就照做）
工具层：_check_fresh 没读过直接报错回喂                     ← 硬约束（没做到时兜住）
```

**软约束省轮次，硬约束防事故**，两层缺一不可。工具纪律还写成具体黑名单（"读文件用 read_file，不是 cat/head/tail/sed"）——比抽象原则遵循度好得多。

## 4. 计划模式的提示词切换

`--plan` 时在基准提示词后追加 `PLAN_MODE_PROMPT`（只读 + 只能写计划文件）。Agent 保存 `_base_system` 作为基准，`/approve` 时**同时还原权限模式和系统提示词**——否则批准了模型还以为自己在计划模式。

## 5. 端到端追踪：一次请求的提示词组装

```
system: You are MindAgent, a coding agent...
        # Using your tools
        - Read files with read_file, not cat/head/tail/sed
        ...
        # Environment
        - Working directory: /Users/you/project
        - Git branch: main
        # Memory System
        ...（记忆说明与索引）
user:   Current date: 2026-12-09 (Wednesday)
        The following are the project instructions from .../AGENTS.md: ...
user:   帮我看看项目结构
```

注意第 1 章讲的配对约束：system 与记忆索引在 system/动态层，日期与 AGENTS.md 在独立 user 消息——**稳定内容在前、易变内容在后**，前缀缓存因此跨会话有效。

## 6. 练习

1. 读 `prompt.py` 的 `STATIC_SYSTEM_PROMPT`，逐条找出它对应的硬防护（哪个模块的哪段代码）；
2. 对照 `MEMORY_PROMPT_TEMPLATE`，理解"索引由代码重建、模型不许手改"与第 7 章记忆系统的关系；
3. 构造一个非 git 目录与 git 目录各启动一次，观察 `DYNAMIC_SYSTEM_PROMPT` 的差异（`_git_context` 的降级行为）。

## 7. 小结

提示词分层的本质是按"变化频率"组织内容：**稳定的往前放（吃缓存），易变的往后放或移出 system（不破坏缓存）**。下一章看这些提示词如何在长会话里守住上下文窗口。
