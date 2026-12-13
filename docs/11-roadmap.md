# 第十一章 与成熟 harness 的差距：现状盘点与路线图

> 本章目标：把 MindAgent 放到开源 coding agent（OpenHands/OpenCode/Aider）和成熟 harness（Claude Code/Codex）的坐标系里，看清"已有什么、还差什么、先补什么"。
> 写法约定：每条差距都给出"业界参照 → 我们的现状 → 建议动作与优先级"。

## 0. 已具备的基本盘

ReAct 循环、双协议（OpenAI/Anthropic）、结构化工具、上下文压缩（snip/microcompact/全量）、文件记忆、会话持久化与分叉、评审式权限、子 Agent 并行、技能系统、MCP、srt/Docker 沙箱、写前预览、三重预算、deferred 工具、fetch_url、333 个确定性测试。骨架是齐的——**差距集中在"长任务可靠性、可扩展性、生产工程"三条线上**。

## A. 任务编排与长任务可靠性（最大差距）

### A1. 结构化任务清单（TodoWrite 类）

- **业界参照**：Claude Code 的 TodoWrite 是长任务可靠性的关键组件——把"要做什么、做到哪了"显式写成模型可读写的清单，而不是靠模型在长对话里自己记。FirstCoder 的 `/goal` DAG 是更重的同族方案。
- **现状**：没有。长任务全靠模型在消息历史里自我跟踪，超过几十轮后"最初要做什么"开始漂移。
- **建议**：**P0**。加一个 `todo_write`/`todo_read` 工具（文件存于会话目录，内容注入动态提示词），半天工作量，长任务稳定性直接收益。不抄 DAG，只做"清单 + 状态"。

### A2. 后台任务与异步执行

- **业界参照**：成熟 harness 的 `run_in_background` + 任务通知——长测试、构建、dev server 在后台跑，agent 继续干别的，完成时把输出带回。
- **现状**：`run_shell` 同步阻塞（只有 timeout），长命令会卡住整个 ReAct 循环。
- **建议**：**P0**。`run_shell` 加 `background` 参数 + `task_output`/`task_stop` 工具（线程池执行、输出落盘、完成注入通知）。与现有预算/超时机制兼容。

### A3. 自我验证循环

- **业界参照**：FirstCoder 的 `/goal` 评估器（执行 → 独立评估 → 不通过带反馈重试）、Claude Code 的验证提示（"改完跑测试"）。
- **现状**：验证完全靠模型自觉（提示词里一句"verify your changes"），没有机制保证。
- **建议**：**P1**。先做轻量版：`--self-review` 开关，任务结束前模型自评一次（改了什么/验证了什么/证据），不通过带反馈继续。和 A1/A2 配套后形成"计划 → 执行 → 验证"闭环。

## B. 可扩展性

### B1. 生命周期 Hook

- **业界参照**：Claude Code 的 hooks（PreToolUse/PostToolUse/SessionStart 等）——自动化规则、审计、自定义注入的标准挂点，也是社区扩展的主要形式。
- **现状**：没有。所有扩展都靠改源码。
- **建议**：**P1**。在 `_execute_tool` 前后加 hook 调用点（同步函数列表，配置在 `.mindagent/settings.json` 或项目 hooks 目录），先支持 pre/post tool use 两个点，架构很小、扩展面很大。

### B2. LSP / 代码智能

- **业界参照**：oh-my-pi、OpenCode 的 LSP 集成（定义跳转/引用/诊断）——代码导航不靠全文搜索。
- **现状**：没有，靠 `grep_search` + `read_file`。
- **建议**：**P2**（大工程）。先用轻量替代：`repo_map` 工具（符号级索引，ctags/tree-sitter 或简单正则），别一上来接完整 LSP。

## C. 输入输出形态

| 差距 | 现状 | 建议 |
|---|---|---|
| 多模态输入通道 | 适配层已支持 image 块，UI 无贴图/文件入口 | **P2**：TUI 加贴图与 `@文件` 引用（工作量集中在 UI 层） |
| RPC/HTTP 接口 | 只有终端 REPL 与 `-p` | **P2**：如需服务化再加，参考 my-easy-pi 的四种输出模式 |
| web_search | 只有 `fetch_url` | **P1**：DuckDuckGo 免费兜底 / Anthropic server tool（前面已论证方案） |

## D. 生产工程

- **沙箱与权限联动**（P1）：srt/Docker 沙箱已落地，但权限没跟着变——**沙箱内危险命令应降级放行、出沙箱才确认**（Claude Code 的 84% 提示减免收益）。改 `check_permission` 与沙箱配置的联动即可。
- **模型 fallback 链与成本治理**（P2）：主模型失败时的降级模型、按任务类型的模型路由（如分类器用小模型）。当前 `/cost` 统计已够用，fallback 是锦上添花。
- **Git 工作流专用工具**（P2）：commit/PR/review 目前全靠 `run_shell` 自然语言驱动，够用；专用工具可后置。

## E. 评测落地（自己欠的账，最优先）

- **现状**：`eval/README.md` 有完整方案（SWE-bench/Terminal-Bench/ablation），**一次都没跑过**。
- **建议**：**P0 中的 P0**。先跑"自建迷你集"（10–20 个真实小任务，无需 Docker），再 SWE-bench Verified 50 题冒烟。DockerExecutor 已经是现成接入点。没有成绩单，A–D 的所有功能改进都是自说自话。

## 明确不做的（保持克制的边界）

- **全屏 TUI**（Textual 等）：rich 流式已够用，大依赖低回报；
- **完整 DAG goal 模式**：ablation 未证明收益前不付复杂度；
- **完整 LSP**：先用 repo_map 轻量替代；
- **事件溯源投影分离重构**：JSONL + reset 已拿到 80% 收益。

## 优先级总表

| 优先级 | 事项 | 一句话理由 |
|---|---|---|
| **P0** | E 评测落地（先迷你集后 SWE-bench） | 没有成绩单，其他都是空谈 |
| **P0** | A1 任务清单 / A2 后台任务 | 长任务可靠性的两个支柱，工程量小收益大 |
| **P1** | A3 自评循环 / B1 Hook / C web_search / D 沙箱权限联动 | 机制闭环与生产体验 |
| **P2** | B2 LSP / C 多模态 / C RPC / D fallback / D git 工具 | 产品化增强，按需驱动 |
