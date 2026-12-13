# MindAgent

**从零手写的 Coding Agent（Python）：一份"边读边改边跑"的渐进式教程**

_ReAct 循环 · 双协议适配 · 工具系统 · 上下文压缩 · 文件记忆 · 权限评审 · 子 Agent · MCP_

> 核心理念：**与其停留在"使用"层面，不如亲手读懂并改造一个。**
> MindAgent 把 coding agent 的内部机制摊开给你看——不是开箱即用的产品，而是一套可以逐层读懂、随手改造、立刻验证的 Python 工程。

**📖 开始学习 →** [源码导读](docs/00-导读.md) · [第 1 章：消息系统与协议适配](docs/01-message.md) · [运行测试](#开发)

---

## 🎯 它是什么

一个能真实运行的本地 coding agent，同时也是一套**逐层讲解设计原理的教程**。

| 维度 | MindAgent | 生产级工具（Claude Code 等） |
|---|---|---|
| 🎓 定位 | 学习 + 二次改造，机制透明 | 开箱即用，黑盒封装 |
| 📏 规模 | 17 个 Python 模块，~5K 行核心代码 | 数十万行 |
| 📖 文档 | 10 章机制教程 + 333 个确定性测试 | 产品文档 |
| 🔧 改造 | 模块边界清晰，改完立刻有测试兜底 | 二次开发门槛高 |

**适合你，如果**：你想真正理解 coding agent 的工作原理（消息格式、ReAct 循环、工具容错、上下文压缩、记忆召回），或者想基于一个边界清晰的小型 Python 代码库做自己的 Agent。

**不适合你，如果**：你只需要一个开箱即用的 AI 编程助手。

---

## 🎓 学习路线图

> 10 章，按"机制"逐层深入。每章都有"从问题开始 → 核心机制 → 端到端追踪 → 练习"。

| # | 章节 | 内容 | 时长 |
|---|---|---|---|
| 01 | [消息系统与协议适配](docs/01-message.md) ⭐ | 四种消息 · 内容块 · OpenAI/Anthropic 两种方言 · 双向翻译 · 流式合并 · 协议路由 | ~90 min |
| 02 | [工具系统](docs/02-tools.md) | 六个内置工具 · 先读后写 · 错误哲学 · 写前 diff 预览 · fetch_url | ~45 min |
| 03 | [ReAct 核心循环](docs/03-agent-loop.md) ⭐ | 循环本体 · 并行调度 · 三重预算（轮次/墙钟/token）· 重试 · 中断回滚 · 持久化游标 | ~60 min |
| 04 | [提示词分层](docs/04-prompt.md) | 静态/动态分层 · 前缀缓存 · 软硬约束 · 计划模式切换 | ~30 min |
| 05 | [上下文与压缩](docs/05-context.md) | 惰性 AGENTS.md · 截断落盘 · snip/microcompact · 全量压缩 | ~45 min |
| 06 | [会话持久化](docs/06-session.md) | JSONL 事件日志 · 重放恢复 · parentUuid 分叉 · PID 锁 | ~40 min |
| 07 | [文件记忆](docs/07-memory.md) | frontmatter 存储 · 索引重建 · 确定性召回 · 时间衰减与去重 | ~40 min |
| 08 | [权限系统](docs/08-permissions.md) | 六种模式 · shell 子命令语义 · 评审式确认（预览 + 反馈拒绝） | ~45 min |
| 09 | [技能与子 Agent](docs/09-skills-subagent.md) | SKILL.md 提示词包 · fork-return 子任务 · 防递归 · 自定义类型 | ~35 min |
| 10 | [MCP 集成](docs/10-mcp.md) | stdio JSON-RPC · 双格式分帧 · 韧性三件套 · deferred 加载 | ~35 min |

推荐路径：`00-导读 → 01 → 02 → 03`（建立主线）→ 按需深入其余章节。

---

## ✨ 特性速览

| 特性 | 说明 |
|---|---|
| 🤖 双协议模型接入 | OpenAI 兼容 + Anthropic 原生 Messages API，统一消息契约，配置即切换 |
| 🔧 工具系统 | 读/写/编辑/搜索/shell + `fetch_url`；先读后写校验、弯引号容错、写前 diff 预览 |
| 🧠 ReAct 循环 | 指数退避重试、中断回滚、三重预算（轮次/墙钟/token）、只读与子 Agent 并行 |
| 📁 会话持久化 | JSONL 事件日志，重放恢复、`/rewind` 任意点分叉、PID 锁 |
| 🗜 上下文管理 | 截断落盘（spill）、snip/microcompact 轻量清理、90% 阈值全量压缩 |
| 🧾 分层记忆 | notes/wiki/注入索引四层 + dreaming 离线整理（核对/合并/建主题页），确定性召回 + 语义选择双通道 |
| 🔒 权限系统 | 六种模式、shell 子命令规则、写前 diff 预览 + `reject: 反馈` 重做 |
| 🐳 沙箱执行 | Anthropic Sandbox Runtime（srt：macOS seatbelt / Linux bubblewrap + 宿主机代理域名白名单）与 Docker；cwd/记忆/计划/临时目录可写，凭证目录禁读，网络按域名白名单，不可用自动降级 |
| 🧩 子 Agent 与技能 | explore/general/plan 隔离子任务（可并行）、SKILL.md 提示词包 |
| 🔌 MCP 客户端 | stdio JSON-RPC，双格式分帧，崩溃自动重连 |
| 🌐 延迟工具加载 | `tool_search` 按需激活 deferred 工具（fetch_url/MCP），不占 schema token；`MIND_DISABLED_TOOLS` 可禁用指定工具 |
| ✅ 确定性测试 | 333 个 mock model 测试，全模块覆盖，CI 可跑 |

---

## 🏗 架构总览

```mermaid
graph LR
    U[用户输入] --> A[Agent 核心循环]
    A --> P[提示词分层<br/>静态 + 动态 + 上下文消息]
    A --> M[provider 协议路由<br/>openai / anthropic 适配器]
    M --> LLM[(大模型 API)]
    A --> T[工具系统<br/>内置工具 + fetch_url + MCP]
    T --> SA[子 Agent<br/>explore / general / plan]
    T --> SK[技能调用<br/>inline / fork]
    A --> C[上下文管理<br/>spill / snip / microcompact / compact]
    A --> S[会话日志 JSONL<br/>重放 / 分叉]
    A --> MEM[文件记忆<br/>索引 + 召回]
    A --> PM[权限控制<br/>deny 优先 / 模式 / 预览确认]
```

两条理解主线：

- **数据主线**：一切皆为消息——用户输入、工具调用、记忆注入、压缩摘要，最终都是 `BaseMessage` 的子类（第 1 章）；
- **约束主线**：模型不可靠，所以每层都有硬防护——先读后写、tool_result 配对、权限判定、预算截停、去重与失效。

---

## 📦 安装与启动

**普通用户（pipx，推荐）**

```bash
pipx install git+https://github.com/your-name/MindAgent.git
```

**开发者（学习/改造）**

```bash
git clone https://github.com/your-name/MindAgent.git
cd MindAgent
python3 -m venv .venv
.venv/bin/pip install -e .
```

**配置**：复制 `.env.example` 为 `.env`：

```bash
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.deepseek.com   # 可选：OpenAI 兼容端点
MIND_MODEL=deepseek-flash

# 使用 Anthropic 原生协议时：
MIND_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-xxx
```

依赖声明只有 `pyproject.toml` 一处（openai / anthropic / rich / prompt_toolkit），Python ≥3.10。`.env` 从当前目录和项目根两处加载（当前目录优先），全局命令任意目录可用。

---

## 🚀 常见命令

```bash
mindagent                        # 进入交互式 REPL
mindagent "帮我看看项目结构"     # 进入 REPL 并立即执行该任务
mindagent -p "1+1 等于几"        # 一次性问答，打印后退出
mindagent --continue             # 恢复本项目最近一次会话
mindagent --resume               # 列出本项目会话，选择恢复
mindagent --plan                 # 计划模式：只读探索 + 写计划，批准后执行
mindagent --model deepseek-v4-pro -p "你好"     # 临时换模型
mindagent --system-prompt "你是翻译官" -p "你好"  # 替换系统提示词
mindagent --turn-timeout 300 --token-budget 500000  # 单任务预算
mindagent --bypassPermissions    # 跳过权限确认（deny 规则仍生效）
mindagent --dont-ask             # CI 模式：需确认的操作自动拒绝
```

**REPL 斜杠命令**

| 命令 | 作用 |
|------|------|
| `/help` | 命令列表 |
| `/status` | 模型、目录、会话 id、权限模式、压缩阈值 |
| `/mode` | 切换权限模式（default / acceptEdits / bypassPermissions / plan / dontAsk / auto） |
| `/cost` | token 用量统计（输入/输出/缓存命中/推理） |
| `/clear` | 清空对话历史 |
| `/compact` | 手动压缩上下文 |
| `/memory` | 查看记忆（`/memory delete N` 删除） |
| `/skills` | 列出技能（`/技能名 [参数]` 调用） |
| `/approve` | 退出计划模式，开始执行 |
| `/rewind` | 从某条用户消息分叉新会话（原会话保留） |
| `/q` | 退出 |

---

## 📂 项目结构

```
MindAgent/
├── src/                    # 17 个 Python 模块（~5K 行）
│   ├── message.py          # 📍 消息系统：四种角色 + 内容块
│   ├── openai_adapter.py   # 🤖 OpenAI 方言双向翻译
│   ├── anthropic_adapter.py# 🤖 Anthropic 方言双向翻译
│   ├── provider.py         # 🔀 协议路由
│   ├── agent.py            # 🧠 ReAct 核心循环 ⭐
│   ├── tool.py             # 🔧 内置工具 + fetch_url + 写前预览
│   ├── prompt.py           # 📝 提示词分层
│   ├── context.py          # 🗜 上下文管理与压缩
│   ├── session.py          # 📁 JSONL 会话持久化与分叉
│   ├── memory.py           # 🧾 文件记忆
│   ├── permissions.py      # 🔒 权限判定
│   ├── skills.py           # 🧩 SKILL.md 提示词包
│   ├── subagent.py         # 🧩 隔离子 Agent
│   ├── mcp.py              # 🔌 MCP 客户端
│   ├── executor.py         # 🐳 执行后端与沙箱（srt / Docker）
│   ├── config.py           # ⚙️ 配置中心
│   ├── ui.py               # 🖥 rich 终端 UI
│   └── __main__.py         # 🚪 CLI 入口
├── docs/                   # 📖 导读 + 10 章机制教程
├── test/                   # ✅ 301 个 mock model 测试
└── eval/                   # 📊 SWE-bench / Terminal-Bench 测评方案
```

---

## 🛠 开发

```bash
.venv/bin/python -m pytest test/ -q     # 全部确定性测试（~15s）
.venv/bin/python -m pytest test/test_agent_mock.py -q   # 单模块窄测试
```

测试全部用 mock model（脚本化响应）驱动，零 API 成本、零网络依赖，可进 CI。测评方案见 `eval/README.md`。

## 🗺 路线图

与成熟 harness 的差距盘点与优先级见 [docs/11-roadmap.md](docs/11-roadmap.md)。当前最优先的三件事：**评测落地（先迷你集后 SWE-bench）→ 任务清单与后台任务 → 自评循环与 Hook 系统**。

---

## 📄 License

本项目采用 [MIT License](LICENSE) 开源，欢迎 fork、改造与二次开发。
