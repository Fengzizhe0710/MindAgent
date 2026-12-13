# 第七章 记忆系统：分层设计与 Dreaming 整理

> 本章目标：理解 `src/memory.py` 的分层记忆架构——transcripts / notes / representations / 注入索引，以及 dreaming 离线整理。
> 配套源码：`src/memory.py`；测试：`test/test_memory.py`、`test/test_memory_dream.py`。
> 设计依据：Anthropic 2026-11《The components of agent memory》。

## 1. 从问题开始

会话持久化能续聊，但 agent 还不知道"用户喜欢 pnpm""部署去 staging"这类**跨会话的事实**。方案选型：文件即记忆（可审计、零依赖），而非向量库（当前量级下的过度设计）。

记忆多了以后会出现三个问题：平铺检索失效、新旧结论并存、每次任务重新综合消耗大量 token。解法不是换存储，而是**分层**——把记忆按"证据 → 经验 → 主题地图 → 索引"组织起来。

## 2. 四层结构

```
~/.mindagent/memory/<cwd-slug>/
├── MEMORY.md                  # 注入层：小索引（200 行 / 25KB），每次会话预加载
├── notes/                     # 记忆原子：frontmatter Markdown，四类
├── representations/wiki/      # 主题页：按主题汇总 notes，带证据指针
└── transcripts/               # 会话原文索引（ground truth，核查用）
```

| 层 | 记什么 | 什么时候读 |
|---|---|---|
| **Transcripts** | 原始会话、工具结果（ground truth） | 默认不加载；核查或搜索时 |
| **Notes** | 原子经验：user/feedback/project/reference | 按需读具体文件 |
| **Representations（wiki）** | 按主题汇总的"当前知道什么" | 遇到该主题的任务时 |
| **MEMORY.md** | "我有哪些记忆、去哪找" | 每次会话开始 |

关键分工：**notes 是流水账，wiki 是整理后的专题文章，MEMORY.md 是目录**。wiki 不是事实源——它带 `sources` 指针，随时能回 notes/transcripts 核查。

## 3. 写入与索引

`save_memory` 写入 `notes/<type>_<slug>.md`。`MEMORY.md` **永远由代码重建**（写入/删除/wiki 更新时，或 write_file 直写记忆目录时），模型不许手改——索引是派生物，唯一事实源是各个记忆文件。索引同时列出 notes 和 wiki 页。

根目录的旧格式文件（老方案写的）继续兼容读取；`read_memory`/`delete_memory` 同时接受带 `notes/` 前缀和裸文件名。

## 4. 分层召回

```python
_tokens(text): 英文单词（len>2）+ 中文 bigram
score = 词重叠数 × 1/(1 + age_days/30)   # 时间衰减
```

两条召回通道：

- **`recall_memory_entries`**：确定性词重叠 + 时间衰减，top 3——零成本保底路径；
- **`select_relevant_memories`**：主模型语义选择（清单 → JSON 文件名列表）——失败或为空时由调用方降级到确定性召回。

`recall_with_wiki` 做分层：**同主题 wiki 命中排在裸 notes 之前**（先给地图，再给碎片）。

防退化机制：新鲜度标注（超 30 天标"可能过期先验证"）、会话内去重（已注入且未更新的不重复）、60KB 会话注入预算。

## 5. Dreaming：离线整理过程

`dream(cwd)` 是记忆系统的"夜间整理"：

1. **核对**：新 notes 对照 transcripts 验证（发现错误就修正，附修正原因）；
2. **合并去重**：同主题 notes 合并，矛盾项按最新/最可靠裁决；
3. **构建/更新 wiki**：同主题 notes 汇总成主题页（当前结论 + 约束 + 链接 + 证据指针）；
4. **维护索引**：重要主题提升到 MEMORY.md，冷门细节降级为链接。

模型输出结构化操作（`wiki_pages` / `merges` / `corrections`），代码负责应用并落盘——**dreaming 是模型出方案、代码做执行**，和 ReAct 的权限模型同构。整理结果以报告形式返回（可审计）。

## 6. 防膨胀

- 索引上限 200 行/25KB，超限触发整理而非静默截断；
- wiki 单页上限 8KB（超限截断标注）；
- dreaming 空操作直接退出（无新增内容不重复写）。

依据：Anthropic 的 Pokemon 实验证明**记忆文件膨胀本身就是失败信号**——写 413 文件的 agent 只赢 1 徽章，保持 9 文件的赢 4 个。

## 7. 练习

1. 读 `test_memory_dream.py` 的 `test_dream_merges_duplicates`：理解"模型出合并方案、代码执行"的分工；
2. 读 `test_dream_builds_wiki_and_merges`：理解 dreaming 的 prompt 如何携带 notes 与 transcripts；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_memory.py test/test_memory_dream.py -q`。

## 8. 小结

记忆系统的三个支柱：**分层（证据/经验/主题/索引）、 dreaming 离线整理、防膨胀**。召回零成本可测（确定性打分），wiki 带证据指针可核查——这是从"记得"到"知道什么是现在真的"的升级。
