# 第五章 上下文管理与压缩：五件事守住窗口

> 本章目标：理解 `src/context.py` 如何用"前缀稳定、惰性加载、截断落盘、选择性清理、全量压缩"运营上下文窗口。
> 配套源码：`src/context.py`；测试：`test/test_context.py`。

## 1. 从问题开始

每轮 ReAct 都在往上下文里堆内容：工具结果、文件内容、搜索输出。窗口是稀缺资源，而厂商前缀缓存又要求"前缀别动"。这个模块的全部设计围绕两个目标：**缓存别失效、窗口别撑爆**，冲突时（利用率 >75%）保窗口。

## 2. 前缀组装与惰性 AGENTS.md

`prefix_messages` 只构建一次：SystemMessage + 一条装日期和 AGENTS.md 的 HumanMessage。子目录的 AGENTS.md 则**访问到才加载**：

```python
def maybe_subdir_context(path):
    # 只关心 cwd 之内；_seen_dirs 去重（随会话持久化）
    # 找到了就作为新 HumanMessage 追加到历史尾部（不动前缀）
```

不预先塞满所有规则，用到才给——这是"能不带的别带"。

## 3. 截断落盘（spill）：截断不丢数据

```python
def truncate_tool_result(content, tool_name):
    if len(content) <= budget: return content
    path = self._spill(content, tool_name)   # 全量写临时目录
    return content[:keep] + f"[... 完整输出已存 {path}，用 read_file 翻页 ...]"
```

超大工具输出：**预览 + 完整文件路径 + 操作指引**。模型需要细节时自己 read_file 取回——截断的是上下文，不是数据。

预算是**固定上限与动态预算取小**：利用率 >50% 按有效窗口 30% 收紧、>70% 按 15% 收紧——窗口越满，单个工具结果允许占的空间越小。

## 4. snip 与 microcompact：两层轻量清理

**Snip（压力驱动，选择性）**：利用率 ≥60% 才考虑，热缓存且 <75% 不动（改历史会废掉有效缓存）。清理时**同文件去重**（只留最新一次读取）+ 最近 3 条保留。

**Microcompact（时间驱动，无差别）**：缓存已冷（≥5 分钟无调用）就清，**不问利用率**——冷缓存下重发全价，清理纯赚。除最近 3 条外全清。

两者共享清理本体：只把旧 ToolMessage 的内容替换成 `[Content snipped — re-read if needed]`，**AIMessage 的 tool_calls 不动**——模型仍知道"我读过那个文件"，需要时重读。清的是内容，不是记忆。

## 5. 全量压缩：真实计量，90% 兜底

```python
def last_input_tokens(messages):
    for m in reversed(messages):
        if isinstance(m, AIMessage) and m.usage_metadata:
            return m.usage_metadata["input_tokens"]   # 用厂商返回的真实计量

def needs_compaction(messages, released_chars=0):
    last_input = self.last_input_tokens(messages) - released_chars // 4
    return last_input > self.threshold   # 有效窗口（窗口-33K 缓冲）× 90%
```

不用字符数估算上下文——`input_tokens` 包含 system、工具 schema、全部消息，最准。`released_chars // 4` 是修正项：snip 刚释放的量要扣除，防止"刚清完又误判要压"。

压缩由模型生成四要素摘要（目标/已完成/关键决定/待办），对话历史替换为一条带 `metadata.source="compact"` 的 HumanMessage；写 reset 事件落盘（第 6 章）。**摘要为空则压缩失败、历史原样保留**——宁可不动也不丢信息。

## 6. 端到端追踪：长会话的压缩流水线

```
占用 45%：什么都不动（窗口宽裕）
占用 65%：snip 触发（如果缓存冷）→ 旧 read_file 结果变占位符，释放 20K tokens
占用 80%：热覆盖也照清（撑爆更贵）
占用 90%：全量压缩——整个对话历史被模型总结成一条四要素摘要
         （目标/已完成/关键决定/待办），前缀保留，对话替换
```

## 7. 练习

1. 读 `test_context.py` 的 `TestSnipAndMicrocompact`：理解"热缓存 60% 不动 / 75% 照清"的边界用例；
2. 读 `TestTruncate`：理解"截断不丢数据"如何断言（spill 文件读回全文）；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_context.py -q`。

## 8. 小结

五件事共享一个哲学：**能缓存的别动、能不带的别带、必须截的别丢、该清的讲时机、实在不行才全量压缩**。下一章看这些消息如何被持久化到磁盘。
