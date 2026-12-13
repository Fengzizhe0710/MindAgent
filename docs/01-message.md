# 第一章 消息系统与协议适配：一条消息的一生

> 本章是全书的地基，也是最细的一章。Agent 的全部工作就是"和模型来回传消息"，所以第一个问题是：**一条消息到底长什么样？**
>
> 分四层讲：先定义我们自己的消息系统（`src/message.py`），再解剖 OpenAI 与 Anthropic 两种厂商方言的完整 JSON，然后看两个适配层如何做双向翻译（`src/openai_adapter.py` / `src/anthropic_adapter.py`），最后看协议路由（`src/provider.py`）。
>
> 读完后你应该能做到：拿到一段对话，手工写出它在三种格式下的样子。

## 1. 从问题开始

最朴素的做法：直接用 OpenAI 的 JSON 结构当内部格式。但会立刻遇到三个问题：

1. **厂商格式各不相同**——角色名、内容结构、工具调用字段，每家都不一样（第 3、4 节会看到差别有多大）；
2. **核心逻辑被污染**——如果 ReAct 循环里全是 `msg["choices"][0]["message"]`，换一家厂商就要把核心代码改一遍；
3. **有些信息厂商格式放不下**——"这条消息是上下文注入的还是用户真说的"、"这个工具结果执行失败了"——这些是 agent 框架的元信息，厂商根本不关心。

解法：定义一套**自己的消息系统**（"世界语"），核心代码只讲它；厂商差异关在独立的翻译层。这就是 `src/message.py`。

## 2. 自有消息系统：四种角色 + 内容块

### 2.1 类层次

```python
@dataclass
class BaseMessage:
    content: str | list[ContentBlock] = ""     # 文本 或 内容块列表
    name: str | None = None                    # 来源名（工具名等）
    id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)  # 框架元信息栖息地

    type: ClassVar[str] = "base"               # 序列化时的判别字段

class SystemMessage(BaseMessage): type = "system"
class HumanMessage(BaseMessage):  type = "human"
class AIMessage(BaseMessage):     type = "ai"      # + tool_calls / invalid_tool_calls / usage / response_metadata
class ToolMessage(BaseMessage):   type = "tool"    # + tool_call_id / status / artifact
```

角色即类型。四种角色对应 agent 世界里的四种发言者：开发者（system）、用户（human）、模型（ai）、工具（tool）。

### 2.2 四个从实践中长出来的关键字段

| 字段 | 为什么必须有 |
|---|---|
| `metadata` | agent 框架的元信息栖息地：`source="context"`（日期/AGENTS.md 注入）、`"memory"`（记忆召回）、`"compact"`（压缩摘要）。区分"用户真说的"和"系统喂的"，全靠它 |
| `AIMessage.invalid_tool_calls` | 模型把参数 JSON 写坏时：**不丢、不执行、不静默塞 `{}`**——原样保留（含错误描述），由 agent 包成错误消息回喂，模型自我修正 |
| `ToolMessage.status` | 工具结果是成功还是失败——出错时适配层加 `ERROR:` 前缀或 `is_error` 标记，模型一眼识别 |
| `ToolMessage.artifact` | 结果里"给程序用、不发给模型"的部分（如子 Agent 的结构化产出）。翻译层直接忽略 |

### 2.3 内容块：取两家并集

`content` 可以是纯字符串，也可以是块列表（多模态、推理等）。块用 TypedDict、`type` 字段判别：

```python
ContentBlock = text | reasoning | refusal
             | image | audio | video | file        # 媒体四态：url/base64/file_id/path
             | text-plain | non_standard           # 兼容与扩展
```

三个设计细节：

- **媒体四态 source**：图片、音频、视频、文件共用一个结构，加新模态只是多一个 MIME 值。`path` 是我们加的——agent 场景里"看看 ./a.png"是刚需，翻译层负责读文件编码；
- **reasoning 块带 `extras`**：Anthropic 的 thinking 块回传时必须带原 `signature`（第 4.4 节），`extras` 就是给它准备的；
- **`text` 属性**：所有角色统一提供 `.text`（把 text 块拼起来），上层永远不用关心 content 是字符串还是块列表。

### 2.4 序列化：`to_dict()` / `from_dict()`

```python
>>> m = HumanMessage("帮我看看项目结构", metadata={"source": "context"})
>>> m.to_dict()
{"type": "human", "content": "帮我看看项目结构", "metadata": {"source": "context"}}
>>> BaseMessage.from_dict(_).text
"帮我看看项目结构"
```

这是会话持久化（第 6 章）的地基——JSONL 事件日志里存的就是这个 dict。`artifact` 只在可 JSON 序列化时保留（它本来就不发给模型）。

## 3. OpenAI 方言解剖

OpenAI Chat Completions 是目前事实标准（多数兼容端点都模仿它）。逐个看清它的结构，适配层才有对照物。

### 3.1 请求实例

```json
{
  "model": "gpt-4o",
  "max_completion_tokens": 4096,
  "messages": [
    { "role": "system", "content": "You are MindAgent." },
    { "role": "user", "content": [
      { "type": "text", "text": "这张图里是什么？顺便查下现在时间" },
      { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0..." } }
    ]}
  ],
  "tools": [
    { "type": "function", "function": {
      "name": "get_current_time",
      "description": "获取当前日期和时间",
      "parameters": { "type": "object", "properties": {} }
    }}
  ]
}
```

三个观察：**system 也是消息数组里的一条**；内容是 parts 数组（text/image_url/input_audio/file 按类型分 part）；工具定义是独立参数，不进消息。

### 3.2 工具调用：assistant 的独立字段

```json
{ "role": "assistant", "content": "我先查一下时间。",
  "tool_calls": [
    { "id": "call_9f3a", "type": "function",
      "function": { "name": "get_current_time", "arguments": "{}" } }
  ]}
```

**参数是 JSON 字符串，不是对象**——`arguments` 要 `json.loads` 才能用；模型偶尔生成非法 JSON，解析必须容错（我们的解法就是 `invalid_tool_calls`）。

### 3.3 工具结果：独立的 tool 角色

```json
{ "role": "assistant", "content": "我先查一下时间。", "tool_calls": [ /* 同上 */ ] }
{ "role": "tool", "tool_call_id": "call_9f3a", "content": "2026-12-08 21:30:00" }
```

**硬约束**：`tool` 消息必须紧跟在携带对应 `tool_calls` 的 assistant 消息之后。配错对或缺结果，API 直接 400。这条约束会反复出现在我们的设计里（比如子目录 AGENTS.md 为什么攒到最后统一注入——见第 3 章）。

### 3.4 响应与流式

```json
{ "choices": [{
    "message": { "role": "assistant", "content": "..." },
    "finish_reason": "tool_calls"
  }],
  "usage": { "prompt_tokens": 1520, "completion_tokens: 24,
             "prompt_tokens_details": { "cached_tokens": 1180 } }
}
```

- `finish_reason`：`stop` / `length` / `tool_calls` / `content_filter`；
- `cached_tokens`：命中的前缀缓存 token 数（计费打折，第 5 章展开）。

流式（`stream=true`）时响应变成一串串 chunk，每个只带**增量**：

```jsonc
{ "choices": [{ "delta": { "role": "assistant", "content": "我" } }] }
{ "choices": [{ "delta": { "content": "先查" } }] }
{ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_9f3a",
      "function": { "name": "get_current_time", "arguments": "" } }] } }] }
{ "choices": [{ "delta": { "tool_calls": [{ "index": 0,
      "function": { "arguments": "{\"zone\": \"Asia" } }] } }] }
{ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }] }
```

工具调用的参数 JSON 也是**分片**到达的——按 `index` 归拢拼接（第 5.3 节的合并算法）；最后一个 chunk 给 `finish_reason` 和（若开 `include_usage`）用量。

### 3.5 多轮消息数组的生长

```jsonc
// 第 1 轮：只有 system + user
[system, user("查下时间")]

// 模型回了 tool_calls → 第 2 轮追加两条：
[system, user("查下时间"),
 assistant(content="我先查一下", tool_calls=[call_9f3a]),   // ① 原样放回
 tool(tool_call_id=call_9f3a, content="21:30")]             // ② 结果对号入座

// 模型再回答 → 历史继续长：
[..., assistant("现在是 21:30")]                             // ③ 最终回答入历史
```

三条生长规则：**模型的每条回复原样放回、工具结果紧随其后、新内容只追加不改旧**。所有厂商的消息历史都服从这个模式，只是载体不同。

## 4. Anthropic 方言解剖

Anthropic Messages API 是另一套思路：**内容块（content block）模型**。差异是根本性的。

### 4.1 顶层参数：system 不在消息里

```json
{
  "model": "claude-opus-4-6",
  "max_tokens": 4096,                  // 必填！
  "system": "You are MindAgent.",      // 顶层参数，不是消息
  "messages": [ /* 只有 user / assistant 两种角色！ */ ],
  "tools": [
    { "name": "get_current_time", "description": "获取当前日期和时间",
      "input_schema": { "type": "object", "properties": {} } }
  ]
}
```

角色只有 `user` / `assistant` 两种；`max_tokens` 必填；工具定义更扁平。

### 4.2 内容块：一切皆是 block

| block | 谁发的 | 作用 |
|---|---|---|
| `text` | 双方 | 普通文本 |
| `image` / `document` | user | 媒体（`source` 内嵌 base64 或 url） |
| `tool_use` | assistant | 调用工具：`id` + `name` + `input`（**已解析的对象**） |
| `tool_result` | user | 结果：`tool_use_id` 对号 + `content` + `is_error` |
| `thinking` | assistant | 推理块，带 `signature`，**回传时必须原样带上** |

### 4.3 同一段对话的两种形态（并排看）

```json
{
  "model": "claude-opus-4-6",
  "max_tokens": 4096,
  "system": "You are MindAgent.",
  "messages": [
    { "role": "user", "content": [
      { "type": "text", "text": "这张图里是什么？顺便查下现在时间" },
      { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "iVBORw0..." } }
    ]},
    { "role": "assistant", "content": [
      { "type": "text", "text": "我先查一下时间。" },
      { "type": "tool_use", "id": "toolu_01Xy", "name": "get_current_time", "input": {} }
    ]},
    { "role": "user", "content": [
      { "type": "tool_result", "tool_use_id": "toolu_01Xy", "content": "2026-12-08 21:30:00" }
    ]}
  ]
}
```

和 3.5 的 OpenAI 版本逐条对比：

- OpenAI 的工具调用在消息的**独立字段**（`tool_calls`），Anthropic 混在 **content 数组里**（`tool_use` 块）；
- OpenAI 的工具结果是**一条独立消息**（`role: "tool"`），Anthropic 是 **user 消息里的一个块**（`tool_result`）；
- OpenAI 参数是 **JSON 字符串**，Anthropic 的 `input` 是**已解析的对象**。

### 4.4 响应、缓存与 thinking 回传

```json
{
  "role": "assistant",
  "content": [
    { "type": "text", "text": "现在是 21:30。" },
    { "type": "tool_use", "id": "toolu_01Xy", "name": "get_current_time", "input": {} }
  ],
  "stop_reason": "tool_use",
  "usage": { "input_tokens": 1518, "output_tokens": 22,
             "cache_read_input_tokens": 1200, "cache_creation_input_tokens": 300 }
}
```

- `stop_reason`：`end_turn` / `tool_use` / `max_tokens` / `stop_sequence` / `refusal`；
- 缓存字段完全不同：`cache_read_input_tokens`（读 0.1× 价）/ `cache_creation_input_tokens`（写 1.25× 价）；
- **thinking 块回传时必须带原 `signature`**，否则 API 拒绝——这就是我们的 `ReasoningContentBlock.extras` 的用途。

### 4.5 流式：事件序列而非 chunk 数组

```
message_start           → {message: {role, usage}}
content_block_start     → {index: 0, content_block: {type: "text"}}
content_block_delta     → {index: 0, delta: {type: "text_delta", text: "我"}}
content_block_stop
content_block_start     → {index: 1, content_block: {type: "tool_use", name, id}}
content_block_delta     → {index: 1, delta: {type: "input_json_delta", partial_json: "{\"zo"}}
content_block_stop
message_delta           → {delta: {stop_reason}, usage}
message_stop
```

与 OpenAI 的"delta 大杂烩"相比，Anthropic 把**块类型和增量类型都显式化了**——翻译层要分别处理（第 6 节）。

## 5. 双向映射与 OpenAI 适配层

### 5.1 映射总表

| 我们的类型 | → OpenAI | → Anthropic |
|---|---|---|
| `SystemMessage` | 首条 `role: "system"` 消息 | 顶层 `system` 参数（多条合并） |
| `HumanMessage` | `role: "user"`（parts 数组） | `role: "user"`（blocks 数组） |
| `AIMessage.tool_calls` | assistant 的 `tool_calls`（`json.dumps`） | content 里插 `tool_use` 块（args 直接作 input） |
| `AIMessage.invalid_tool_calls` | 同样进 `tool_calls`，arguments 原样透传 | 不存在（input 必为对象） |
| `ToolMessage` | 独立 `role: "tool"` 消息 | **合并进一条 user 消息**的 `tool_result` 块 |
| `status="error"` | 内容加 `ERROR: ` 前缀 | `is_error: true` |
| `ImageContentBlock` | `{type:"image_url", image_url:{url}}` | `{type:"image", source:{type:"base64",...}}` |
| `ReasoningContentBlock` | 丢弃（无等价物） | `thinking` 块（extras.signature 回传） |
| `artifact` / `metadata` | 忽略（不发模型） | 忽略 |

读法：左边是稳定的世界语，右边两列是方言。翻译层的工作就是保证左边永远不泄露右边。

### 5.2 出站与入站（`src/openai_adapter.py`）

出站 `to_openai_messages` 按角色翻译；两个易踩的坑：

- **invalid_tool_calls 也要带上**：参数写坏的调用以原始字符串透传 `arguments`，否则后面的 ToolMessage 和 tool_call_id 对不上，API 直接拒绝；
- **媒体内容降级**：OpenAI 的 tool 消息只收文本，图片/音频要拆成紧随的一条 user 消息。

入站 `_from_openai_completion` 把响应翻回 AIMessage：`tool_calls` 逐个 `json.loads` 参数（失败进 `invalid_tool_calls`）、usage 归一化（OpenAI 的 cached_tokens 与 DeepSeek 的 prompt_cache_hit_tokens 都映射到 `input_token_details.cache_read`）。

### 5.3 流式合并：`merge_chunks`

```python
slots: dict[int, dict] = {}      # index → {id, name, args 字符串}
for chunk in chunks:
    content_parts.append(chunk.text)                  # 文本拼接
    for tc in chunk.tool_call_chunks:
        slot = slots.setdefault(tc["index"], ...)
        slot["args"] += tc.get("args", "")             # 参数按 index 拼接
# 最后统一 json.loads；失败的进 invalid_tool_calls（不是丢弃！）
```

核心就一句：**文本直接拼，工具调用按 index 槽位聚合后再解析**。这保证了流式与非流式得到完全一致的 AIMessage——上层不需要知道消息是不是流式来的。

### 5.4 错误归一化：`ProviderError`

核心代码只见 `ProviderError(message, status, retryable)`，不见 SDK 异常。规则：**网络层错误、408、429、5xx 可重试；4xx 是请求本身的问题，重试无用**。Agent 的重试纪律（第 3 章）建立在这个判定上。

## 6. Anthropic 适配层

`src/anthropic_adapter.py` 与 openai_adapter 对外契约完全对齐，翻译时处理三类 Anthropic 特有的约束。

### 6.1 system 提取与消息交替

```python
system, rest = _split_system(messages)   # 顶层参数（多条 SystemMessage 用空行拼接）
params["system"] = system
params["messages"] = to_anthropic_messages(rest)
```

### 6.2 连续 ToolMessage 的合并

Anthropic 要求 user/assistant 严格交替，所以连续的 ToolMessage 必须**合并为一条 user 消息**（多个 tool_result 块）：

```python
pending_results = []
for msg in messages:
    if isinstance(msg, ToolMessage):
        pending_results.append(_tool_to_block(msg))
        continue
    flush()  # 遇到非 ToolMessage 时合并落一条 user 消息
flush()
```

实现细节：flush 时 append `list(pending_results)` **副本**再 clear——直接 append 原列表会被 clear 掏空（这是开发时真踩过的 bug，文档里记一笔）。

### 6.3 tool_use 与 tool_result

- 出站：assistant 的 tool_calls → content 里的 `tool_use` 块（args dict 直接作 input，不再 JSON 序列化）；
- 入站：`input` 已是对象 → 没有参数解析失败，**invalid_tool_calls 恒为空**；
- tool_result 的 content：单文本块用简写字符串，多块保留数组；`status="error"` → `is_error: true`。

### 6.4 流式事件翻译

只有携带增量信息的事件才产出 chunk：

| 事件 | 产出 |
|---|---|
| `message_start` | 初始 usage + model |
| `content_block_start`（tool_use） | ToolCallChunk{index, id, name} |
| `content_block_delta`（text_delta） | 文本增量 |
| `content_block_delta`（input_json_delta） | ToolCallChunk{index, args=partial_json} |
| `message_delta` | stop_reason + 终值 usage |
| 其他 | None |

工具调用在 block_start 时拿到 id/name，在 delta 里拼 args——与 OpenAI 的 index 槽位协议殊途同归，所以 **merge_chunks 直接复用 openai_adapter 的**。这是"世界语"设计的回报：流式合并算法只写一遍。

## 7. 协议路由：`src/provider.py`

```python
def _module():
    if config.PROVIDER == "anthropic":
        from . import anthropic_adapter
        return anthropic_adapter
    from . import openai_adapter
    return openai_adapter

def chat(*a, **kw): return _module().chat(*a, **kw)
def stream_chat(*a, **kw): return _module().stream_chat(*a, **kw)
def merge_chunks(*a, **kw): return _module().merge_chunks(*a, **kw)
```

agent/permissions 里只写 `from . import provider as model`，换协议只是配置的事（`MIND_PROVIDER=anthropic`）。路由存在的意义：**证明"核心循环只依赖四个契约（chat/stream_chat/merge_chunks/ProviderError）"这个抽象是对的**——新增协议只是再写一个翻译层。

## 8. 端到端追踪：一条消息的一生

把"用户问时间，模型调工具"这条链路完整走一遍（三种格式对照）：

```
用户输入 → HumanMessage("查下时间")
           ├─ OpenAI：{role:"user", content:"查下时间"}
           └─ Anthropic：{role:"user", content:"查下时间"}
模型回复 → AIMessage(tool_calls=[{name:"get_current_time", args:{}, id:"call_1"}])
           ├─ OpenAI：assistant.tool_calls[0].function.arguments = "{}"（字符串）
           └─ Anthropic：content[1] = {type:"tool_use", id:"toolu_1", input:{}}（对象）
工具结果 → ToolMessage("2026-12-08", tool_call_id="call_1")
           ├─ OpenAI：{role:"tool", tool_call_id:"call_1", content:"2026-12-08"}
           └─ Anthropic：user 消息里的 {type:"tool_result", tool_use_id:"toolu_1", ...}
最终回答 → AIMessage("现在是 21:30") → 入历史
```

## 9. 练习

1. **手工翻译**：取一段两轮对话（含一次工具调用），分别写出它在 OpenAI 和 Anthropic 格式下的完整 messages 数组，然后用 `openai_adapter.to_openai_messages` 和 `anthropic_adapter.to_anthropic_messages` 验证。
2. **跑窄测试**：`.venv/bin/python -m pytest test/test_message.py test/test_openai_adapter.py test/test_anthropic_adapter.py test/test_provider.py -q`。
3. **流式拼装**：读 `test_anthropic_adapter.py` 的 `_stream_events`，理解工具调用如何分片到达、merge 后如何还原。

## 10. 小结

- **两种厂商格式是平行的方言**，没有任何一方是另一方的超集——所以自有超集 + 翻译层是唯一不被绑架、也不双倍付费的路；
- 四种消息 + 内容块 + metadata/invalid_tool_calls/artifact，承载了框架的全部元信息需求；
- 流式与非流式殊途同归（merge_chunks 共用），错误与用量归一化（ProviderError / UsageMetadata）；
- 一切由此生长：工具（第 2 章）、循环（第 3 章）、持久化（第 6 章）。
