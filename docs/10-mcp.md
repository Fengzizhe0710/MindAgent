# 第十章 MCP 集成：接入外部工具世界

> 本章目标：理解 `src/mcp.py` 的 stdio JSON-RPC 客户端、双格式分帧和韧性设计。
> 配套源码：`src/mcp.py`；测试：`test/test_mcp.py`。

## 1. 从问题开始

内置工具写死只有六个，MCP（Model Context Protocol）让外部进程暴露的工具即插即用。通信方式：**子进程 + stdin/stdout 交换 JSON-RPC 2.0**，每行一个 JSON。

## 2. 加载流程

```
三处配置（用户级 settings / 项目级 settings / .mcp.json）
   ↓ 每服务器
MCPClient._spawn() 启动子进程（stderr 进 ~/.mindagent/logs/mcp-<name>.log）
   ↓ initialize 握手 + initialized 通知
list_tools() 按 nextCursor 分页拿全
   ↓ 包装成 Tool(name="mcp_<服务器>_<工具>")
agent.tools = 内置 + MCP（单服务器失败不阻塞其他）
```

`env` 字段合并进子进程环境——很多服务器靠环境变量传密钥。连接失败的服务器被跳过（构造与握手都在 try 内），不阻塞其余服务器的加载。

MCP 工具默认 deferred：schema 不随请求全量下发，模型用 `tool_search` 按需激活——外部工具再多也不会撑爆工具列表。

## 3. 协议层：自管理缓冲区与双格式分帧

**为什么不用 `select + readline`**：Python 的 stdout 有预读缓冲，select 看 OS 管道、readline 读用户态缓冲，两者状态会脱节（缓冲里有数据时 select 误判"无数据"）。所以改为 `os.read` + 自管理 `_buf`：

```python
def _fill(self, deadline):
    ready = select.select([self.proc.stdout], [], [], 剩余时间)
    if not ready: raise TimeoutError(...)
    self._buf += os.read(self.proc.stdout.fileno(), 65536).decode()

def _readline(self, deadline):      # 不够一行才 _fill
def _read_exact(self, n, deadline):  # 不够 n 字符才 _fill

def _read_message(self, deadline):
    first = self._readline(deadline)
    if first.lower().startswith("content-length:"):
        # LSP 风格：读头部 → 空行 → 按长度读 body
        return json.loads(self._read_exact(length, deadline))
    return json.loads(first)  # 否则就是一行 JSON
```

两种服务器风格（newline JSON / Content-Length 头）一个入口全兼容。

## 4. 韧性三件套

- **超时即杀**：`_request` 超时立即 `terminate()`，不留残留进程；
- **崩溃重连**：`_ensure_alive()` 发现进程已退出就重启并重新握手；
- **退出收尸**：`atexit` 统一 terminate 所有客户端并关闭日志文件。

`_request` 还负责：id 递增配对（响应不错位）、通知跳过（服务器可随时推消息）、协议 error 转异常。

## 5. 端到端追踪：一次 MCP 工具调用

```
模型：mcp_demo_echo({"text": "你好"})
执行：_ensure_alive → tools/call → 按 id 收响应
结果：{"content": [{"type": "text", "text": "ECHO: 你好"}]}
     → 提取 text 块返回（isError 则抛异常，agent 包成 error ToolMessage）
```

闭包默认参数 `c=client, n=d["name"]` 保证每个工具调到自己的服务器——这是 Python 循环里写 lambda 的经典陷阱。

## 6. 练习

1. 读 `test_mcp.py` 的两个假服务器脚本：理解 newline 与 Content-Length 两种分帧各长什么样；
2. 读 `test_crash_reconnects`：理解"进程死后自动重连 + 重新握手"的验证方式；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_mcp.py -q`。

## 7. 小结

MCP 层是"外部工具世界"和"ReAct 循环"之间的翻译官：对外说 JSON-RPC，对内长成普通 Tool。至此，MindAgent 的 agent 相关模块全部讲完——建议回到第 3 章，把整条 ReAct 主线再串一遍。
