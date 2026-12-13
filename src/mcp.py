"""MCP 集成：通过 stdio JSON-RPC 接入 MCP 工具服务器。

配置：~/.mindagent/settings.json、<cwd>/.mindagent/settings.json、<cwd>/.mcp.json 的
{"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}（后读覆盖先读）。
每个服务器的工具包装为 mcp_<server>_<tool>，schema 透传，execute 走 tools/call。
连接在加载时建立，atexit 统一关闭；无配置则零开销。
"""

import atexit
import json
import os
import select
import subprocess
import threading
import time
from typing import Any

from .tool import Tool


class MCPClient:
    """单个 MCP 服务器的 stdio 客户端（initialize → tools/list → tools/call）。

    分帧：同时支持 newline-delimited JSON 与 Content-Length 头两种格式。
    韧性：超时立即终止子进程；进程崩溃后下次调用自动重连并重新握手。
    日志：stderr 重定向到 ~/.mindagent/logs/mcp-<server>.log，不丢服务器日志。
    """

    def __init__(self, name: str, command: str, args: list[str], *, env: dict[str, str] | None = None, timeout: float = 15):
        self.name = name
        self.command = command
        self.args = args
        self.env = env or {}
        self.timeout = timeout
        self._id = 0
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()  # 子 agent 并行时共享 client：id 配对与响应读取必须串行
        self._spawn()

    def _spawn(self) -> None:
        log_dir = os.path.join(os.path.expanduser("~"), ".mindagent", "logs")
        os.makedirs(log_dir, exist_ok=True)
        self._log = open(os.path.join(log_dir, f"mcp-{self.name}.log"), "a", encoding="utf-8")
        self.proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            env={**os.environ, **self.env},  # env 注入：服务器常靠环境变量传 key
        )
        self._buf = ""  # 自管理读缓冲：select 与缓冲区状态保持一致，不用 Python 的预读

    def _ensure_alive(self) -> None:
        """进程已退出则重启并重新 initialize（崩溃自动重连）。"""
        if self.proc is None or self.proc.poll() is not None:
            self._spawn()
            self.initialize()

    # ---- 分帧读取：newline JSON 与 Content-Length 双格式 ----

    def _fill(self, deadline: float) -> None:
        ready, _, _ = select.select([self.proc.stdout], [], [], max(0, deadline - time.time()))
        if not ready:
            raise TimeoutError("MCP read timed out")
        chunk = os.read(self.proc.stdout.fileno(), 65536)
        if not chunk:
            raise RuntimeError("MCP server closed connection")
        self._buf += chunk.decode("utf-8", errors="replace")

    def _readline(self, deadline: float) -> str:
        while "\n" not in self._buf:
            self._fill(deadline)
        line, self._buf = self._buf.split("\n", 1)
        return line + "\n"

    def _read_exact(self, n: int, deadline: float) -> str:
        while len(self._buf) < n:
            self._fill(deadline)
        result, self._buf = self._buf[:n], self._buf[n:]
        return result

    def _read_message(self, deadline: float) -> dict[str, Any]:
        first = self._readline(deadline)
        if first.lower().startswith("content-length:"):
            length = int(first.split(":", 1)[1].strip())
            while True:  # 头部结束的空行
                line = self._readline(deadline)
                if line in ("\r\n", "\n"):
                    break
            return json.loads(self._read_exact(length, deadline))
        return json.loads(first)

    def _send(self, payload: dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:  # 同一 client 的请求串行化，防止并行调用时 id 冲突/响应错位
            self._id += 1
            self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
            deadline = time.time() + self.timeout
            try:
                while True:
                    msg = self._read_message(deadline)
                    if msg.get("id") != self._id:
                        continue  # 跳过通知与不相关响应
                    if "error" in msg:
                        raise RuntimeError(str(msg["error"]))
                    return msg.get("result", {})
            except TimeoutError:
                self.proc.terminate()  # 超时不留残留进程，下次调用走重连
                raise TimeoutError(f"MCP request timed out: {method}")

    def initialize(self) -> dict[str, Any]:
        result = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mindagent", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        """tools/list 支持 cursor 分页：循环取完所有页。"""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, args: dict[str, Any]) -> str:
        self._ensure_alive()
        result = self._request("tools/call", {"name": name, "arguments": args})
        parts = [
            block.get("text", "")
            for block in result.get("content", [])
            if block.get("type") == "text"
        ]
        if result.get("isError"):
            raise RuntimeError("\n".join(parts) or "MCP tool error")
        return "\n".join(parts) or json.dumps(result, ensure_ascii=False)

    def close(self) -> None:
        try:
            if self.proc:
                self.proc.terminate()
            self._log.close()
        except OSError:
            pass


_clients: list[MCPClient] = []


def _load_server_configs(cwd: str) -> dict[str, dict]:
    """三处配置来源（后读覆盖先读）：
    ~/.mindagent/settings.json → <cwd>/.mindagent/settings.json → <cwd>/.mcp.json。
    """
    merged: dict[str, dict] = {}
    for path in (
        os.path.join(os.path.expanduser("~"), ".mindagent", "settings.json"),
        os.path.join(cwd, ".mindagent", "settings.json"),
        os.path.join(cwd, ".mcp.json"),
    ):
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for name, conf in raw.get("mcpServers", {}).items():
            if isinstance(conf, dict) and "command" in conf:
                merged[name] = conf
    return merged


def load_mcp_tools(cwd: str) -> list[Tool]:
    """读取各配置来源，把各服务器的工具包装为本项目 Tool。"""
    servers = _load_server_configs(cwd)

    tools: list[Tool] = []
    for server_name, conf in servers.items():
        try:
            client = MCPClient(server_name, conf["command"], conf.get("args", []), env=conf.get("env"))
            client.initialize()
            defs = client.list_tools()
        except Exception as e:
            print(f"[mcp] Failed to connect to '{server_name}': {e}", flush=True)
            try:
                client.close()  # type: ignore[possibly-undefined]
            except Exception:
                pass
            continue  # 单个服务器连不上不阻塞启动
        print(f"[mcp] Connected to '{server_name}' — {len(defs)} tools", flush=True)
        _clients.append(client)
        for d in defs:
            tools.append(
                Tool(
                    name=f"mcp_{server_name}_{d['name']}",
                    description=d.get("description", ""),
                    input_schema=d.get("inputSchema", {"type": "object", "properties": {}}),
                    execute=lambda args, c=client, n=d["name"]: c.call_tool(n, args),
                    deferred=True,  # MCP 工具可能很多：默认延迟加载，tool_search 按需激活
                )
            )
    return tools


@atexit.register
def _close_all() -> None:
    for client in _clients:
        client.close()
