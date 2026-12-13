"""MCP 集成：stdio JSON-RPC 客户端（假服务器子进程，两种分帧格式，真实进程通信）。"""

import json
import sys
import textwrap

import pytest

from src import mcp

# 假 MCP server：newline-delimited JSON 分帧
NEWLINE_SERVER = textwrap.dedent(
    """
    import json, sys

    def send(msg):
        sys.stdout.write(json.dumps(msg) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        method = req.get("method")
        rid = req.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [
                {"name": "add", "description": "add two numbers", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}
            ]}})
        elif method == "tools/call":
            args = req["params"]["arguments"]
            if req["params"]["name"] == "boom":
                send({"jsonrpc": "2.0", "id": rid, "result": {"isError": True, "content": [{"type": "text", "text": "tool exploded"}]}})
            else:
                total = args["a"] + args["b"]
                send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": str(total)}]}})
    """
)

# 假 MCP server：Content-Length 分帧（请求仍由客户端以 newline JSON 发送，
# 故响应按头部分帧、请求按行解析）
HEADER_SERVER = textwrap.dedent(
    """
    import json, sys

    def send(msg):
        body = json.dumps(msg).encode()
        sys.stdout.write(f"Content-Length: {len(body)}\\r\\n\\r\\n")
        sys.stdout.flush()
        sys.stdout.buffer.write(body)
        sys.stdout.buffer.flush()

    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if req.get("method") == "initialize":
            send({"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2024-11-05", "capabilities": {}}})
        elif req.get("method") == "tools/list":
            send({"jsonrpc": "2.0", "id": req["id"], "result": {"tools": []}})
    """
)


@pytest.fixture
def server_file(tmp_path):
    def _write(script):
        p = tmp_path / "mcp_server.py"
        p.write_text(script)
        return p

    return _write


class TestNewlineFraming:
    def test_initialize_and_list_tools(self, server_file):
        p = server_file(NEWLINE_SERVER)
        client = mcp.MCPClient("t1", sys.executable, [str(p)], timeout=5)
        try:
            result = client.initialize()
            assert "protocolVersion" in result or "capabilities" in result
            tools = client.list_tools()
            assert tools[0]["name"] == "add"
        finally:
            client.close()

    def test_call_tool(self, server_file):
        p = server_file(NEWLINE_SERVER)
        client = mcp.MCPClient("t2", sys.executable, [str(p)], timeout=5)
        try:
            client.initialize()
            assert client.call_tool("add", {"a": 2, "b": 3}) == "5"
        finally:
            client.close()

    def test_is_error_raises(self, server_file):
        p = server_file(NEWLINE_SERVER)
        client = mcp.MCPClient("t3", sys.executable, [str(p)], timeout=5)
        try:
            client.initialize()
            try:
                client.call_tool("boom", {})
            except RuntimeError as e:
                assert "tool exploded" in str(e)
            else:
                raise AssertionError("should raise")
        finally:
            client.close()

    def test_crash_reconnects(self, server_file):
        p = server_file(NEWLINE_SERVER)
        client = mcp.MCPClient("t4", sys.executable, [str(p)], timeout=5)
        try:
            client.initialize()
            client.proc.terminate()
            client.proc.wait()
            # 进程死后自动重连 + 重新握手
            assert client.call_tool("add", {"a": 1, "b": 1}) == "2"
        finally:
            client.close()


class TestHeaderFraming:
    def test_content_length_messages(self, server_file):
        p = server_file(HEADER_SERVER)
        client = mcp.MCPClient("t5", sys.executable, [str(p)], timeout=5)
        try:
            result = client.initialize()
            assert "capabilities" in result
        finally:
            client.close()


class TestToolLoading:
    def test_load_mcp_tools_wraps_schema(self, server_file, cwd, monkeypatch):
        p = server_file(NEWLINE_SERVER)
        (cwd / ".mcp.json").write_text(
            json.dumps({"mcpServers": {"calc": {"command": sys.executable, "args": [str(p)]}}})
        )
        tools = mcp.load_mcp_tools(str(cwd))
        try:
            assert len(tools) == 1
            t = tools[0]
            assert t.name == "mcp_calc_add"
            assert t.deferred
            assert t.input_schema["properties"]["a"]["type"] == "number"
            assert t.execute({"a": 4, "b": 5}) == "9"
        finally:
            for c in mcp._clients:
                c.close()
            mcp._clients.clear()

    def test_no_config_returns_empty(self, cwd):
        assert mcp.load_mcp_tools(str(cwd)) == []

    def test_bad_server_does_not_block(self, cwd, monkeypatch):
        (cwd / ".mcp.json").write_text(
            json.dumps({"mcpServers": {"dead": {"command": "/nonexistent-binary-xyz"}}})
        )
        assert mcp.load_mcp_tools(str(cwd)) == []
