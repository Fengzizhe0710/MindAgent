"""fetch_url 工具：本地 HTTP server 驱动的确定性测试（不依赖外网）。"""

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import tool


@pytest.fixture
def http_server():
    """按路径返回固定响应的本地 server。/html /json /text /error /slow /empty"""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            routes = {
                "/html": (
                    200,
                    "text/html",
                    "<html><head><style>body{color:red}</style><script>evil()</script></head>"
                    "<body><h1>Firecracker</h1><p>microVM &amp; fast &nbsp;boot</p>"
                    "<p>line2</p><p>line3</p></body></html>",
                ),
                "/json": (200, "application/json", '{"name": "gVisor", "kind": "sandbox"}'),
                "/text": (200, "text/plain", "plain body"),
                "/error": (404, "text/plain", "not found"),
                "/empty": (200, "text/plain", ""),
            }
            if self.path == "/slow":
                time.sleep(2)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"slow")
                return
            status, ctype, body = routes.get(self.path, (404, "text/plain", "nope"))
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


class TestFetchUrl:
    def test_html_stripped(self, http_server):
        out = tool._fetch_url({"url": f"{http_server}/html"})
        assert "Firecracker" in out
        assert "microVM & fast" in out  # 实体还原
        assert "evil()" not in out and "color:red" not in out  # script/style 整块删
        assert "<h1>" not in out and "<p>" not in out

    def test_json_passthrough(self, http_server):
        out = tool._fetch_url({"url": f"{http_server}/json"})
        assert '"gVisor"' in out and '"sandbox"' in out

    def test_http_error_returns_text(self, http_server):
        out = tool._fetch_url({"url": f"{http_server}/error"})
        assert out.startswith("HTTP error: 404")

    def test_max_length_truncation(self, http_server):
        out = tool._fetch_url({"url": f"{http_server}/html", "max_length": 30})
        assert "[... truncated at 30 characters]" in out

    def test_empty_response(self, http_server):
        assert tool._fetch_url({"url": f"{http_server}/empty"}) == "(empty response)"

    def test_network_error_returns_text(self, monkeypatch):
        # 本机环境可能有 HTTP 代理（含 macOS 系统级，trust_env 会读到）：
        # 注入 trust_env=False 强制直连，确保 127.0.0.1:1 触发连接错误
        import httpx

        real_client = httpx.Client

        def direct_client(*a, **kw):
            kw["trust_env"] = False
            return real_client(*a, **kw)

        monkeypatch.setattr(httpx, "Client", direct_client)
        out = tool._fetch_url({"url": "http://127.0.0.1:1/nothing"})
        assert out.startswith("Error fetching")

    def test_timeout_returns_text(self, http_server, monkeypatch):
        # 缩短客户端超时以测超时分支（默认 30s，测试注入 0.1s）
        import httpx

        real_client = httpx.Client

        def fast_client(*a, **kw):
            kw["timeout"] = 0.1
            return real_client(*a, **kw)

        monkeypatch.setattr(httpx, "Client", fast_client)
        out = tool._fetch_url({"url": f"{http_server}/slow"})
        assert "timed out" in out


class TestRegistration:
    def test_registered_deferred(self):
        t = tool.get_tool("fetch_url")
        assert t is not None and t.deferred

    def test_readonly_includes_fetch(self):
        from src.permissions import READ_TOOLS

        assert "fetch_url" in READ_TOOLS
