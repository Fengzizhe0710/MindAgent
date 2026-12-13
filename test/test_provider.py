"""协议路由：config.PROVIDER 选择 openai 兼容或 anthropic 原生，错误类型统一。"""

from src import config, provider


class TestRouting:
    def test_default_openai(self, monkeypatch):
        monkeypatch.setattr(config, "PROVIDER", "openai")
        from src import openai_adapter

        called = {}
        monkeypatch.setattr(openai_adapter, "chat", lambda *a, **k: called.update(m="openai") or "r")
        assert provider.chat([]) == "r"
        assert called["m"] == "openai"

    def test_anthropic_route(self, monkeypatch):
        monkeypatch.setattr(config, "PROVIDER", "anthropic")
        from src import anthropic_adapter

        monkeypatch.setattr(anthropic_adapter, "chat", lambda *a, **k: "from-anthropic")
        assert provider.chat([]) == "from-anthropic"

    def test_unknown_provider_raises(self, monkeypatch):
        monkeypatch.setattr(config, "PROVIDER", "gemini")
        try:
            provider.chat([])
        except ValueError as e:
            assert "未知 PROVIDER" in str(e)
        else:
            raise AssertionError("should raise")

    def test_merge_chunks_delegates(self, monkeypatch):
        monkeypatch.setattr(config, "PROVIDER", "openai")
        from src import openai_adapter

        monkeypatch.setattr(openai_adapter, "merge_chunks", lambda chunks: "merged")
        assert provider.merge_chunks([1, 2]) == "merged"


class TestUnifiedError:
    def test_provider_error_shared(self):
        from src.openai_adapter import ProviderError as OpenAIErr

        assert provider.ProviderError is OpenAIErr
        assert provider.ProviderError("x", status=500, retryable=True).retryable
