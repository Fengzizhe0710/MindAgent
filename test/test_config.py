"""配置：.env/环境变量覆盖、类型转换、CLI init 覆盖。"""

import pytest

from src import config


class TestEnvOverride:
    def test_env_beats_default(self, monkeypatch):
        monkeypatch.setattr(config, "MODEL", config._env("MIND_MODEL", "x"))
        monkeypatch.setenv("MIND_MODEL", "my-model")
        assert config._env("MIND_MODEL", "x") == "my-model"

    def test_type_conversion(self, monkeypatch):
        monkeypatch.setenv("MIND_TEST_INT", "42")
        assert config._env("MIND_TEST_INT", 0) == 42
        monkeypatch.setenv("MIND_TEST_FLOAT", "0.5")
        assert config._env("MIND_TEST_FLOAT", 0.0) == 0.5

    def test_missing_uses_default(self, monkeypatch):
        monkeypatch.delenv("MIND_DEFINITELY_MISSING", raising=False)
        assert config._env("MIND_DEFINITELY_MISSING", 7) == 7


class TestInit:
    def test_cli_overrides(self):
        saved = config.MODEL
        try:
            config.init(MODEL="override-model")
            assert config.MODEL == "override-model"
        finally:
            config.init(MODEL=saved)

    def test_none_ignored(self):
        before = config.MODEL
        config.init(MODEL=None)
        assert config.MODEL == before

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            config.init(NO_SUCH_KEY=1)

    def test_derived_buffer_recomputed_on_init(self):
        saved = (config.OUTPUT_RESERVE, config.SAFETY_MARGIN, config.OUTPUT_BUFFER)
        try:
            config.init(OUTPUT_RESERVE=100, SAFETY_MARGIN=50)
            assert config.OUTPUT_BUFFER == 150
        finally:
            config.init(OUTPUT_RESERVE=saved[0], SAFETY_MARGIN=saved[1])
            assert config.OUTPUT_BUFFER == saved[2]


class TestWindows:
    def test_known_models_registered(self):
        for m in ("gpt-4o", "deepseek-flash", "claude-opus-4-6", "kimi-k3", "glm-4.7"):
            assert m in config.MODEL_WINDOWS and config.MODEL_WINDOWS[m] > 0

    def test_buffer_is_sum(self):
        assert config.OUTPUT_BUFFER == config.OUTPUT_RESERVE + config.SAFETY_MARGIN
