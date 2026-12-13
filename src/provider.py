"""模型协议路由：按 config.PROVIDER 选择 OpenAI 兼容或 Anthropic 原生协议。

对外契约与两个适配层完全一致（chat / stream_chat / merge_chunks / ProviderError），
核心代码只见这一个模块，不见具体协议。MIND_PROVIDER=openai（默认）走
openai_adapter；MIND_PROVIDER=anthropic 走 anthropic_adapter（需 ANTHROPIC_API_KEY）。
"""

from typing import Any

from . import config
from .openai_adapter import ProviderError  # 统一错误类型：两协议共用同一归一化异常


def _module() -> Any:
    name = config.PROVIDER
    if name == "anthropic":
        from . import anthropic_adapter

        return anthropic_adapter
    if name == "openai":
        from . import openai_adapter

        return openai_adapter
    raise ValueError(f"未知 PROVIDER：{name}（可选 openai / anthropic）")


def chat(*args: Any, **kwargs: Any) -> Any:
    return _module().chat(*args, **kwargs)


def stream_chat(*args: Any, **kwargs: Any) -> Any:
    return _module().stream_chat(*args, **kwargs)


def merge_chunks(*args: Any, **kwargs: Any) -> Any:
    return _module().merge_chunks(*args, **kwargs)
