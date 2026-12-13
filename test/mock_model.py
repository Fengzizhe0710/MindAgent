"""可编排的假模型：chat / stream_chat / merge_chunks 全覆盖，离线可重复。

用法：
    model = ScriptedModel()
    model.push_text("最终回答")
    model.push_tool_call("read_file", {"file_path": "a.py"}, id="t1")
    model.install()          # 替换 src.agent 的 model 引用
    ... 跑真实 agent 代码 ...
    model.uninstall()        # 恢复原引用
"""

from src.agent import model as _adapter
from src.message import AIMessage, AIMessageChunk


class ScriptedModel:
    def __init__(self):
        self._responses: list[AIMessage] = []
        self._original = None

    def push(self, message: AIMessage) -> None:
        self._responses.append(message)

    def push_text(self, text: str) -> None:
        self.push(AIMessage(content=text, usage_metadata=None))

    def push_tool_call(self, name: str, args: dict, *, id: str = "t1") -> None:
        self.push(
            AIMessage(
                content="",
                tool_calls=[{"type": "tool_call", "name": name, "args": args, "id": id}],
                usage_metadata=None,
            )
        )

    def push_invalid_tool_call(self, name: str, raw_args: str, *, id: str = "bad1") -> None:
        self.push(
            AIMessage(
                content="",
                invalid_tool_calls=[{
                    "type": "invalid_tool_call", "name": name,
                    "args": raw_args, "error": "JSON parse error", "id": id,
                }],
                usage_metadata=None,
            )
        )

    def install(self) -> None:
        self._original = (_adapter.chat, _adapter.stream_chat, _adapter.merge_chunks)
        responses = self._responses

        def chat(*args, **kwargs):
            assert responses, "ScriptedModel 的响应队列已空（测试场景没编够）"
            return responses.pop(0)

        def stream_chat(*args, **kwargs):
            assert responses, "ScriptedModel 的响应队列已空（测试场景没编够）"
            ai = responses.pop(0)
            return iter([AIMessageChunk(content=ai.text)])

        def merge_chunks(chunks):
            text = "".join(c.content for c in chunks)
            return AIMessage(content=text, usage_metadata=None)

        _adapter.chat = chat
        _adapter.stream_chat = stream_chat
        _adapter.merge_chunks = merge_chunks

    def uninstall(self) -> None:
        if self._original:
            _adapter.chat, _adapter.stream_chat, _adapter.merge_chunks = self._original
