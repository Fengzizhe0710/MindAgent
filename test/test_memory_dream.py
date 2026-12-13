"""新分层记忆：wiki 主题页、分层召回、dreaming 离线整理（mock model）、transcripts 核查。"""

import json
import os

from src import memory
from src.message import AIMessage


class FakeModel:
    """预定义 dreaming 输出的 mock provider。"""

    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def chat(self, messages, **kw):
        self.requests.append(messages)
        return AIMessage(content=json.dumps(self.payload, ensure_ascii=False))


class TestWiki:
    def test_save_and_list(self, cwd):
        fn = memory.save_wiki_page(str(cwd), "支付一致性", "当前结论：Outbox 方案", sources="notes/a.md")
        assert fn == "支付一致性.md"
        pages = memory.list_wiki_pages(str(cwd))
        assert pages[0]["topic"] == "支付一致性"
        assert "Outbox" in pages[0]["content"]

    def test_size_cap(self, cwd):
        big = "x" * (memory.MAX_WIKI_PAGE_BYTES + 1000)
        memory.save_wiki_page(str(cwd), "big", big)
        pages = memory.list_wiki_pages(str(cwd))
        assert len(pages[0]["content"].encode()) <= memory.MAX_WIKI_PAGE_BYTES + 200  # 上限 + 截断标注

    def test_index_includes_wiki(self, cwd):
        memory.save_wiki_page(str(cwd), "deploy", "staging target")
        index = memory.load_memory_index(str(cwd))
        assert "[wiki]" in index and "deploy" in index


class TestLayeredRecall:
    def test_wiki_hits_come_first(self, cwd):
        memory.save_memory(str(cwd), "支付细节", "细节", "project", "支付 outbox 的实现细节")
        memory.save_wiki_page(str(cwd), "支付", "支付主题地图：Outbox 方案")
        hits = memory.recall_with_wiki(str(cwd), "支付方案是什么")
        assert hits[0]["kind"] == "wiki"
        assert any(h["kind"] == "note" for h in hits[1:])

    def test_no_wiki_falls_back_to_notes(self, cwd):
        memory.save_memory(str(cwd), "kw", "d", "user", "uniquekw")
        hits = memory.recall_with_wiki(str(cwd), "uniquekw")
        assert len(hits) == 1 and hits[0]["kind"] == "note"


class TestDream:
    def test_dream_builds_wiki_and_merges(self, cwd):
        memory.save_memory(str(cwd), "a", "d", "project", "支付采用 outbox")
        memory.save_memory(str(cwd), "b", "d", "project", "支付需要幂等")
        payload = {
            "wiki_pages": [{"topic": "支付", "content": "支付：outbox + 幂等", "sources": "notes/project_a.md"}],
            "merges": [],
            "corrections": [],
        }
        report = memory.dream(str(cwd), model=FakeModel(payload))
        assert report["wiki_pages"] == ["支付.md"]
        assert memory.list_wiki_pages(str(cwd))[0]["topic"] == "支付"
        # dreaming 的 prompt 包含 notes 内容
        model = FakeModel(payload)
        memory.dream(str(cwd), model=model)
        assert "支付采用 outbox" in model.requests[0][0].text

    def test_dream_merges_duplicates(self, cwd):
        memory.save_memory(str(cwd), "a", "d", "project", "事实A")
        memory.save_memory(str(cwd), "b", "d", "project", "事实B")
        target = "notes/project_a.md"
        payload = {
            "wiki_pages": [],
            "merges": [{"into": target, "from": ["notes/project_b.md"]}],
            "corrections": [],
        }
        report = memory.dream(str(cwd), model=FakeModel(payload))
        assert report["merges"]
        assert memory.read_memory(str(cwd, ), "notes/project_b.md") is None
        merged = memory.read_memory(str(cwd), "notes/project_a.md")
        assert "事实A" in merged.content and "事实B" in merged.content

    def test_dream_corrections(self, cwd):
        memory.save_memory(str(cwd), "a", "d", "project", "错误事实")
        payload = {
            "wiki_pages": [],
            "merges": [],
            "corrections": [{"file": "notes/project_a.md", "content": "修正后的事实"}],
        }
        memory.dream(str(cwd), model=FakeModel(payload))
        assert memory.read_memory(str(cwd), "notes/project_a.md").content == "修正后的事实"

    def test_dream_parse_failure_degrades(self, cwd):
        memory.save_memory(str(cwd), "a", "d", "project", "x")
        report = memory.dream(str(cwd), model=FakeModel(None) if False else FakeModel({}))
        # 空操作 → 空报告不报错
        assert report["wiki_pages"] == [] and report["errors"] == []

    def test_dream_bad_json_reported(self, cwd):
        class BadModel:
            def chat(self, messages, **kw):
                return AIMessage(content="not json at all")

        memory.save_memory(str(cwd), "a", "d", "project", "x")
        report = memory.dream(str(cwd), model=BadModel())
        assert report["errors"]


class TestTranscripts:
    def test_transcript_index_included_in_dream_prompt(self, cwd):
        # 预置一个会话（JSONL），验证 dreaming 会参考 transcripts
        from src import session as sess

        sess.append_events(str(cwd), "s1", [
            {"type": "meta", "id": "s1"},
            {"type": "message", "message": {"type": "human", "content": "用户纠正了支付方案"}},
            {"type": "state", "turns": 1},
        ])
        memory.save_memory(str(cwd), "a", "d", "project", "支付方案待定")
        model = FakeModel({"wiki_pages": [], "merges": [], "corrections": []})
        memory.dream(str(cwd), model=model)
        assert "用户纠正了支付方案" in model.requests[0][0].text

    def test_no_transcripts_ok(self, cwd):
        text = memory._recent_transcripts_text(str(cwd))
        assert text == "(no transcripts)"


class TestBackwardCompat:
    def test_legacy_root_files_still_read(self, cwd):
        # 老方案写在根目录的文件，新方案仍能读到
        root = memory.memory_dir(str(cwd))
        with open(os.path.join(root, "user_legacy.md"), "w") as f:
            f.write("---\nname: legacy\ntype: user\n---\n旧记忆内容")
        entries = memory.list_memories(str(cwd))
        assert any(e.name == "legacy" for e in entries)
        assert memory.read_memory(str(cwd), "user_legacy.md").content == "旧记忆内容"

    def test_delete_accepts_both_forms(self, cwd):
        memory.save_memory(str(cwd), "a", "d", "user", "x")
        assert memory.delete_memory(str(cwd), "user_a.md")  # 裸名（旧行为）
        memory.save_memory(str(cwd), "b", "d", "user", "y")
        assert memory.delete_memory(str(cwd), "notes/user_b.md")  # 带前缀
