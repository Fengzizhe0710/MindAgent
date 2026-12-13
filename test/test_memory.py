"""记忆系统：CRUD、索引重建、确定性召回、时间衰减、会话内去重、过期标注。"""

import os
import time

from src import memory


def _save(cwd, name, desc, type_, content):
    return memory.save_memory(str(cwd), name, desc, type_, content)


class TestCRUD:
    def test_save_and_list(self, cwd):
        _save(cwd, "部署地址", "staging 目标", "project", "https://staging.example.com")
        entries = memory.list_memories(str(cwd))
        assert len(entries) == 1
        e = entries[0]
        assert e.name == "部署地址" and e.type == "project"
        assert "staging.example.com" in e.content

    def test_filename_slug(self, cwd):
        fn = _save(cwd, "My Favorites!", "d", "user", "x")
        assert fn == "user_my_favorites.md"

    def test_invalid_type_falls_back_to_project(self, cwd):
        _save(cwd, "weird", "d", "bogus", "x")
        assert memory.list_memories(str(cwd))[0].type == "project"

    def test_delete(self, cwd):
        fn = _save(cwd, "a", "d", "user", "x")
        assert memory.delete_memory(str(cwd), fn)
        assert memory.list_memories(str(cwd)) == []
        assert not memory.delete_memory(str(cwd), fn)

    def test_per_cwd_isolation(self, cwd, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        _save(cwd, "a", "d", "user", "x")
        assert memory.list_memories(str(other)) == []
        assert memory.list_memories(str(cwd)) != []


class TestIndex:
    def test_index_rebuilt_on_write_and_delete(self, cwd):
        _save(cwd, "alpha", "first", "user", "x")
        _save(cwd, "beta", "second", "project", "y")
        index = memory.load_memory_index(str(cwd))
        assert "alpha" in index and "beta" in index
        memory.delete_memory(str(cwd), memory.list_memories(str(cwd))[0].filename)
        index = memory.load_memory_index(str(cwd))
        assert "alpha" in index or "beta" in index
        assert index.count("**[") == 1

    def test_maybe_update_index_triggers_in_memory_dir(self, cwd):
        _save(cwd, "alpha", "first", "user", "x")
        d = memory.memory_dir(str(cwd))
        target = os.path.join(d, "note.md")
        with open(target, "w") as f:
            f.write("---\nname: note\ntype: reference\n---\nbody")
        memory.maybe_update_index(target)
        assert "note" in memory.load_memory_index(str(cwd))

    def test_maybe_update_index_ignores_other_paths(self, cwd):
        _save(cwd, "alpha", "first", "user", "x")
        before = memory.load_memory_index(str(cwd))
        memory.maybe_update_index("/somewhere/else.md")
        assert memory.load_memory_index(str(cwd)) == before


class TestRecall:
    def test_token_overlap_scoring(self, cwd):
        _save(cwd, "部署", "staging 地址", "project", "deploy to staging example com")
        hits = memory.recall_memory_entries(str(cwd), "staging 部署到哪")
        assert len(hits) == 1 and hits[0].name == "部署"

    def test_top3_limit(self, cwd):
        for i in range(5):
            _save(cwd, f"m{i}", "common keyword", "user", "common keyword fact")
        hits = memory.recall_memory_entries(str(cwd), "common keyword")
        assert len(hits) == 3

    def test_time_decay_prefers_recent(self, cwd):
        old_fn = _save(cwd, "old", "same keyword", "user", "samekeyword content")
        new_fn = _save(cwd, "new", "same keyword", "user", "samekeyword content")
        d = memory.notes_dir(str(cwd))
        old_path = os.path.join(d, old_fn)
        os.utime(old_path, (time.time() - 90 * 86400, time.time() - 90 * 86400))
        hits = memory.recall_memory_entries(str(cwd), "samekeyword")
        assert hits[0].filename == f"notes/{new_fn}"

    def test_surfaced_dedup(self, cwd):
        fn = _save(cwd, "m", "kw", "user", "uniquekw")
        entry = memory.list_memories(str(cwd))[0]
        # surfaced 的键用 MemoryEntry.filename（带 notes/ 前缀，与召回输出一致）
        hits = memory.recall_memory_entries(
            str(cwd), "uniquekw", surfaced={entry.filename: entry.mtime}
        )
        assert hits == []
        # 文件更新（mtime 变化）后重新可召回
        _save(cwd, "m", "kw", "user", "uniquekw updated")
        entry2 = [e for e in memory.list_memories(str(cwd)) if e.filename == f"notes/{fn}"][0]
        assert entry2.mtime != entry.mtime
        hits = memory.recall_memory_entries(str(cwd), "uniquekw", surfaced={entry.filename: entry.mtime})
        assert len(hits) == 1

    def test_format_recall_age_labels(self, cwd):
        _save(cwd, "fresh", "kw", "user", "somekw")
        text = memory.recall_memories(str(cwd), "somekw")
        assert "(saved today)" in text

    def test_format_recall_outdated_warning(self, cwd):
        fn = _save(cwd, "ancient", "kw", "user", "oldkw")
        d = memory.notes_dir(str(cwd))
        os.utime(os.path.join(d, fn), (time.time() - 40 * 86400, time.time() - 40 * 86400))
        text = memory.recall_memories(str(cwd), "oldkw")
        assert "Outdated?" in text and "verify before relying on it" in text

    def test_empty_query_tokens_no_crash(self, cwd):
        assert memory.recall_memory_entries(str(cwd), "") == []
        assert memory.recall_memories(str(cwd), "") == ""


class TestFrontmatter:
    def test_parse_roundtrip(self):
        text = "---\nname: x\ntype: user\n---\nbody here"
        meta, body = memory._parse_frontmatter(text)
        assert meta == {"name": "x", "type": "user"}
        assert body == "body here"

    def test_parse_without_frontmatter(self):
        meta, body = memory._parse_frontmatter("plain")
        assert meta == {} and body == "plain"

    def test_format(self):
        text = memory._format_frontmatter({"name": "x"}, "body")
        assert text.startswith("---\nname: x\n---\nbody")
