"""会话持久化：事件日志追加/重放、reset 替换、分叉、跨进程锁、清理策略。"""

import os
import time

from src import session as sess


def _append(cwd, sid, events, parent=None):
    return sess.append_events(str(cwd), sid, events, parent)


class TestEventLog:
    def test_append_and_read_chain(self, cwd):
        ids = _append(cwd, "s1", [{"type": "meta", "id": "s1"}, {"type": "message", "message": {"type": "human", "content": "hi"}}])
        assert len(ids) == 2
        events = sess.read_events(str(cwd), "s1")
        assert events[1]["parentUuid"] == ids[0]
        assert events[0]["ts"]

    def test_corrupt_tail_line_skipped(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}])
        path = sess._session_path(str(cwd), "s1")
        with open(path, "a") as f:
            f.write('{"broken": ')  # 崩溃留下的半行
        events = sess.read_events(str(cwd), "s1")
        assert len(events) == 1

    def test_file_permissions(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}])
        assert oct(os.stat(sess._session_path(str(cwd), "s1")).st_mode & 0o777) == "0o600"
        assert oct(os.stat(sess._project_dir(str(cwd))).st_mode & 0o777) == "0o700"


class TestReplay:
    def test_load_rebuilds_messages_and_state(self, cwd):
        _append(cwd, "s1", [
            {"type": "meta", "id": "s1", "mode": "repl", "model": "m", "system": "sys", "created_at": "t"},
            {"type": "message", "message": {"type": "human", "content": "a"}},
            {"type": "message", "message": {"type": "ai", "content": "b"}},
            {"type": "state", "turns": 2, "total_in": 10, "total_out": 5, "total_cache_read": 3, "total_reasoning": 1, "seen_dirs": ["/x"]},
            {"type": "message", "message": {"type": "human", "content": "c"}},
        ])
        data = sess.load_session(str(cwd), "s1")
        assert [m["content"] for m in data["messages"]] == ["a", "b", "c"]
        assert data["turns"] == 2 and data["total_cache_read"] == 3
        assert data["seen_dirs"] == ["/x"]
        assert data["last_uuid"]

    def test_reset_replaces_messages(self, cwd):
        _append(cwd, "s1", [
            {"type": "meta", "id": "s1"},
            {"type": "message", "message": {"type": "human", "content": "old"}},
            {"type": "reset", "messages": [{"type": "human", "content": "summary-only"}]},
        ])
        data = sess.load_session(str(cwd), "s1")
        assert [m["content"] for m in data["messages"]] == ["summary-only"]

    def test_latest_session_skips_empty(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}, {"type": "state", "turns": 0}])
        _append(cwd, "s2", [{"type": "meta", "id": "s2"}, {"type": "state", "turns": 1}])
        assert sess.latest_session_id(str(cwd)) == "s2"


class TestFork:
    def test_fork_copies_until_uuid(self, cwd):
        ids = _append(cwd, "s1", [
            {"type": "meta", "id": "s1"},
            {"type": "message", "message": {"type": "human", "content": "m1"}},
            {"type": "message", "message": {"type": "human", "content": "m2"}},
        ])
        new_id = sess.fork_session(str(cwd), "s1", ids[1])
        data = sess.load_session(str(cwd), new_id)
        assert [m["content"] for m in data["messages"]] == ["m1"]
        assert data["id"] == new_id
        # 原会话完好
        assert len(sess.load_session(str(cwd), "s1")["messages"]) == 2

    def test_fork_full_by_default(self, cwd):
        _append(cwd, "s1", [
            {"type": "meta", "id": "s1"},
            {"type": "message", "message": {"type": "human", "content": "m1"}},
            {"type": "message", "message": {"type": "human", "content": "m2"}},
        ])
        new_id = sess.fork_session(str(cwd), "s1")
        assert len(sess.load_session(str(cwd), new_id)["messages"]) == 2

    def test_fork_bad_uuid_raises(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}])
        try:
            sess.fork_session(str(cwd), "s1", "nope")
        except ValueError as e:
            assert "找不到事件" in str(e)
        else:
            raise AssertionError("should raise")


def _write_session_jsonl(cwd, sid, *, turns=1, ts=None):
    """手动构造会话文件（可控 ts，用于清理策略测试）。"""
    import json as _json
    import time as _time
    from pathlib import Path

    ts = ts or _time.strftime("%Y-%m-%dT%H:%M:%S")
    lines = [
        _json.dumps({"type": "meta", "id": sid, "uuid": "u0", "parentUuid": None, "ts": ts}),
        _json.dumps({"type": "state", "turns": turns, "uuid": "u1", "parentUuid": "u0", "ts": ts}),
    ]
    os.makedirs(sess._project_dir(str(cwd)), exist_ok=True)
    path = Path(sess._session_path(str(cwd), sid))
    path.write_text("\n".join(lines) + "\n")
    return path


class TestLock:
    def test_acquire_release(self, cwd):
        assert sess.acquire_lock(str(cwd), "s1")
        assert sess.is_locked(str(cwd), "s1")
        sess.release_lock(str(cwd), "s1")
        assert not sess.is_locked(str(cwd), "s1")

    def test_second_acquire_fails_while_held(self, cwd):
        sess.acquire_lock(str(cwd), "s1")
        assert not sess.acquire_lock(str(cwd), "s1")

    def test_dead_pid_lock_taken_over(self, cwd):
        from pathlib import Path

        path = Path(sess._lock_path(str(cwd), "s1"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("99999999")  # 不存在的 PID
        assert sess.acquire_lock(str(cwd), "s1")

    def test_release_only_own_pid(self, cwd):
        from pathlib import Path

        path = Path(sess._lock_path(str(cwd), "s1"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("99999999")
        sess.release_lock(str(cwd), "s1")  # 别人的锁不删
        assert path.exists()

    def test_delete_blocked_when_locked(self, cwd):
        sess.acquire_lock(str(cwd), "s1")
        _write_session_jsonl(cwd, "s1")
        assert not sess.delete_session(str(cwd), "s1")


class TestPrune:
    def test_prunes_empty_sessions(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}, {"type": "state", "turns": 0}])
        assert sess.prune_sessions(str(cwd), keep_id=None) == 1
        assert sess.list_sessions(str(cwd)) == []

    def test_prunes_aged_sessions(self, cwd):
        old_ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 40 * 86400))
        _write_session_jsonl(cwd, "s1", turns=1, ts=old_ts)
        _write_session_jsonl(cwd, "s2", turns=1)  # 新会话保留
        assert sess.prune_sessions(str(cwd), max_age_days=30, keep_id=None) == 1
        remaining = sess.list_sessions(str(cwd))
        assert len(remaining) == 1 and remaining[0]["id"] == "s2"

    def test_prune_respects_keep_id_and_lock(self, cwd):
        _append(cwd, "s1", [{"type": "meta", "id": "s1"}, {"type": "state", "turns": 0}])
        _append(cwd, "s2", [{"type": "meta", "id": "s2"}, {"type": "state", "turns": 0}])
        sess.acquire_lock(str(cwd), "s2")
        deleted = sess.prune_sessions(str(cwd), keep_id="s1")
        assert deleted == 0

    def test_prune_by_count_keeps_newest(self, cwd):
        base = time.time()
        for i in range(3):
            ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(base + i))
            _write_session_jsonl(cwd, f"s{i}", turns=1, ts=ts)
        assert sess.prune_sessions(str(cwd), max_count=1, keep_id=None) == 2
        remaining = sess.list_sessions(str(cwd))
        assert len(remaining) == 1 and remaining[0]["id"] == "s2"


class TestSlug:
    def test_cwd_slug(self, tmp_path):
        target = tmp_path / "My Project.v2"
        target.mkdir()
        slug = sess.cwd_slug(str(target))
        assert slug.endswith("My-Project-v2")
        assert re_fullmatch(slug)


def re_fullmatch(slug):
    import re

    return re.fullmatch(r"[a-zA-Z0-9-]+", slug) is not None
