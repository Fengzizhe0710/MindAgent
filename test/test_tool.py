"""工具系统（纯本地）：读/写/编辑/搜索/Shell 的确定性行为与防护机制。"""

import time

import pytest

from src import tool
from src.tool import get_tool


def _t(name):
    return get_tool(name).execute


class TestReadFile:
    def test_line_numbers(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("one\ntwo\nthree")
        out = _t("read_file")({"file_path": str(f)})
        assert "   1 | one" in out and "   3 | three" in out

    def test_paging_header(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("\n".join(f"line{i}" for i in range(1, 11)))
        out = _t("read_file")({"file_path": str(f), "offset": 3, "limit": 2})
        assert out.startswith("[lines 3-4 of 10]")
        assert "line3" in out and "line4" in out and "line5" not in out

    def test_full_read_no_header(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("x\ny")
        assert not _t("read_file")({"file_path": str(f)}).startswith("[lines")

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            _t("read_file")({"file_path": "/no/such/file.txt"})

    def test_records_read_state(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("hi")
        assert str(f) not in tool._read_state or True  # key 是 abspath
        _t("read_file")({"file_path": str(f)})
        import os

        assert tool._read_state[os.path.abspath(f)] == f.stat().st_mtime


class TestWriteFile:
    def test_write_new_creates_dirs(self, tmp_path):
        target = tmp_path / "sub" / "dir" / "f.txt"
        out = _t("write_file")({"file_path": str(target), "content": "hello\nworld"})
        assert target.read_text() == "hello\nworld"
        assert "2 lines" in out

    def test_overwrite_requires_prior_read(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("old")
        with pytest.raises(ValueError, match="must use read_file"):
            _t("write_file")({"file_path": str(f), "content": "new"})

    def test_overwrite_after_read_ok(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("old")
        _t("read_file")({"file_path": str(f)})
        _t("write_file")({"file_path": str(f), "content": "new"})
        assert f.read_text() == "new"

    def test_external_modification_detected(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("v1")
        _t("read_file")({"file_path": str(f)})
        time.sleep(0.01)
        f.write_text("v2-external")
        with pytest.raises(ValueError, match="modified externally"):
            _t("write_file")({"file_path": str(f), "content": "v3"})


class TestEditFile:
    def test_edit_and_diff_output(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("alpha\nbeta\ngamma")
        _t("read_file")({"file_path": str(f)})
        out = _t("edit_file")({"file_path": str(f), "old_string": "beta", "new_string": "BETA"})
        assert "BETA" in f.read_text()
        assert "- beta" in out and "+ BETA" in out and "@@" in out

    def test_not_found(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("abc")
        _t("read_file")({"file_path": str(f)})
        with pytest.raises(ValueError, match="not found"):
            _t("edit_file")({"file_path": str(f), "old_string": "zzz", "new_string": "x"})

    def test_must_be_unique(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("dup\ndup")
        _t("read_file")({"file_path": str(f)})
        with pytest.raises(ValueError, match="2 times"):
            _t("edit_file")({"file_path": str(f), "old_string": "dup", "new_string": "x"})

    def test_quote_normalization_fallback(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text('say “hi”')
        _t("read_file")({"file_path": str(f)})
        out = _t("edit_file")({"file_path": str(f), "old_string": 'say "hi"', "new_string": "said"})
        assert "said" in f.read_text()
        assert "quote normalization" in out

    def test_edit_requires_read(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("abc")
        with pytest.raises(ValueError, match="must use read_file"):
            _t("edit_file")({"file_path": str(f), "old_string": "abc", "new_string": "x"})


class TestListFiles:
    def test_glob_and_skip_dirs(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "a.py").write_text("")
        (tmp_path / "b.py").write_text("")
        (tmp_path / "node_modules").mkdir()
        (tmp_path / "node_modules" / "c.py").write_text("")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "d.py").write_text("")
        out = _t("list_files")({"pattern": "**/*.py", "path": str(tmp_path)})
        assert "a.py" in out and "b.py" in out
        assert "node_modules" not in out and ".git" not in out

    def test_no_match(self, tmp_path):
        assert _t("list_files")({"pattern": "*.zzz", "path": str(tmp_path)}) == "No files found matching the pattern."


class TestGrepSearch:
    def test_match_format_and_include_filter(self, tmp_path):
        (tmp_path / "a.py").write_text("foo = 1\nbar = 2\n")
        (tmp_path / "b.txt").write_text("foo bar\n")
        out = _t("grep_search")({"pattern": "foo", "path": str(tmp_path), "include": "*.py"})
        assert f"{tmp_path}/a.py:1" in out
        assert "b.txt" not in out

    def test_invalid_regex(self, tmp_path):
        with pytest.raises(ValueError, match="Invalid regex"):
            _t("grep_search")({"pattern": "([", "path": str(tmp_path)})

    def test_no_match(self, tmp_path):
        assert _t("grep_search")({"pattern": "zzz", "path": str(tmp_path)}) == "No matches found."


class TestRunShell:
    def test_echo_and_exit_code(self):
        out = _t("run_shell")({"command": "echo hi"})
        assert "hi" in out and "[exit code" not in out

    def test_nonzero_exit_annotated(self):
        out = _t("run_shell")({"command": "exit 3"})
        assert "[exit code: 3]" in out

    def test_no_output_placeholder(self):
        assert _t("run_shell")({"command": "true"}) == "[no output]"

    def test_stderr_merged(self):
        out = _t("run_shell")({"command": "echo err >&2"})
        assert "err" in out

    def test_timeout(self):
        with pytest.raises(RuntimeError, match="timed out"):
            _t("run_shell")({"command": "sleep 5", "timeout": 0.2})


class TestRegistry:
    def test_builtin_tools(self):
        assert {t.name for t in tool.TOOLS} == {
            "read_file", "write_file", "edit_file", "list_files", "grep_search", "run_shell", "fetch_url",
        }

    def test_get_tool_unknown(self):
        assert get_tool("nope") is None

    def test_schema_shape(self):
        s = get_tool("read_file").schema()
        assert set(s) == {"name", "description", "input_schema"}
