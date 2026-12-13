"""技能系统：加载（全局+项目级覆盖）、渲染占位符、清单生成、skill 工具（inline/fork/allowed-tools）。"""

from src import skills
from src.skills import get_skill, list_skills, make_skill_tool, render


def _make_skill(root, dirname, body, **meta):
    d = root / dirname
    d.mkdir(parents=True, exist_ok=True)
    lines = ["---"] + [f"{k}: {v}" for k, v in meta.items()] + ["---", body]
    (d / "SKILL.md").write_text("\n".join(lines))


def test_list_and_project_overrides_global(cwd, tmp_path, monkeypatch):
    home = tmp_path / "home"  # isolated_env 的 HOME
    _make_skill(home / ".mindagent" / "skills", "review", "global body", name="review", description="g")
    _make_skill(cwd / ".mindagent" / "skills", "review", "project body", name="review", description="p")
    _make_skill(cwd / ".mindagent" / "skills", "tester", "test body", name="tester", description="t", **{"when_to_use": "run tests"})
    found = {s.name: s for s in list_skills(str(cwd))}
    assert found["review"].body == "project body"  # 项目级覆盖
    assert found["tester"].when_to_use == "run tests"


def test_allowed_tools_and_fork_parsed(cwd):
    _make_skill(
        cwd / ".mindagent" / "skills", "restricted", "body",
        name="restricted", description="d", **{"allowed-tools": "read_file, grep_search", "context": "fork"},
    )
    s = get_skill(str(cwd), "restricted")
    assert s.allowed_tools == ["read_file", "grep_search"]
    assert s.context == "fork"


def test_render_replaces_placeholders(cwd):
    _make_skill(cwd / ".mindagent" / "skills", "echo", "Do $ARGUMENTS with ${ARGUMENTS} in ${MIND_SKILL_DIR}", name="echo", description="d")
    s = get_skill(str(cwd), "echo")
    out = render(s, "the-task")
    assert "Do the-task with the-task" in out
    assert s.skill_dir in out


def test_build_skill_descriptions(cwd):
    _make_skill(cwd / ".mindagent" / "skills", "a", "body", name="a", description="da")
    text = skills.build_skill_descriptions(str(cwd))
    assert "**a**: da" in text and "skill" in text
    assert skills.build_skill_descriptions(str(cwd / "nonexistent")) == ""


class TestSkillTool:
    class _Parent:
        def __init__(self, cwd):
            self.context = type("C", (), {"cwd": str(cwd)})()
            self.permission_mode = "default"
            self.tools = []

    def test_unknown_skill(self, cwd):
        tool = make_skill_tool(self._Parent(cwd))
        assert "Unknown skill" in tool.execute({"skill_name": "nope"})

    def test_inline_returns_prompt_and_restricts_tools(self, cwd):
        _make_skill(
            cwd / ".mindagent" / "skills", "ro", "READONLY BODY",
            name="ro", description="d", **{"allowed-tools": "read_file"},
        )
        parent = self._Parent(cwd)
        parent.tools = [type("T", (), {"name": n})() for n in ("read_file", "write_file", "run_shell")]
        tool = make_skill_tool(parent)
        out = tool.execute({"skill_name": "ro"})
        assert out == "READONLY BODY"
        assert [t.name for t in parent.tools] == ["read_file"]  # allowed-tools 强限制

    def test_fork_runs_subagent(self, cwd, monkeypatch):
        import src.subagent as subagent_module

        calls = []

        def fake_run(prompt, **kw):
            calls.append((prompt, kw))
            return "sub-report"

        monkeypatch.setattr(subagent_module, "run_subagent", fake_run)
        _make_skill(cwd / ".mindagent" / "skills", "fk", "FORK BODY $ARGUMENTS", name="fk", description="d", context="fork")
        tool = make_skill_tool(self._Parent(cwd))
        out = tool.execute({"skill_name": "fk", "args": "x"})
        assert out == "sub-report"
        assert calls[0][0] == "FORK BODY x"
        assert calls[0][1]["kind"] == "general"
