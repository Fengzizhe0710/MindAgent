"""记忆系统：按 Anthropic 2026-11 分层设计（transcripts → notes → representations → 注入索引）。

四层：
- Transcripts：会话 JSONL 事件日志是 ground truth（session.py 负责存储，本层只索引）；
- Notes：一份记忆一个 frontmatter Markdown（user/feedback/project/reference），
  存于 notes/ 子目录（根目录的旧文件继续兼容读取）；
- Representations：representations/wiki/ 下的主题页——按主题汇总 notes，
  带证据指针，不是事实源；
- Injected context：MEMORY.md 索引常驻 system prompt（200 行 / 25KB 上限）。

Dreaming：离线整理过程（dream()）——核对 notes 与 transcripts、合并去重、
构建/更新 wiki、维护索引。防膨胀是设计目标：索引与 wiki 页都有大小上限。

召回：确定性词重叠 + 时间衰减；同主题 wiki 命中优先于裸 notes（先给地图再给碎片）。
"""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from . import config
from .session import cwd_slug

VALID_TYPES = {"user", "feedback", "project", "reference"}
MAX_INDEX_LINES = 200
MAX_INDEX_BYTES = 25_000
MAX_RECALL = 3
MAX_MEMORY_CHARS_PER_FILE = 4_000
MAX_WIKI_PAGE_BYTES = 8_000  # wiki 单页上限：防膨胀（Pokemon 教训）
DREAM_TRANSCRIPT_LIMIT = 5  # 每次 dreaming 最多参考的会话数


@dataclass
class MemoryEntry:
    name: str
    description: str
    type: str
    filename: str
    content: str
    mtime: float


# ---- 目录与 frontmatter ----


def memory_dir(cwd: str) -> str:
    d = os.path.join(config.MEMORY_ROOT, cwd_slug(cwd))
    os.makedirs(d, exist_ok=True)
    return d


def notes_dir(cwd: str) -> str:
    d = os.path.join(memory_dir(cwd), "notes")
    os.makedirs(d, exist_ok=True)
    return d


def wiki_dir(cwd: str) -> str:
    d = os.path.join(memory_dir(cwd), "representations", "wiki")
    os.makedirs(d, exist_ok=True)
    return d


def transcripts_dir(cwd: str) -> str:
    """transcript 索引目录（会话原文由 session.py 写，本层只引用）。"""
    d = os.path.join(memory_dir(cwd), "transcripts")
    os.makedirs(d, exist_ok=True)
    return d


def _format_frontmatter(meta: dict[str, str], body: str) -> str:
    lines = ["---"] + [f"{k}: {v}" for k, v in meta.items()] + ["---", body]
    return "\n".join(lines)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    body = text[end + 4 :].lstrip("\n")
    return meta, body


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9一-鿿]+", "_", name.lower()).strip("_")
    return slug[:40] or "memory"


def _read_entry(path: str, filename: str) -> MemoryEntry | None:
    try:
        with open(path, encoding="utf-8") as f:
            meta, body = _parse_frontmatter(f.read())
        if not meta.get("name") or not meta.get("type"):
            return None
        return MemoryEntry(
            name=meta["name"],
            description=meta.get("description", ""),
            type=meta["type"] if meta["type"] in VALID_TYPES else "project",
            filename=filename,
            content=body.strip(),
            mtime=os.stat(path).st_mtime,
        )
    except OSError:
        return None


def list_memories(cwd: str) -> list[MemoryEntry]:
    """全部 notes：notes/ 子目录 + 根目录的旧文件（向后兼容）。"""
    entries = []
    for directory, prefix in ((notes_dir(cwd), "notes/"), (memory_dir(cwd), "")):
        for name in os.listdir(directory):
            if not name.endswith(".md") or name == "MEMORY.md":
                continue
            entry = _read_entry(os.path.join(directory, name), prefix + name)
            if entry:
                entries.append(entry)
    entries.sort(key=lambda e: e.mtime, reverse=True)
    return entries


# ---- CRUD ----


def save_memory(cwd: str, name: str, description: str, type: str, content: str) -> str:
    filename = f"{type}_{_slugify(name)}.md"
    text = _format_frontmatter({"name": name, "description": description, "type": type}, content)
    with open(os.path.join(notes_dir(cwd), filename), "w", encoding="utf-8") as f:
        f.write(text)
    _update_memory_index(cwd)
    return filename


def delete_memory(cwd: str, filename: str) -> bool:
    """删除记忆。filename 可以是 notes/xxx.md（带前缀）或裸文件名（旧行为）。"""
    bare = filename.removeprefix("notes/")
    candidates = [
        os.path.join(memory_dir(cwd), filename),  # notes/xxx.md → 根/notes/xxx.md；或旧根目录文件
        os.path.join(notes_dir(cwd), bare),       # 裸名 → notes/ 下
    ]
    for path in candidates:
        if os.path.exists(path):
            os.remove(path)
            _update_memory_index(cwd)
            return True
    return False


def read_memory(cwd: str, filename: str) -> MemoryEntry | None:
    """读取单条记忆。filename 可以是 notes/xxx.md（带前缀）或裸文件名（旧行为）。"""
    bare = filename.removeprefix("notes/")
    candidates = [
        os.path.join(memory_dir(cwd), filename),  # notes/xxx.md → 根/notes/xxx.md；或旧根目录文件
        os.path.join(notes_dir(cwd), bare),       # 裸名 → notes/ 下
    ]
    for path in candidates:
        entry = _read_entry(path, filename)
        if entry:
            return entry
    return None


# ---- 注入层索引（派生物，永远由代码重建） ----


def _update_memory_index(cwd: str) -> None:
    lines = ["# Memory Index", ""]
    for m in list_memories(cwd):
        lines.append(f"- **[{m.name}]({m.filename})** ({m.type}) — {m.description}")
    for w in list_wiki_pages(cwd):
        lines.append(f"- [wiki] **{w['topic']}** → representations/wiki/{w['filename']}")
    with open(os.path.join(memory_dir(cwd), "MEMORY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def maybe_update_index(path: str) -> None:
    """tool.py 的写文件钩子：目标是本项目的记忆目录时才重建索引。"""
    cwd = os.getcwd()
    if os.path.abspath(path).startswith(memory_dir(cwd) + os.sep):
        _update_memory_index(cwd)


def load_memory_index(cwd: str) -> str:
    path = os.path.join(memory_dir(cwd), "MEMORY.md")
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    lines = content.split("\n")
    if len(lines) > MAX_INDEX_LINES:
        content = "\n".join(lines[:MAX_INDEX_LINES]) + "\n\n[... truncated, too many memory entries ...]"
    if len(content.encode()) > MAX_INDEX_BYTES:
        content = content[:MAX_INDEX_BYTES] + "\n\n[... truncated, index too large ...]"
    return content


# ---- representations：wiki 主题页 ----


def list_wiki_pages(cwd: str) -> list[dict[str, Any]]:
    d = wiki_dir(cwd)
    pages = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(d, name), encoding="utf-8") as f:
            meta, body = _parse_frontmatter(f.read())
        pages.append({"topic": meta.get("topic", name[:-3]), "filename": name, "content": body, "sources": meta.get("sources", "")})
    return pages


def save_wiki_page(cwd: str, topic: str, content: str, sources: str = "") -> str:
    """写主题页（带大小上限防膨胀）。"""
    if len(content.encode()) > MAX_WIKI_PAGE_BYTES:
        content = content[:MAX_WIKI_PAGE_BYTES] + "\n\n[... wiki page truncated at size limit ...]"
    filename = _slugify(topic) + ".md"
    text = _format_frontmatter({"topic": topic, "sources": sources}, content)
    with open(os.path.join(wiki_dir(cwd), filename), "w", encoding="utf-8") as f:
        f.write(text)
    _update_memory_index(cwd)
    return filename


# ---- 召回：确定性词重叠 + 时间衰减，wiki 命中优先 ----


def _tokens(text: str) -> set[str]:
    text = text.lower()
    words = {w for w in re.findall(r"[a-z0-9_]+", text) if len(w) > 2}
    cjk = re.findall(r"[一-鿿]", text)
    bigrams = {"".join(cjk[i : i + 2]) for i in range(len(cjk) - 1)}
    return words | bigrams


def _age_days(mtime: float) -> int:
    return max(0, int((time.time() - mtime) / 86400))


def _age_label(days: int) -> str:
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def recall_memory_entries(
    cwd: str, query: str, *, surfaced: dict[str, float] | None = None
) -> list[MemoryEntry]:
    """top N 记忆（分数 × 时间衰减）。同主题 wiki 命中优先于裸 notes。"""
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    scored: list[tuple[float, MemoryEntry]] = []
    for entry in list_memories(cwd):
        score = len(query_tokens & _tokens(entry.content + " " + entry.name + " " + entry.description))
        if score > 0:
            decay = 1 / (1 + _age_days(entry.mtime) / 30)
            scored.append((score * decay, entry))
    scored.sort(key=lambda s: (-s[0], -s[1].mtime))
    entries: list[MemoryEntry] = []
    for _, entry in scored:
        if surfaced and surfaced.get(entry.filename) == entry.mtime:
            continue  # 本会话已注入过且文件未更新
        entries.append(entry)
        if len(entries) >= MAX_RECALL:
            break
    return entries


def select_relevant_memories(
    cwd: str, query: str, *, surfaced: dict[str, float] | None = None
) -> list[MemoryEntry]:
    """主模型语义选择通道：从记忆清单里让模型挑相关项（异步预取路径）。

    返回 [] 表示无结果或失败——调用方（agent._chat_inner）据此降级到确定性召回。
    surfaced 会话内去重与确定性召回一致。"""
    entries = list_memories(cwd)
    if not entries:
        return []
    from . import provider

    listing = "\n".join(f"- {e.filename}: {e.name} — {e.description}" for e in entries)
    prompt = (
        "Select the memories relevant to the user's question from the list below. "
        "Reply with JSON only: {\"files\": [\"<filename>\", ...]} (empty list if none relevant).\n\n"
        f"Question: {query}\n\nMemories:\n{listing}"
    )
    try:
        ai = provider.chat([_user(prompt)], max_tokens=512)
        text = ai.text.strip()
        start, end = text.find("{"), text.rfind("}")
        files = json.loads(text[start : end + 1]).get("files", [])
        by_name = {e.filename: e for e in entries}
        selected = []
        for f in files:
            entry = by_name.get(f)
            if entry and not (surfaced and surfaced.get(entry.filename) == entry.mtime):
                selected.append(entry)
            if len(selected) >= MAX_RECALL:
                break
        return selected
    except Exception:
        return []


def recall_with_wiki(cwd: str, query: str, *, surfaced: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """分层召回：先按主题命中 wiki（给地图），再补裸 notes（给碎片）。

    wiki 主题与 query 词重叠即视为命中，命中时排在裸 notes 之前。"""
    query_tokens = _tokens(query)
    hits: list[dict[str, Any]] = []
    if query_tokens:
        for page in list_wiki_pages(cwd):
            if query_tokens & _tokens(page["topic"] + " " + page["content"]):
                # 最多取一张主题地图：wiki 是导航层，不能挤占事实型 notes 的位置
                hits.append({"kind": "wiki", **page})
                break
    for entry in recall_memory_entries(cwd, query, surfaced=surfaced):
        hits.append({"kind": "note", "name": entry.name, "content": entry.content, "filename": entry.filename, "mtime": entry.mtime})
    return hits[:MAX_RECALL]


def format_recall(entries: list[MemoryEntry]) -> str:
    """把召回的记忆格式化为注入块（带新鲜度标注与过期警告）。"""
    lines = []
    for entry in entries:
        days = _age_days(entry.mtime)
        content = entry.content[:MAX_MEMORY_CHARS_PER_FILE]
        if days > 30:  # 超过 30 天：提示可能过期，先验证再引用
            lines.append(f"- [Outdated? saved {days} days ago — verify before relying on it] {content}")
        else:
            lines.append(f"- (saved {_age_label(days)}) {content}")
    return "# Memory (things you remember about the user and project)\n" + "\n".join(lines)


def recall_memories(cwd: str, query: str) -> str:
    """recall_memory_entries + format_recall 的便捷封装；无命中返回空串。"""
    entries = recall_memory_entries(cwd, query)
    return format_recall(entries) if entries else ""


# ---- Dreaming：离线整理（核对 / 合并 / 建 wiki / 维护索引） ----

DREAM_PROMPT = """You are the memory consolidation process of a coding agent (offline "dreaming").

Review the memory notes below against the original session transcripts. Then output a JSON object with consolidation operations. Rules:
- If there are NO existing notes, create new memory notes from the transcripts first (extract durable facts: user preferences, decisions, project facts, corrections). This is required before any wiki can be built.
- Merge duplicate/contradictory notes on the same topic; the newer or better-supported fact wins.
- Build or update topic wiki pages summarizing what is currently known (with sources pointing to notes/transcripts).
- Do not invent facts not supported by notes or transcripts.
- Reply with JSON only:
{{"new_notes": [{{"name": "...", "description": "...", "type": "user|feedback|project|reference", "content": "..."}}], "wiki_pages": [{{"topic": "...", "content": "...", "sources": "notes/a.md, notes/b.md"}}], "merges": [{{"into": "notes/target.md", "from": ["notes/dup1.md"]}}], "corrections": [{{"file": "notes/x.md", "content": "corrected content"}}]}}
Empty lists if nothing to do. Keep wiki pages concise (under 4000 characters each).

## Notes
{notes}

## Recent transcripts (for verification)
{transcripts}
"""


def dream(cwd: str, *, model: Any = None) -> dict[str, Any]:
    """离线整理：核对 notes、合并去重、构建 wiki、维护索引。返回整理报告。

    model 参数可注入 mock（测试用）；缺省走 provider 路由。
    """
    if model is None:
        from . import provider as model
    notes = list_memories(cwd)
    notes_text = "\n\n".join(f"### {n.filename}\n{n.content}" for n in notes) or "(no notes)"
    transcripts_text = _recent_transcripts_text(cwd)
    prompt = DREAM_PROMPT.format(notes=notes_text, transcripts=transcripts_text)
    ai = model.chat([_user(prompt)])
    report: dict[str, Any] = {"wiki_pages": [], "merges": [], "corrections": [], "new_notes": [], "errors": []}
    try:
        text = ai.text.strip()
        start, end = text.find("{"), text.rfind("}")
        ops = json.loads(text[start : end + 1])
    except Exception as e:
        report["errors"].append(f"parse dream output: {e}")
        return report
    for note in ops.get("new_notes", []):  # 从零创建：replay/冷启动场景的核心路径
        if note.get("name") and note.get("content"):
            fn = save_memory(
                cwd,
                note["name"],
                note.get("description", ""),
                note.get("type", "project") if note.get("type") in VALID_TYPES else "project",
                note["content"],
            )
            report["new_notes"].append(fn)
    for page in ops.get("wiki_pages", []):
        if page.get("topic") and page.get("content"):
            fn = save_wiki_page(cwd, page["topic"], page["content"], page.get("sources", ""))
            report["wiki_pages"].append(fn)
    for merge in ops.get("merges", []):
        target = merge.get("into", "")
        sources = merge.get("from", [])
        target_entry = read_memory(cwd, target)
        if target_entry and sources:
            merged_content = target_entry.content + "\n\n" + "\n".join(
                (read_memory(cwd, s).content if read_memory(cwd, s) else "") for s in sources
            )
            save_memory(cwd, target_entry.name, target_entry.description, target_entry.type, merged_content)
            for s in sources:
                delete_memory(cwd, s)
            report["merges"].append({"into": target, "from": sources})
    for corr in ops.get("corrections", []):
        entry = read_memory(cwd, corr.get("file", ""))
        if entry and corr.get("content"):
            save_memory(cwd, entry.name, entry.description, entry.type, corr["content"])
            report["corrections"].append(corr["file"])
    _update_memory_index(cwd)
    return report


def _user(text: str):
    from .message import HumanMessage

    return HumanMessage(text)


def _recent_transcripts_text(cwd: str) -> str:
    """最近几个会话的摘要文本（ground truth 核查用），截断防超预算。"""
    from . import session as sess

    sessions = sess.list_sessions(cwd)[:DREAM_TRANSCRIPT_LIMIT]
    parts = []
    for s in sessions:
        texts = []
        for m in s.get("messages", [])[-10:]:
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            if content:
                texts.append(f"[{m.get('type')}] {str(content)[:400]}")
        if texts:
            parts.append(f"### session {s.get('id')}\n" + "\n".join(texts))
    return "\n\n".join(parts)[:20_000] or "(no transcripts)"
