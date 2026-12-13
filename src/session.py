"""会话持久化：JSONL 事件日志（追加式），支持重放恢复与 parentUuid 分叉。

存储：~/.mindagent/sessions/<cwd-slug>/<session-id>.jsonl，按项目分目录。
事件：每行一个独立 JSON（meta / message / state / reset），uuid + parentUuid 成链。
写入：只追加、不改旧内容——写入 O(1)，崩溃最多损失最后半行（读取时跳过）。
恢复：重放事件重建消息与统计；reset（压缩/清空）整体替换消息列表。
分叉：fork_session 复制到任意事件点生成新会话，原会话原样保留。
权限：目录 0700、文件 0600；跨进程 PID 锁防止同会话并发写。
"""

import json
import os
import re
import time
import uuid
from datetime import datetime
from typing import Any

from . import config

SNAPSHOT_VERSION = 2  # 日志格式版本：结构变更时 +1（结构常量，非用户配置；v1 为全量 JSON 快照）


def cwd_slug(cwd: str) -> str:
    # realpath 解析符号链接（macOS /var → /private/var），避免同一项目出现两个会话目录
    return re.sub(r"[^a-zA-Z0-9]+", "-", os.path.realpath(cwd)).strip("-")


def _project_dir(cwd: str) -> str:
    return os.path.join(config.SESSIONS_ROOT, cwd_slug(cwd))


def _session_path(cwd: str, session_id: str) -> str:
    return os.path.join(_project_dir(cwd), f"{session_id}.jsonl")


def _lock_path(cwd: str, session_id: str) -> str:
    return os.path.join(_project_dir(cwd), f"{session_id}.lock")


def new_session_id() -> str:
    return uuid.uuid4().hex[:8]


def new_event_id() -> str:
    return uuid.uuid4().hex[:12]


def session_exists(cwd: str, session_id: str) -> bool:
    return os.path.exists(_session_path(cwd, session_id))


# ---- 事件写入与读取 ----


def append_events(
    cwd: str, session_id: str, events: list[dict[str, Any]], parent_uuid: str | None = None
) -> list[str]:
    """追加事件并补齐 uuid/parentUuid/ts 链，返回本次事件的 uuid 列表。"""
    project_dir = _project_dir(cwd)
    os.makedirs(project_dir, exist_ok=True)
    os.chmod(project_dir, 0o700)
    path = _session_path(cwd, session_id)
    ids: list[str] = []
    last = parent_uuid
    with open(path, "a", encoding="utf-8") as f:
        for event in events:
            eid = event.get("uuid") or new_event_id()
            event["uuid"] = eid
            event["parentUuid"] = last
            event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
            ids.append(eid)
            last = eid
    os.chmod(path, 0o600)
    return ids


def read_events(cwd: str, session_id: str) -> list[dict[str, Any]]:
    path = _session_path(cwd, session_id)
    if not os.path.exists(path):
        return []
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                break  # 崩溃留下的最后半行：到此为止，之前的事件完好
    return events


def load_session(cwd: str, session_id: str) -> dict[str, Any] | None:
    """重放事件日志，重建会话状态（与旧快照相同的 dict 结构 + last_uuid）。"""
    events = read_events(cwd, session_id)
    if not events:
        return None
    meta = events[0]
    data: dict[str, Any] = {
        "version": SNAPSHOT_VERSION,
        "id": meta.get("id", session_id),
        "mode": meta.get("mode"),
        "model": meta.get("model"),
        "system": meta.get("system"),
        "created_at": meta.get("created_at"),
        "turns": 0,
        "total_in": 0,
        "total_out": 0,
        "total_cache_read": 0,
        "total_reasoning": 0,
        "seen_dirs": [],
        "messages": [],
        "updated_at": events[-1].get("ts", ""),
        "last_uuid": events[-1]["uuid"],
    }
    for e in events:
        etype = e.get("type")
        if etype == "message":
            data["messages"].append(e["message"])
        elif etype == "reset":  # 压缩/清空：消息列表整体替换
            data["messages"] = list(e.get("messages", []))
        elif etype == "state":
            for k in ("turns", "total_in", "total_out", "total_cache_read", "total_reasoning", "seen_dirs"):
                if k in e:
                    data[k] = e[k]
    return data


def list_sessions(cwd: str) -> list[dict[str, Any]]:
    project_dir = _project_dir(cwd)
    if not os.path.isdir(project_dir):
        return []
    out = []
    for name in os.listdir(project_dir):
        if not name.endswith(".jsonl"):
            continue
        data = load_session(cwd, name[:-6])
        if data:
            out.append(data)
    out.sort(key=lambda d: d.get("updated_at", ""), reverse=True)
    return out


def latest_session_id(cwd: str) -> str | None:
    for s in list_sessions(cwd):  # 已按更新时间倒序；空会话（0 轮）不算"最近可续"
        if s.get("turns", 0) > 0:
            return s["id"]
    return None


# ---- 分叉：复制到任意事件点，生成新会话 ----


def fork_session(cwd: str, source_id: str, at_uuid: str | None = None) -> str:
    """把源会话从头复制到 at_uuid（含，缺省为全部）作为新会话，返回新会话 id。"""
    events = read_events(cwd, source_id)
    if not events:
        raise ValueError(f"会话不存在：{source_id}")
    if at_uuid:
        for i, e in enumerate(events):
            if e["uuid"] == at_uuid:
                events = events[: i + 1]
                break
        else:
            raise ValueError(f"找不到事件：{at_uuid}")

    new_id = new_session_id()
    meta = {k: v for k, v in events[0].items() if k not in ("uuid", "parentUuid", "ts")}
    meta["id"] = new_id
    meta["forked_from"] = source_id
    last = append_events(cwd, new_id, [meta])[0]
    for e in events[1:]:
        event = {k: v for k, v in e.items() if k not in ("uuid", "parentUuid", "ts")}
        if event.get("type") == "message":
            # 事件 uuid 重新分配，同步更新消息里的 event_uuid，保持后续分叉可定位
            msg = dict(event["message"])
            metadata = dict(msg.get("metadata") or {})
            metadata["event_uuid"] = new_event_id()
            msg["metadata"] = metadata
            event["message"] = msg
            event["uuid"] = metadata["event_uuid"]
        last = append_events(cwd, new_id, [event], last)[0]
    return new_id


# ---- 跨进程锁：防止两个进程同时写同一会话 ----


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def is_locked(cwd: str, session_id: str) -> bool:
    try:
        with open(_lock_path(cwd, session_id)) as f:
            return _pid_alive(int(f.read().strip()))
    except (OSError, ValueError):
        return False


def acquire_lock(cwd: str, session_id: str) -> bool:
    """占用会话锁。已被其他活进程占用则失败；锁文件残留但进程已死则接管。"""
    if is_locked(cwd, session_id):
        return False
    os.makedirs(_project_dir(cwd), exist_ok=True)
    with open(_lock_path(cwd, session_id), "w") as f:
        f.write(str(os.getpid()))
    return True


def release_lock(cwd: str, session_id: str) -> None:
    try:
        with open(_lock_path(cwd, session_id)) as f:
            if int(f.read().strip()) == os.getpid():
                os.remove(_lock_path(cwd, session_id))
    except (OSError, ValueError):
        pass


# ---- 删除与保留策略 ----


def delete_session(cwd: str, session_id: str) -> bool:
    """删除会话（jsonl + 锁文件）。被活进程占用时拒绝。"""
    if is_locked(cwd, session_id):
        return False
    removed = False
    for path in (_session_path(cwd, session_id), _lock_path(cwd, session_id)):
        try:
            os.remove(path)
            removed = True
        except OSError:
            pass
    return removed


def _updated_ts(session: dict[str, Any]) -> float:
    try:
        return datetime.strptime(session.get("updated_at", ""), "%Y-%m-%dT%H:%M:%S").timestamp()
    except ValueError:
        return 0.0


def prune_sessions(
    cwd: str,
    *,
    max_age_days: int = config.MAX_SESSION_AGE_DAYS,
    max_count: int = config.MAX_SESSIONS_PER_PROJECT,
    keep_id: str | None = None,
) -> int:
    """自动清理：删除超龄和超量的会话。keep_id（当前会话）与被占用会话跳过。返回删除数。"""
    deleted = 0
    now = time.time()
    for s in list_sessions(cwd):
        sid = s.get("id")
        if not sid or sid == keep_id or is_locked(cwd, sid):
            continue
        if s.get("turns", 0) == 0 or now - _updated_ts(s) > max_age_days * 86400:
            # 空会话（启动但没聊过）直接删，其余按超龄删
            if delete_session(cwd, sid):
                deleted += 1
    excess = len(list_sessions(cwd)) - max_count
    if excess > 0:
        for s in reversed(list_sessions(cwd)):  # 从最旧的开始删
            if excess <= 0:
                break
            sid = s.get("id")
            if not sid or sid == keep_id or is_locked(cwd, sid):
                continue
            if delete_session(cwd, sid):
                excess -= 1
                deleted += 1
    return deleted
