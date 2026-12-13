# 第六章 会话持久化与分叉：JSONL 事件日志

> 本章目标：理解 `src/session.py` 的追加式事件日志、重放恢复和 parentUuid 分叉机制。
> 配套源码：`src/session.py`；测试：`test/test_session.py`。

## 1. 从问题开始

REPL 关掉，对话就没了。要跨进程续聊，还要能从历史某个点"重新聊一个方向但不删原对话"。全量快照能实现前者，后者天然适合**日志式**存储。

## 2. 四种事件

`~/.mindagent/sessions/<cwd-slug>/<session-id>.jsonl`，每行一个独立 JSON：

```jsonl
{"type":"meta","id":"a32a","model":"deepseek-flash","system":"...","uuid":"m1","parentUuid":null}
{"type":"message","message":{"type":"human","content":"...","metadata":{"event_uuid":"e1"}},"uuid":"e1","parentUuid":"m1"}
{"type":"state","turns":2,"total_in":9576,"seen_dirs":["..."],"uuid":"s1","parentUuid":"e2"}
{"type":"reset","messages":[...],"uuid":"r1","parentUuid":"s1"}
```

- **meta**：会话信息（首行，当时的模型和完整 system prompt）；
- **message**：单条消息，`metadata.event_uuid` 供分叉定位；
- **state**：累计统计（重放取最后一条）；
- **reset**：压缩/清空后的全量消息替换。

**只追加不改旧内容**：写入 O(1)，崩溃最多损失最后半行（读取时跳过），不需要临时文件 + 原子替换。目录 0700、文件 0600。

## 3. 重放恢复与增量游标

`load_session` 逐行重放：message 追加、reset 替换、state 覆盖统计。产物与旧快照同构，恢复流程不变。

Agent 的 `_persisted` 游标保证**续写不重复**：恢复时对齐到消息末尾，`save()` 只追加新消息。

两个边界设计：

- **延迟落盘**：启动不创建文件，首次 `save()` 才写——"启动但没聊"不产生空会话；空会话也不进 `--resume` 列表且被自动清理；
- **PID 锁**：锁文件记录持有者 pid，活进程占用才算锁；进程崩溃留下死锁文件会被自动接管（`os.kill(pid, 0)` 探活）。

## 4. parentUuid 分叉：`/rewind`

每个事件带 `uuid + parentUuid`，历史是一条可分叉的链：

```
a1 → b2 → c3 → d4      原始对话
           ↘ e5 → f6    从 c3 分叉的新对话
```

`fork_session(cwd, source_id, at_uuid)` 把源会话从头复制到指定事件点（含），生成新会话：原文件不动，事件 uuid 重分配并同步消息里的 `event_uuid`——**分叉后可再分叉**。REPL 的 `/rewind` 列出最近 5 条用户消息供选择。

## 5. 端到端追踪：一次分叉操作

```
/rewind
从哪条消息分叉？（原会话保留，新会话包含该消息及之前的历史）
  1. 帮我看看项目结构
  2. 给我加个权限系统
输入序号：1
已分叉到新会话 b71c（3 条消息），原会话已保留
```

新会话从"帮我看看项目结构"重新开始，原来的"给我加个权限系统"那个分支原样保留。

## 6. 练习

1. 读 `test_session.py` 的 `TestEventLog.test_corrupt_tail_line_skipped`：理解"崩溃半行"的容错；
2. 读 `TestFork`：理解"分叉点（含）之前保留"的语义；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_session.py -q`。

## 7. 小结

JSONL 解决"写得快、写不坏"，重放解决"怎么恢复"，parentUuid 解决"历史是一棵树而不只是一根线"。下一章看跨会话的长期记忆。
