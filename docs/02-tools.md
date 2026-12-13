# 第二章 工具系统：给模型一双可靠的手

> 本章目标：理解 `src/tool.py` 的六个内置工具、错误哲学、先读后写防护，以及写前 diff 预览。
> 配套源码：`src/tool.py`；测试：`test/test_tool.py`、`test/test_preview_budget.py`。

## 1. 从问题开始

模型只能输出文本，要改变世界必须给它工具。难点不在"有哪些工具"，而在：**模型是个会犯错的调用方**——参数写错、文件没看过就改、旧内容匹配不上。工具系统的设计要围绕"容错"展开。

## 2. 骨架：Tool dataclass + 注册表

```python
@dataclass
class Tool:
    name: str
    description: str          # 给模型看的使用说明（英文）
    input_schema: dict        # 参数 JSON Schema
    execute: Callable         # args dict → str（或 tuple[str, artifact]）
    deferred: bool = False    # True 时先不发 schema，tool_search 激活后才可用
```

四条核心约定：

1. **返回 str**；`tuple[str, Any]` 时第二元素是 artifact（给程序用，不进模型上下文）；
2. **出错抛异常**，由 agent 兜底包成 `status="error"` 的 ToolMessage——**异常消息就是给模型的修复指令**；
3. **先读后写**：write_file/edit_file 执行前必须通过校验；
4. **给模型的文本统一英语**（遵循度更好），UI 文本才是中文。

六个内置工具：`read_file` / `write_file` / `edit_file` / `list_files` / `grep_search` / `run_shell`，外加 deferred 的 `fetch_url`（tool_search 激活后可用）。

## 5.1 fetch_url：联网读取

参考 claude-code-from-scratch 的 `web_fetch` 实现的轻量联网工具：

- **HTML 剥壳**：script/style 整块删除 → 去标签 → 实体还原 → 空白压缩，不引 HTML 解析库；
- **超时与失败**：30 秒超时；超时/网络错误/HTTP 错误**返回错误文本而非抛异常**——模型据此换 URL 或放弃，不中断循环；
- **截断**：`max_length` 默认 50000 字符，大结果的全量落盘交给 agent 层 spill；
- **只读可并行**：网络读取无本地副作用，列入 `READ_TOOLS`，权限放行且参与并行调度。

`deferred=True` 是默认姿态：schema 不随请求全量下发，模型 `tool_search("fetch"/"web"/"url")` 激活后才可用——调研类任务按需启用，不占日常 token。

## 3. 先读后写：`_check_fresh`

```python
_read_state: dict[str, float] = {}  # abs path → read 时的 mtime

def _check_fresh(path):
    if not os.path.exists(path): return        # 新文件不校验
    if path not in _read_state:
        raise ValueError("You must use read_file on this file before modifying it")
    if os.stat(path).st_mtime != _read_state[path]:
        raise ValueError(f"{path} was modified externally since your last read")
```

两道防线：**没读过不让改**（防幻觉覆盖）+ **读后被外部改过要重读**（防基于过期内容编辑）。模型收到错误消息后的标准动作就是"先 read_file 再重试"。

## 4. 错误哲学：什么时候抛异常，什么时候正常返回

```python
# run_shell 非零退出码 → 正常返回（不是异常！）
output += f"\n[exit code: {proc.returncode}]"

# run_shell 超时 → 抛 RuntimeError
raise RuntimeError(f"Command timed out after {timeout}s")
```

为什么区分？**非零退出是"命令跑完了，结果不如意"**——stderr 和 exit code 里有诊断信息，让模型自己看到再决定怎么办；**超时是"没拿到完整结果"**——半截输出会被当成完整结果，必须报错。工具层只抛"真正的失败"。

## 5. edit_file 的三个细节

- **精确字符串替换 + 唯一性校验**：`old_string` 出现多次直接报错——逼模型给出足够上下文，避免一次静默改多处；
- **弯引号归一化**：中文场景模型常输出 `“”` 而文件里是 `""`，先精确匹配、失败再归一化兜底（归一化只用于查找，不回写）；
- **返回 mini diff**：`@@ -n,m +n,m @@` + `-`/`+` 行——模型立刻确认"改的是不是我想改的"。

匹配与替换的计算抽成了独立的 `_compute_edit_updated`，执行与预览共用一份逻辑。

## 5.2 执行后端与沙箱：`src/executor.py`

`run_shell` 不直接 `subprocess.run`，而是走可插拔执行后端（`MIND_SANDBOX` 选择）：

| 后端 | 平台 | 隔离方式 |
|---|---|---|
| `LocalExecutor` | 全平台 | 裸执行（`MIND_SANDBOX=none` 或降级兜底） |
| `SrtExecutor` | macOS / Linux | Anthropic Sandbox Runtime（`srt`）：OS 级 seatbelt/bubblewrap 隔离 + 宿主机代理按域名白名单放行网络；默认全禁写，仅 cwd/记忆/计划/临时目录可写；凭证目录禁读 |
| `DockerExecutor` | 有 docker 时 | `docker run --rm -v <cwd>:<cwd> -w <cwd> <image> sh -c <command>` |

四个设计点：

- **文件工具另有一层边界**：OS 沙箱只管子进程，`write_file/edit_file` 是进程内操作，所以配套 `_check_write_allowed`（cwd 写白名单：cwd/记忆/计划/临时目录可写，其余拒绝）——两层合起来才是完整隔离；
- **srt 的配置由代码生成**：每次执行把写白名单、`denyRead`（`~/.ssh` 等凭证目录）、`allowedDomains` 写成一份 settings JSON（0600，按内容哈希缓存）交给 `srt --settings <file> -c <command>`。srt 默认全禁网络且拒绝 `"*"` 这类过宽模式，所以网络必须写成显式域名白名单（`MIND_SANDBOX_ALLOW_DOMAINS`），`MIND_SANDBOX_NETWORK=off` 则完全断网；
- **诚实降级**：后端不可用（没装 `srt`、无 docker）回退 Local 并一次性警告，不假装有隔离；
- **可插拔的意义**：SWE-bench/Terminal-Bench 的评测 harness 就是换一种 executor（容器即后端），这也是 eval/ 落地的接口。

## 6. 写前 diff 预览：`preview_change`

权限确认时（第 8 章），写类工具会先生成 unified diff 展示给用户——**预览不落盘**：

```python
def preview_change(name, args) -> str | None:
    # write_file：已有文件 → 替换 diff；新文件 → 全部显示为新增
    # edit_file：复用 _compute_edit_updated 的匹配逻辑
    # 非写类工具 / 匹配失败 → None（降级为摘要确认，不阻断流程）
```

预览有行数上限（默认 120 行 diff），超长截断——防巨型写入刷屏。

## 7. 端到端追踪：一次被拦截的盲改

```
模型：write_file({"file_path": "src/config.py", "content": "..."})
工具：_check_fresh → src/config.py 已存在但不在 _read_state
      → ValueError: You must use read_file on this file before modifying it
agent：包成 error ToolMessage 回喂
模型：read_file("src/config.py") → 成功（_read_state 记录 mtime）
模型：write_file(...) → 这次通过
```

## 8. 练习

1. 读 `test_tool.py` 的 `TestEditFile`：理解"唯一性校验"和"引号归一化"各自的测试意图；
2. 跑窄测试：`.venv/bin/python -m pytest test/test_tool.py -q`；
3. 手工验证预览：对一个已有文件调 `preview_change("write_file", ...)`，确认返回 diff 且**文件内容没变**。

## 9. 小结

工具系统的设计主线是**把模型当不可靠调用方来防御**：参数容错、先读后写、错误消息即修复指令。下一章看这些工具如何被串进 ReAct 循环。
