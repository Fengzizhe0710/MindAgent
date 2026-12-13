# 第八章 权限系统：给自由加上边界

> 本章目标：理解 `src/permissions.py` 的 allow/deny/confirm 判定、六种模式、shell 规则语义，以及评审式确认（写前预览 + 反馈拒绝）。
> 配套源码：`src/permissions.py`、`src/agent.py::_execute_tool`、`src/ui.py`；测试：`test/test_permissions.py`、`test/test_preview_budget.py`。

## 1. 从问题开始

`run_shell` 可以执行任意命令、写任意文件——没有权限系统的 agent 只是 demo，不敢放手用。需要的是：**本地可逆操作自由做，危险/难恢复的操作先确认**。

## 2. 判定顺序与六种模式

```python
def check_permission(tool_name, args, *, mode, cwd, plan_file) -> (action, message):
    # ① deny 规则永远优先（--bypassPermissions 也拦）
    # ② plan 模式：只读 + 仅允许写计划文件
    # ③ bypassPermissions：全放行（deny 除外）
    # ④ allow 规则放行
    # ⑤ 只读工具（read_file/list_files/grep_search）放行
    # ⑥ acceptEdits：写文件放行
    # ⑦ 危险命令、新建文件 → confirm
```

| 模式 | 语义 |
|---|---|
| `default` | 只读放行；危险命令、新建文件需确认 |
| `acceptEdits` | 写文件放行，其余同 default |
| `bypassPermissions` | 全部放行（deny 规则除外） |
| `plan` | 只读探索 + 仅允许写计划文件 |
| `dontAsk` | CI 模式：需确认的操作自动拒绝 |
| `auto` | shell 命令由小模型分类器判定 |

## 3. shell 规则的子命令语义

这是权限系统里工程含量最高的一段。run_shell 规则形如 `run_shell(npm test *)`，匹配语义：

- **复合命令先拆**：按 `&&` `||` `;` `|` 换行拆子命令（引号内的分隔符不拆、括号内不拆）；
- **allow**：每个子命令都命中规则（只读子命令豁免），或整条命令命中前缀——`npm test && rm x` 不会被 `npm test *` 放行；
- **deny**：任一子命令命中即拒；
- **匹配前剥离包装**：`timeout`/`time`/`nice`/`nohup`/环境变量赋值等——`timeout 30 npm test` 能被 `npm test *` 命中；
- **泛化存规则**：批准"此类都允许"时按子命令存泛化规则（首个词 + `*`；`git`/`npm` 等敏感动词取前两个词，防 `git *` 放行 push）。

## 4. 评审式确认：写前预览 + 反馈拒绝

confirm 不只回答 y/n/a：写类工具（write_file/edit_file）在确认前会展示**写前 unified diff**——删行红、增行绿，用户看到的是"将要落盘的确切改动"，而不是一个承诺。

```python
# agent._execute_tool 的 confirm 分支
diff = preview_change(tc["name"], tc["args"])  # tool.py：difflib 生成，失败降级为 None
if diff:
    self.ui.show_diff(diff)          # RichUI 红绿渲染
answer = self.ui.confirm(message)     # y / a / n / "reject: <反馈>"
```

拒绝可以带反馈：用户选 `r` 输入意见后，模型收到 `"User rejected this change with feedback: <反馈>"`，按反馈重做——确认从"二元开关"升级为"评审通道"。

一个值得注意的语义边界：**default 模式下编辑已有文件属"本地可逆操作"，直接放行、不弹确认**——所以 diff 预览实际只在"新建文件"确认时出现。

## 5. 计划模式的完整闭环

`--plan` 时系统提示词追加只读约束（第 4 章），权限层 deny 一切写入（除计划文件）与 shell。模型写完计划后调 `exit_plan_mode`，UI 给出四选项：

| 选项 | 行为 |
|---|---|
| 清空上下文执行 | 切 acceptEdits + 重建历史（只留批准的计划） |
| 保留上下文执行 | 切 acceptEdits + 正常回喂计划 |
| 逐条确认编辑 | 切 default + 正常回喂 |
| 继续规划 | 保持 plan 模式 + 回喂用户修改意见 |

`/approve` 时权限模式与系统提示词**同时还原**（`_base_system`），否则批准了模型还以为自己在计划模式。

## 6. 端到端追踪：一次被反馈拒绝的写入

```
模型：write_file({"file_path": "config.toml", "content": "覆盖为新配置"})
agent：preview_change → 展示 diff → 用户看到将覆盖关键配置
用户：r → 反馈"不要覆盖配置文件"
agent：不执行写入；回喂 "User rejected this change with feedback: 不要覆盖配置文件..."
模型：改用 write_file("config.local.toml") → 用户 y 放行
```

## 7. 练习

1. 读 `test_permissions.py` 的 `TestCompoundCommands`：理解"`npm test && rm x` 不被 `npm test *` 放行"；
2. 读 `test_preview_budget.py` 的 `TestConfirmPreview`：理解 diff 预览在 confirm 前发生、reject 不落盘；
3. 跑窄测试：`.venv/bin/python -m pytest test/test_permissions.py test/test_preview_budget.py -q`。

## 8. 小结

权限系统 = 判定顺序（deny 优先）+ 模式矩阵 + shell 子命令语义 + 评审式确认。软约束在提示词里，硬约束在这里——两层缺一不可。
