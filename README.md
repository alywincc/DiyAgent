# DiyAgent

一个仿 Claude Code 的本地编码 Agent，按阶段长出来，不是一次写完。

**当前阶段：S0 定桩 + S1 ReAct**

- S0：六个接口契约（事件流 / 状态机 / 工具 / 模型 / 装配器 / 轨迹）+ FakeLLM
- S1：单循环 ReAct + 三个工具（read_file / write_file / bash）+ CLI 流式渲染

后面 S2~S9 只在这套骨架上往里填，**core/ 的签名不再改**。

---

## 跑起来

```bash
cd D:\Code\DiyAgent
uv sync                          # 按 uv.lock 建 .venv 并装齐依赖
uv run python -m diyagent --fake          # 不需要 API key，先验证骨架
uv run python tests/smoke_react.py        # 离线冒烟测试（不需要网络）

# 接真模型（LangChain ChatOpenAI）
copy .env.example .env                    # 填 API_KEY / MODEL / BASE_URL
uv run python -m diyagent "把 README.md 里所有 TODO 列出来"
```

`.env` 三个变量：`API_KEY`、`MODEL`（默认 `deepseek-chat`）、`BASE_URL`（默认 `https://api.deepseek.com/v1`）。
同名 `DIYAGENT_*` 优先级更高，方便一台机器跑多套配置。传输层是 `langchain_openai.ChatOpenAI`，
所以任何 OpenAI 兼容端点（DeepSeek、Moonshot、Qwen、vLLM、Ollama）改 `BASE_URL` 即可。

`--yes` 跳过写操作确认，`--cwd` 换工作目录，`--trace` 把轨迹落成 JSON。

只读命令（`ls` / `Get-ChildItem` / `git status` / `pytest` …）自动放行；改文件、删文件、
`git push`、重定向写盘这类才停下来问。判定在 `tools/shell.py::command_is_read_only`，
是保守的清单匹配，不是沙箱。

---

## 架构：一个回合

```
用户输入
  │
  ├─ Trajectory.new(cwd)                     轨迹：可序列化，后面 eval/replay 吃它
  ├─ state: idle ───────────────► thinking
  │
  ├─ for turn in 1..max_turns:
  │     ContextAssembler.build(history) ──► messages（S3 在这里换成分段预算）
  │     LLMClient.stream(messages, tools) ──► EventStream
  │        ├─ llm_delta    → CLI 逐字打印
  │        ├─ tool_call    → 权限闸 → ToolRegistry.call → ToolResult
  │        │                  └─ 失败也是 observation，回填给模型
  │        └─（无 tool_call）→ 最终答案，state: done
  │
  └─ Trajectory.finish + turn_end 事件
```

**唯一出口是 EventStream。** CLI、tracing、eval 回放、将来的子 Agent 回传，全都是 Event 的消费者。所以 S1 里 CLI 只是一层薄薄的打印器，后面换 TUI 只动 `ui/`。

---

## 文件职责

```
diyagent/
  prompts.py         提示词文本（不在循环里硬编码，改 prompt 不用碰控制流）
  config.py          环境配置，零依赖读 .env
  core/
    events.py        Event 类型 + EventSink          ← 定桩
    state.py         AgentState + 合法转移表          ← 定桩
    tool.py          Tool / ToolResult / 注册表       ← 定桩
    client.py        LLMClient + ChatOpenAI 实现 + FakeLLM ← 定桩
    assembler.py     ContextAssembler（现在最朴素）    ← 定桩，S3 换实现
    trajectory.py    Trajectory / TurnRecord          ← 定桩
  loop/
    react.py         ReAct 循环：唯一允许写状态机转移的地方
  tools/
    fs.py            read_file / write_file（路径限制在 cwd 内）
    shell.py         bash（Windows 走 PowerShell，POSIX 走 bash）
  ui/
    cli.py           EventStream → 终端
  main.py            CLI 入口、组装、审批回调
tests/
  smoke_react.py     离线验收：不需要网络
```

---

## 两条铁律（后面九层都靠这两条）

1. **ToolResult.render() 是模型看到工具输出的唯一文本通道。** 工具想说话必须走它。所以 S2 的错误即观察、S5 的反思注入、S7 的子 Agent 回传，都只是往同一条管道塞不同内容。
2. **handler 永不抛异常。** 失败也是一种 observation，不是崩溃。

---

## S1 的验收（跑这三条，全过才算完）

| 场景 | 期望 |
|---|---|
| 让它读一个不存在的文件 | 它换路径重试，不崩，不卡死 |
| 让它改一个文件 | 先读、再写、报告改了什么；写前有审批 |
| 同一组失败调用重复 4 次 | `loop_detected` 中止，不是无限烧钱 |

`python tests/smoke_react.py` 覆盖的就是这三条 + 状态机 + 越界路径。

---

## 下一层插在哪

| 阶段 | 新增文件 | 需要改的实现（签名不动） |
|---|---|---|
| S2 工具工程 | loop/batch.py, harness/permissions.py | tools/fs.py 加 edit/glob，shell 超时收紧 |
| S3 上下文 | context/sysprompt.py, context/budget.py | assembler.build() 换实现 |
| S4 会话 | session/store.py, context/compact.py | main 加 resume |
| S5 Reflection | loop/reflect.py | react.py 加 verdict 出口 |
| S6 Plan&Execute | loop/plan.py | react.py 只负责跑单个 step |
| S7 MultiAgent | tools/task.py | plan.py 允许 step 派子 Agent |
| S8 Harness | harness/hooks.py, harness/evals.py | permissions 完整化，client 多模型 |
| S9 交互 | ui/ 重写 | 无 |
