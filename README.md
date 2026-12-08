# DiyAgent

一个仿 Claude Code 的本地编码 Agent，按阶段长出来，不是一次写完。

**当前阶段：S0 定桩 + S1 ReAct + S2 工具工程 + S5 Reflection（S3/S4 暂跳过）**

- S0：六个接口契约（事件流 / 状态机 / 工具 / 模型 / 装配器 / 轨迹）+ FakeLLM
- S1：单循环 ReAct + 三个工具 + CLI 流式渲染
- S2：七个工具（+ edit_file / glob / grep / web_fetch）+ 只读命令免审批 + 错误即观察
- S5：自审闭环——独立上下文的 verifier 核对**磁盘上的真实产物**，不通过就带着要求返工，教训写进 `traces/lessons.jsonl`

后面 S3/S4/S6~S9 只在这套骨架上往里填，**core/ 的签名不再改**。

---

## 跑起来

```bash
cd D:\Code\DiyAgent
uv sync                          # 按 uv.lock 建 .venv 并装齐依赖
uv run python -m diyagent --fake          # 不需要 API key，先验证骨架
uv run python tests/smoke_react.py        # 离线验收（22 项，不需要网络）

# 接真模型（LangChain ChatOpenAI）
copy .env.example .env                    # 填 API_KEY / MODEL / BASE_URL
uv run python -m diyagent "把 README.md 里所有 TODO 列出来"

# 看得清审查过程
uv run python -m diyagent --show-verifier "创建 nums.txt 写入 1 到 5，读回确认"
uv run python -m diyagent --reflect 2 "重构 tools/shell.py 里的命令拆分"   # 允许返工两次
uv run python -m diyagent --no-reflect "这个问题随便答一下就行"            # 关掉审查省钱
```

双击 `diyagent.cmd` 也行：不带参数时进入逐条输入模式，带参数就是单次任务。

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
  │        └─（无 tool_call）→ 进入审查
  │
  │        state: thinking ──► reflecting
  │            Verifier.check(task, answer, artifacts)   独立上下文，零工具
  │              artifacts = files_touched 里 **从磁盘重读** 的文件
  │                          + bash 的真实输出尾巴
  │              ├─ 通过 → state: done，交付
  │              └─ 不通过 → 注入「问题 + 返工要求」→ state: thinking → 继续循环
  │                          （返工次数上限 max_reflections，用完了原样交付并标红）
  │
  └─ Trajectory.finish + turn_end 事件
```

**唯一出口是 EventStream。** CLI、tracing、eval 回放、审查过程、将来的子 Agent 回传，全都是 Event 的消费者。所以 S1 里 CLI 只是一层薄薄的打印器，后面换 TUI 只动 `ui/`。

---

## 文件职责

```
diyagent/
  prompts.py         提示词文本（system / verifier / 返工 / 教训），改 prompt 不碰控制流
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
    reflect.py       Verifier / Verdict / Artifact / LessonStore  ← S5
  tools/
    fs.py            read_file / write_file / edit_file（路径限制在 cwd 内）
    search.py        glob / grep（跳过 .venv、二进制、.env）
    web.py           web_fetch（标准库，HTML 转纯文本）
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

审查这一层再加第三条：**审查的输入必须是产物，不是声明。** verifier 看到的是磁盘上的文件内容、真实的 exit_code 和命令输出。模型的自我汇报只当"待核实的声明"。

---

## 验收

S1：

| 场景 | 期望 |
|---|---|
| 让它读一个不存在的文件 | 它换路径重试，不崩，不卡死 |
| 让它改一个文件 | 先读、再写、报告改了什么；写前有审批 |
| 同一组失败调用重复 4 次 | `loop_detected` 中止，不是无限烧钱 |

S5：

| 场景 | 期望 |
|---|---|
| 只声称"我抓到了"但没有任何产物 | 审查判 fail，返工要求它留下证据 |
| 打回后补齐产物 | 第二次审查通过，答案里带原始输出 |
| 连续打回超过 `--reflect` 额度 | `verify_exhausted`，答案原样交付并标红，不判失败 |
| verifier 自己报错或输出不可解析 | fail-open 放行，事件标 `degraded`，绝不静默吞掉 |
| 同一个坑犯第二次 | 上一轮的教训作为一段提示注入，不再从零开始 |

`uv run python tests/smoke_react.py` 覆盖以上全部 + 状态机 + 越界路径 + 搜索/网页护栏，22 项。

---

## 下一层插在哪

| 阶段 | 新增文件 | 需要改的实现（签名不动） |
|---|---|---|
| ~~S5 Reflection~~ | ~~loop/reflect.py~~ | ✅ 已落地：verdict 出口 + 返工注入 + 教训库 |
| S3 上下文 | context/budget.py, context/compact.py | assembler.build() 换实现（当前已到 10k in/任务，该压了） |
| S4 会话 | session/store.py, session/compact.py | main 加 resume，Trajectory 已经能存能读 |
| S6 Plan&Execute | loop/plan.py | react.py 只负责跑单个 step |
| S7 MultiAgent | tools/task.py | plan.py 允许 step 派子 Agent；artifact 检查天然适配子 Agent 回传 |
| S8 Harness | harness/hooks.py, harness/evals.py | permissions 完整化，client 多模型，把 22 项升级成带评分的 eval |
| S9 交互 | ui/ 重写 | 无 |
