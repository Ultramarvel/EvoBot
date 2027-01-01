# 🐑 EvoBot — 带有自进化能力的个人 AI 助手

面向多轮工具调用与复杂长程任务场景设计的个人 AI 助手。系统围绕 **「执行 — 沉淀 — 复用 — 治理」** 的闭环学习架构，能够从复杂任务中沉淀并持续迭代可复用技能、持久化用户偏好与跨会话历史记忆，并在长程多轮执行中实现高效上下文治理。

> 聚焦「技能沉淀与生命周期治理」「分层记忆与 Prompt Cache 协同」「多阶段上下文压缩」三大核心能力，架构轻量、机制透明、全量离线测试覆盖。

---

## 闭环学习架构（执行 — 沉淀 — 复用 — 治理）

```mermaid
flowchart TD
    User["终端交互 CLI (Rich 流式输出)"] --> Loop["① 执行：EvoBot 主循环 (ai_agent.py)"]

    subgraph Prefix["③ 复用：稳定前缀区 (Session 内冻结缓存)"]
        PB["PromptBuilder"]
        Snap["冻结记忆快照 (MEMORY.md / USER.md)"]
        Idx["紧凑技能索引 (描述≤60字，按需 skill_view)"]
        PB --> Snap
        PB --> Idx
    end

    Loop --> PB
    Loop --> LLM["OpenAI 兼容客户端 (流式 + Auxiliary 路由)"]
    Loop --> Reg["ToolRegistry (排序 Schema + 分发侧白名单)"]
    Loop --> Comp["ContextCompressor 三阶段压缩管线"]
    Loop --> DB[("SessionDB (SQLite WAL + FTS5)")]

    Reg --> T1["基础与联网工具: terminal / read / write / patch / web_search / web_fetch"]
    Reg --> T2["记忆与检索: memory / session_search"]
    Reg --> T3["技能工具族: skills_list / skill_view / skill_manage"]

    Loop -- "② 沉淀：累计 10 次工具迭代 (异步守护线程)" --> BG["后台审查 Fork (共享前缀缓存 + 4工具白名单)"]
    BG --> T2
    BG --> T3

    CLI["启动 / 空闲定时检查"] -- "④ 治理：7天周期 + 2小时空闲" --> Cur["Curator 离线治理 (活跃-陈旧-归档 + 可选 LLM 伞形合并)"]
    Cur --> T3
```

---

## 三大核心设计

### 1. 技能沉淀与生命周期治理

针对智能体在重复复杂场景下难以积累经验、以及技能持续沉淀后易出现的冗余和过时问题，构建了 **「在线异步沉淀 + 离线周期治理」** 的两阶段自进化机制：

- **在线异步沉淀**（[`evobot/agent/background_review.py`](evobot/agent/background_review.py)）
  - 主循环跨 turn 维护工具调用迭代计数器（`creation_nudge_interval = 10`）；一旦本会话主动调用 `skill_manage` 即清零。
  - 当累计达到 **10 次工具调用迭代** 且本轮正常产出回复时，在后台守护线程中异步派生审查智能体（`max_iterations = 16`），依据对话快照按 **「修补已加载技能 → 修补已有伞形技能 → 补充支持文件 → 新建类级技能」** 的优先级提炼与修补经验，并内置反垃圾规则（忽略环境缺依赖、一次性叙事与未验证的失败路径）。
  - 审查 Fork **直接复用主会话已缓存的 System Prompt** 以共享前缀缓存，不写入主会话历史，并受**分发侧工具白名单**（仅 `memory` / `skill_manage` / `skill_view` / `skills_list`）强制约束。
- **渐进式披露复用**（[`evobot/agent/prompt_builder.py`](evobot/agent/prompt_builder.py)、[`evobot/tools/skills_tool.py`](evobot/tools/skills_tool.py)）
  - System Prompt 仅注入按分类排序的紧凑技能索引（每条描述截断至 **60 字符**），正文及 `references/`、`templates/`、`scripts/` 支持文件均在模型按需调用 `skill_view` 时动态加载，显著降低常驻上下文开销。
  - 每次 `skill_view` / `skill_manage` 同步刷新遥测时间戳；处于 `stale` 状态的技能被再次加载时自动复活为 `active`。
- **离线周期治理（Curator）**（[`evobot/agent/curator.py`](evobot/agent/curator.py)、[`evobot/tools/skill_usage.py`](evobot/tools/skill_usage.py)）
  - 无常驻 cron 进程，在进程启动及 REPL 空闲时按周期触发（默认 **7 天周期 / 2 小时空闲**，首次仅播种基线时间，配合 `_claim_ts` 防并发认领）。
  - **确定性状态流转**：仅治理 Agent 自建技能，依据 `last_activity_at` 自动执行 `active → stale (14天) → archived (30天)` 流转；归档移动至 `skills/.archive/` 且支持随时 `restore`，绝不物理删除；`pinned` 技能与年轻未使用技能自动受保护。
  - **可选 LLM 去重合并**：支持派生独立 Curator Fork 调用模型将重叠的窄技能蒸馏合并为类级「伞形技能」，归档被吸收的旧技能并输出 Markdown 治理报告。

---

### 2. 分层记忆系统与 Prompt Cache 协同优化

针对向量记忆黑盒难审计、动态修改提示词破坏服务端 **Prompt Cache** 的问题，设计了「结构化文件 + 全文检索库 + 冻结前缀快照」的分层记忆架构：

- **可审计双文件记忆**（[`evobot/tools/memory_tool.py`](evobot/tools/memory_tool.py)）
  - 使用人类可读的 `MEMORY.md`（环境/项目笔记，硬预算 **2,200 字符**）与 `USER.md`（用户画像与跨任务偏好，硬预算 **1,375 字符**），条目以 `\n§\n` 分隔，支持 `add` / `replace` / `remove` 精确管理。
  - 写入前经过**安全威胁扫描**（拦截 Prompt 注入、Shell 外泄指令、密钥明文与零宽隐形字符），采用跨平台文件锁与原子写落盘；超预算时返回当前全量条目引导模型先合并而非静默丢弃。
- **跨会话全文检索**（[`evobot/state/session_db.py`](evobot/state/session_db.py)、[`evobot/tools/session_search_tool.py`](evobot/tools/session_search_tool.py)）
  - 基于 **SQLite WAL + FTS5** 外部内容虚拟表与触发器自动同步 `user` / `assistant` 对话记录（不支持 FTS5 时探针自动降级 `LIKE`）。
  - `session_search` 对查询词做安全转义、按 BM25 排序并提取上下文片段，自动排除当前会话及其压缩血缘链，支持无词查询列出最近会话。
- **Prompt Cache 协同**（[`evobot/agent/prompt_builder.py`](evobot/agent/prompt_builder.py)）
  - 将请求严格切分为 **稳定前缀**（身份、工具引导、冻结记忆快照、确定性排序的工具 Schema 与技能索引、仅精确到日期的元信息）与 **易变对话区**。
  - 会话启动时捕获 `MemoryStore` 冻结快照并落库缓存 System Prompt；会话中调用 `memory` 写入的新记忆**即时落盘而不篡改当前 System Prompt**，仅在开启新会话或上下文压缩后刷新快照，最大化前缀缓存命中率（`/usage` 实时展示 `cached_tokens` 命中率）。

---

### 3. 多阶段上下文压缩

针对上下文全量摘要存在的推理成本高、初始目标丢失与反复低收益压缩死循环问题，构建了三阶段分层压缩管线（[`evobot/agent/compaction/`](evobot/agent/compaction/)）：

1. **阶段 1 — 无 LLM 确定性工具结果剪枝**（[`prune.py`](evobot/agent/compaction/prune.py)）
   - 上下文达到触发阈值（默认 `context_length × 50%`）时，优先扫描受保护首尾区间之外、长度 `> 200` 字符的过期 `tool` 消息，将其确定性替换为单行高信息密度摘要（如 `[terminal] ran \`pytest\` -> exit 0, 300 lines output`）；对已剪枝的 `skill_view` 输出保留规范重载提示 `[SKILL_PRUNED: content lost in compression; reload with skill_view(name='...')]`。
   - 剪枝后若已低于阈值则直接返回，**零 LLM 调用、不拆 Session、不破坏前缀缓存**。
2. **阶段 2 — 首尾保留、中段压缩的分段摘要**（[`compressor.py`](evobot/agent/compaction/compressor.py)、[`summary.py`](evobot/agent/compaction/summary.py)）
   - 保护头部前 `3` 条消息（完整保留初始任务目标）与按 `20%` 预算动态回溯的近期执行尾部，切分边界自动对齐至完整的 `assistant(tool_calls)` + `tool` 消息组，并通过 `sanitize_tool_pairs` 兜底修复孤儿或缺失结果。
   - 中段交由辅助模型按固定 9 段模板（`Goal` / `Constraints & Preferences` / `Completed Actions` / `Active State` / `Blocked` / `Key Decisions` / `Resolved Questions` / `Relevant Files` / `Critical Context`）生成或**迭代更新**摘要；摘要模型异常时自动进入 `600s` 冷却并降级静态占位。
   - 摘要完成后自动拆分并持久化子 Session（`parent_session_id` 关联血缘），并借此时机刷新冻结记忆快照与技能索引。
3. **阶段 3 — 防震荡熔断机制**（[`guard.py`](evobot/agent/compaction/guard.py)）
   - 每次自动压缩后评估 Token 缩减率 `savings_pct`；若低于阈值（默认 `10%`）则累加无效计数，否则清零。
   - 连续达到 **2 次** 无效压缩即触发熔断，暂停当前 Session 的自动压缩并向用户发出一次性提示；计数持久化于 SQLite 且由压缩子 Session 继承，开启 `/new` 新会话后重置，用户亦可通过 `/compress` 手动绕过。

---

## 内置工具与交互特性

- **11 个内置工具**：
  - 本地执行：`terminal`（危险命令黑名单 + 超时 + 头尾截断）、`read_file`、`write_file`、`patch`
  - 联网检索（免 API Key）：`web_search`（DuckDuckGo HTML/Lite）、`web_fetch`（公网网页/JSON 抓取）
  - 自进化核心：`memory`、`session_search`、`skills_list`、`skill_view`、`skill_manage`
- **流式交互与模型兼容**：
  - 支持 OpenAI 兼容协议流式输出（含 `stream_options.include_usage` 用量统计与降级兼容），完整保留 Gemini 3+ 工具调用所需的 `thought_signature`。
  - 终端内置 Rich 旋转思考/执行状态提示与红金小羊主题界面，支持 `/new`、`/compress`、`/usage`、`/skills`、`/memory`、`/sessions`、`/quit` 斜杠命令。

---

## 目录结构

```text
evobot/
├─ cli.py                      # Rich 交互式 REPL、斜杠命令、Curator/Skills 子命令
├─ config.py                   # config.yaml + .env 配置加载与 Auxiliary 路由配置
├─ constants.py                # 集中路径与全部默认常量配置
├─ utils.py                    # 跨平台原子写、O_EXCL 文件锁、唯一子串替换
├─ state/
│  └─ session_db.py            # SQLite WAL + FTS5 外部内容表、触发器与血缘管理
├─ agent/
│  ├─ ai_agent.py              # EvoBot 主循环、迭代计数器、压缩与审查编排
│  ├─ llm_client.py            # OpenAI 兼容流式/非流式客户端、重试与 FakeLLM
│  ├─ prompt_builder.py        # 稳定前缀构建、记忆引导与 60 字紧凑技能索引
│  ├─ background_review.py     # 异步守护线程审查 Fork 与分发侧白名单
│  ├─ curator.py               # 空闲周期治理、确定性状态流转与 LLM 伞形合并
│  └─ compaction/              # 三阶段上下文压缩管线
│     ├─ prune.py              # 阶段 1：确定性工具结果剪枝
│     ├─ summary.py            # 阶段 2：9 段式迭代摘要与失败占位
│     ├─ guard.py              # 阶段 3：防震荡熔断守卫
│     └─ compressor.py         # 切分对齐、tool 配对修复与三阶段编排
└─ tools/
   ├─ registry.py              # 确定性排序 Schema 注册表与白名单分发
   ├─ memory_tool.py           # MEMORY.md / USER.md 存储、威胁扫描与冻结快照
   ├─ session_search_tool.py   # FTS5 跨会话检索工具
   ├─ skill_usage.py           # 技能遥测、状态机与 .archive/ 可恢复归档
   ├─ skills_tool.py           # skills_list / skill_view 渐进式加载
   ├─ skill_manager_tool.py    # skill_manage CRUD 与路径穿越防护
   ├─ terminal_tool.py         # 安全终端工具
   ├─ file_tools.py            # 文件读写与唯一补丁工具
   └─ web_tools.py             # 免 Key 联网搜索与网页抓取
scripts/
└─ demo.py                     # 离线一键演示脚本（覆盖全部三大核心能力）
tests/                         # 12 个测试文件、31 项全离线自动化单测
```

---

## 快速开始

### 1. 安装依赖

要求 Python `>= 3.11`（推荐使用 `uv`）：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

### 2. 配置模型与密钥

将数据目录模板复制到 `~/.evobot/`（或通过 `EVOBOT_HOME` 自定义目录）：

```powershell
New-Item -ItemType Directory -Force "$HOME\.evobot"
Copy-Item config.yaml.example "$HOME\.evobot\config.yaml"
Copy-Item .env.example "$HOME\.evobot\.env"
```

在 `~/.evobot/.env` 中填入密钥（支持 DeepSeek、Google Gemini OpenAI 兼容接口、OpenAI 或本地 Ollama），例如使用 Gemini 免费 API：

```yaml
# ~/.evobot/config.yaml
model:
  default: "gemini-3.5-flash-lite"
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  api_key_env: "GEMINI_API_KEY"
  context_length: 128000
```

```env
# ~/.evobot/.env
GEMINI_API_KEY=AIzaSy你的密钥
```

### 3. 启动交互终端与治理命令

```powershell
# 启动流式交互 REPL
.\.venv\Scripts\evobot.exe

# 快速体验技能沉淀（将触发阈值临时调为 3 次工具迭代）
.\.venv\Scripts\evobot.exe chat --skill-nudge 3

# 离线 Curator 治理命令
.\.venv\Scripts\evobot.exe curator status
.\.venv\Scripts\evobot.exe curator run --dry-run
.\.venv\Scripts\evobot.exe curator run --force --consolidate
.\.venv\Scripts\evobot.exe curator pin <skill-name>
.\.venv\Scripts\evobot.exe curator restore <skill-name>

# 查看本地技能库
.\.venv\Scripts\evobot.exe skills list --all
```

### 4. 一键离线演示与全量测试（无需网络与 API Key）

```powershell
# 运行全部 31 项自动化单元测试
.\.venv\Scripts\pytest.exe -v

# 运行三大核心能力端到端离线演示
.\.venv\Scripts\python.exe scripts\demo.py
```

---

## 关键参数速查

| 模块 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| 在线技能沉淀 | `skills.creation_nudge_interval` | `10` | 跨 turn 累计工具调用迭代触发阈值 |
| 在线记忆审查 | `memory.nudge_interval` | `10` | 用户对话轮次触发阈值 |
| 后台审查 Fork | `REVIEW_MAX_ITERATIONS` | `16` | 异步守护线程最大迭代数 |
| 渐进式披露 | `SKILL_PROMPT_DESC_LIMIT` | `60` | 注入 System Prompt 的描述截断长度 |
| 离线 Curator | `interval_hours` / `min_idle_hours` | `168h` / `2h` | 7 天周期 + 2 小时空闲触发 |
| 生命周期流转 | `stale_after_days` / `archive_after_days` | `14d` / `30d` | `active → stale → archived` 阈值 |
| 结构化记忆 | `memory_char_limit` / `user_char_limit` | `2200` / `1375` | `MEMORY.md` / `USER.md` 字符硬上限 |
| 上下文压缩 | `threshold` / `protect_first_n` / `target_ratio` | `0.50` / `3` / `0.20` | 触发水位 / 头部保护条数 / 尾部预算比例 |
| 确定性剪枝 | `PRUNE_MIN_CHARS` | `200` | 触发阶段 1 工具输出剪枝的最小字符数 |
| 防震荡熔断 | `min_savings_pct` / `breaker_strikes` | `10%` / `2` | 连续低收益触发熔断暂停自动压缩 |
