# EvoBot

EvoBot 是一个基于 Python 构建、带有自进化能力的个人 AI 助手，面向多轮工具调用与复杂长程任务场景设计。系统围绕「执行 — 沉淀 — 复用 — 治理」的闭环学习架构，能够在多轮任务执行中自动提炼并迭代可复用技能、持久化用户偏好与跨会话历史记忆，并在长程对话中通过分层上下文压缩平衡推理成本与任务连续性，旨在把零散的个人 AI 对话转化为可持续积累、可审计、可扩展的自主工作流。

![Python](https://img.shields.io/badge/Python-3.11+-3776ab.svg)
![SQLite](https://img.shields.io/badge/SQLite-WAL%20%2B%20FTS5-003b57.svg)
![OpenAI Compatible](https://img.shields.io/badge/LLM-OpenAI%20Compatible-412991.svg)
![Rich](https://img.shields.io/badge/CLI-Rich-f5a623.svg)
![Tests](https://img.shields.io/badge/Tests-31%20Passed-2ea44f.svg)

## 功能概览

- 闭环自进化学习：围绕执行、沉淀、复用与治理四个阶段持续积累可复用工作流经验
- 在线异步技能沉淀：累计达到 10 次工具调用迭代后，后台异步派生审查智能体提炼或修补技能，不阻塞主对话
- 渐进式技能复用：系统提示词仅注入紧凑技能索引，由模型在匹配任务时按需加载完整技能正文与支持文件
- 离线周期治理：空闲时依据活跃度自动执行「活跃 — 陈旧 — 归档」可恢复流转，并支持调用模型对重叠技能去重合并
- 分层持久化记忆：通过用户画像与项目环境双文件保存长期关键事实，结合 SQLite FTS5 提供跨会话全文历史检索
- 提示词缓存协同：严格切分稳定前缀与易变对话区，会话中产生的新记忆异步落盘而不动态篡改当前系统提示词
- 多阶段上下文压缩：依次执行无模型调用的工具结果剪枝、首尾保留中段摘要以及防震荡熔断控制
- 实用工具与流式交互：内置终端执行、文件读写补丁与免密钥联网搜索，支持终端流式响应与思考状态指示

## 核心设计

| 模块 | 解决痛点 | 核心机制 |
| --- | --- | --- |
| 技能沉淀与生命周期治理 | 复杂任务难以积累经验、长期沉淀后技能冗余过时 | 在线累计 10 次工具迭代异步派生审查智能体；复用采用 60 字符紧凑索引按需加载；离线空闲周期执行活跃、陈旧、归档流转及可选去重合并 |
| 分层记忆与缓存协同 | 向量记忆黑盒难审计、动态更新提示词破坏缓存 | 双结构化文件持久化用户画像与环境笔记，SQLite FTS5 承载跨会话历史检索；会话内冻结前缀快照，新记忆异步落盘不改写当前系统提示词 |
| 多阶段上下文压缩 | 全量摘要成本高、初始目标丢失与低收益死循环 | 阶段一确定性剪枝过期长工具输出；阶段二首尾保留、中段迭代摘要；阶段三在连续压缩收益低于阈值时触发熔断，暂停当前会话自动压缩 |

### 1. 技能沉淀与生命周期治理

系统将经验学习拆分为在线与离线两阶段。在线执行过程中，主循环持续统计跨轮次的工具调用迭代次数，累计满 10 次并在本轮产出有效回复后，在后台守护线程中派生受限审查智能体，基于当前对话快照完成技能提炼或既有技能修补。审查过程复用主会话缓存前缀，工具权限严格限制在记忆与技能读写范围内，不污染主会话记录。

在技能复用阶段，系统提示词仅注入按分类整理、描述截断在 60 字符以内的紧凑索引，完整操作步骤与参考文档按需按名称加载。离线治理无需常驻定时任务，在启动与终端空闲时自动检查周期（默认 7 天周期、2 小时空闲），对智能体创建的技能按活跃时间执行 14 天陈旧、30 天归档的可恢复状态流转，同时保护固定技能与用户手工编写的技能，并支持按需调用模型将重叠窄技能合并为类级伞形技能。

### 2. 分层记忆系统与 Prompt Cache 协同优化

记忆系统放弃难以审计的黑盒向量存储，采用人类可直接查阅的结构化文本与全文索引库相结合的方案：项目环境笔记与用户画像分别持久化在独立文件中并设置硬字符预算，写入前进行注入与密钥泄露安全扫描；跨会话对话历史写入开启预写日志模式的 SQLite 数据库，由 FTS5 全文索引自动同步，检索时自动排除当前会话及其压缩血缘链。

为最大化服务端提示词缓存命中率，请求内容被严格划分为稳定前缀与易变对话区。会话启动时捕获一次记忆冻结快照并持久化缓存当前系统提示词；会话中途新增或修改记忆会立即原子落盘，但不改动当前会话的系统提示词，仅在开启新会话或完成上下文压缩重建时刷新快照。

### 3. 多阶段上下文压缩

当上下文占用接近触发水位（默认窗口的 50%）时，压缩管线按成本从低到高分层处理：

1. 确定性工具结果剪枝：无需调用大模型，优先将受保护首尾区间之外、超过 200 字符的旧工具输出替换为单行高信息密度摘要，并为被清理的技能正文保留重载提示；若剪枝后已低于阈值则直接结束，保持会话与前缀缓存不变。
2. 首尾保留、中段摘要：完整保留头部前 3 条消息（守护初始任务目标）与按 20% 预算回溯的近期工作流，自动对齐工具调用与结果配对，仅将中段交给辅助模型按固定九段结构生成或迭代更新摘要；摘要失败时进入冷却并降级为静态占位。
3. 防震荡熔断机制：每次自动压缩后评估 Token 缩减比例，连续 2 次收益低于 10% 即触发熔断，暂停当前会话的自动压缩并向用户发出提示；熔断计数持久化在数据库中并随压缩子会话继承，开启新会话后重置，用户仍可随时通过命令手动压缩。

## 核心处理链路

```text
用户输入
  -> 加载冻结系统提示词（稳定前缀 + 记忆快照 + 紧凑技能索引）
  -> 检查上下文水位（必要时触发三阶段压缩管线）
  -> 流式调用大模型（支持工具调用与用量统计）
  -> 按需分发工具（终端 / 文件 / 联网 / 记忆 / 技能 / 历史检索）
  -> 写回 SQLite 会话库与 FTS5 索引
  -> 达到迭代阈值时异步派生后台审查智能体沉淀技能或记忆
```

## 技术栈

- 语言与运行环境：Python 3.11+
- 模型接入：OpenAI Python SDK（支持 OpenAI、Gemini、DeepSeek、Ollama 等 OpenAI 兼容协议）
- 持久化与检索：SQLite（WAL 模式 + FTS5 全文检索）、结构化 Markdown 与 JSON 文件存储
- 终端交互：Rich（流式输出、动态思考指示器、圆角卡片与表格）
- 配置与测试：PyYAML、python-dotenv、pytest

## 仓库结构

```text
.
├── evobot/                      # 核心源码包
│   ├── agent/                   # 主循环、模型客户端、提示词构建、后台审查、离线治理与上下文压缩
│   ├── state/                   # SQLite 会话持久化与 FTS5 全文检索
│   ├── tools/                   # 工具注册表、记忆、技能、检索、终端、文件与联网工具
│   ├── cli.py                   # 交互式命令行与治理子命令入口
│   ├── config.py                # 配置模型与加载器
│   ├── constants.py             # 路径与全局默认常量
│   └── utils.py                 # 原子写入、跨平台文件锁与通用工具
├── scripts/                     # 离线全流程演示脚本
├── tests/                       # 离线自动化单元测试（无外网依赖）
├── config.yaml.example          # 运行配置模板
├── .env.example                 # 环境变量模板
└── pyproject.toml               # 项目元数据与依赖定义
```

运行时数据默认保存在用户目录下的 `~/.evobot`（可通过环境变量 `EVOBOT_HOME` 自定义），包含会话数据库、双记忆文件、技能库目录、归档目录与治理报告。

## 启动前准备

最低要求：

- Python 3.11 及以上版本（推荐 3.12）
- 任意 OpenAI 兼容大模型服务的 API Key（如 Google Gemini、DeepSeek、OpenAI 或本地 Ollama）

## 配置模型

### 1. 安装依赖

推荐使用 `uv` 创建虚拟环境并安装：

macOS / Linux：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Windows PowerShell：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

### 2. 初始化配置与密钥

Windows PowerShell：

```powershell
New-Item -ItemType Directory -Force "$HOME\.evobot"
Copy-Item config.yaml.example "$HOME\.evobot\config.yaml"
Copy-Item .env.example "$HOME\.evobot\.env"
```

macOS / Linux：

```bash
mkdir -p ~/.evobot
cp config.yaml.example ~/.evobot/config.yaml
cp .env.example ~/.evobot/.env
```

编辑 `~/.evobot/config.yaml` 与 `~/.evobot/.env` 填入模型与密钥。例如使用 Google Gemini 免费 OpenAI 兼容接口：

```yaml
model:
  default: "gemini-3.5-flash-lite"
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  api_key_env: "GEMINI_API_KEY"
  context_length: 128000
```

```env
GEMINI_API_KEY=your_api_key
```

## 本地运行

启动流式交互对话终端：

Windows PowerShell：

```powershell
.\.venv\Scripts\evobot.exe
```

macOS / Linux：

```bash
.venv/bin/evobot
```

对话内支持的斜杠命令：

| 命令 | 说明 |
| --- | --- |
| `/new` | 结束当前会话并开启新会话，刷新记忆快照与技能索引，重置熔断计数 |
| `/compress` | 手动触发一次上下文压缩（不受自动压缩熔断限制） |
| `/usage` | 查看累计请求次数、提示词缓存命中率及各计数器状态 |
| `/skills` | 查看当前技能库及生命周期状态（追加 `--all` 可查看已归档技能） |
| `/memory` | 查看项目笔记与用户画像当前条目及字符预算占用 |
| `/sessions` | 查看最近保存的历史会话列表 |
| `/quit` | 正常结束当前会话并退出 |

离线治理与技能管理子命令：

```powershell
# 查看离线治理状态与最近报告
evobot curator status

# 预览生命周期流转（不修改任何文件）
evobot curator run --dry-run

# 强制执行一次治理并启用模型去重合并
evobot curator run --force --consolidate

# 固定技能（跳过自动流转）或从归档恢复
evobot curator pin <skill-name>
evobot curator restore <skill-name>

# 列出本地全部技能
evobot skills list --all
```

## 二次开发入口

第一次阅读代码，建议按以下顺序了解主链路：

1. [cli.py](evobot/cli.py)
2. [ai_agent.py](evobot/agent/ai_agent.py)
3. [prompt_builder.py](evobot/agent/prompt_builder.py)
4. [background_review.py](evobot/agent/background_review.py)
5. [curator.py](evobot/agent/curator.py)
6. [compressor.py](evobot/agent/compaction/compressor.py)
7. [memory_tool.py](evobot/tools/memory_tool.py)
8. [session_db.py](evobot/state/session_db.py)

## 测试与离线演示

全部单元测试均基于离线替身模型运行，不依赖真实网络与密钥：

```powershell
# 运行全部 31 项自动化测试
.\.venv\Scripts\pytest.exe -q

# 运行三大核心能力一键离线演示
.\.venv\Scripts\python.exe scripts\demo.py
```

## 常见问题

### 1. 发送消息后提示 401 鉴权失败

检查 `~/.evobot/.env` 中的密钥变量名是否与 `~/.evobot/config.yaml` 里的配置项一致，并确认已替换默认占位符。

### 2. 调用模型返回 404

确认当前服务商是否支持所填模型名称，以及接口地址是否指向 OpenAI 兼容路径（例如 Gemini 需以 `/v1beta/openai/` 结尾）。

### 3. 联网工具或海外模型接口连接超时

若本机通过代理访问外部网络，在启动终端前配置系统代理或设置 `HTTPS_PROXY` 环境变量即可生效。

### 4. 对话过长后提示自动压缩已暂停

当连续两次自动压缩的 Token 缩减幅度低于 10% 时，防震荡熔断会暂停当前会话的自动压缩以避免无效循环；此时可输入 `/compress` 手动压缩，或输入 `/new` 开启新会话。
