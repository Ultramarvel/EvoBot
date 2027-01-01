# AGENTS.md

本项目为 **EvoBot**（自进化通用智能体框架），所有协作 Agent 在此仓库工作时需遵守以下规范：

## 1. Git 提交规范（必须遵守）
- **每次完成代码、配置模板或文档修改后，必须执行一次 `git commit` 提交**，确保工作区保持干净。
- 提交前必须运行 `.\.venv\Scripts\pytest.exe -q` 确认全量测试通过。
- 提交信息使用简明中文（Conventional Commits 前缀，如 `feat:`、`fix:`、`docs:`、`chore:`）。
- 严禁提交 `.env`、`.venv/`、真实 API Key 或临时缓存目录。

## 2. 开发与测试约定
- 业务代码统一放在 `evobot/`，测试放在 `tests/`，演示脚本放在 `scripts/`。
- 路径与默认常量集中维护在 `evobot/constants.py`，禁止硬编码 `~/.evobot`。
- 所有单元测试不得依赖真实网络或 API Key（统一使用 `FakeLLM` 或 Mock）。
