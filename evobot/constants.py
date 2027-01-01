"""集中管理所有运行时路径与默认常量。"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 运行时目录路径（禁止在业务代码中硬编码 ~/.evobot）
# ---------------------------------------------------------------------------


def get_home(override: Path | str | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    env_home = os.environ.get("EVOBOT_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".evobot").resolve()


def get_config_path(home: Path | None = None) -> Path:
    return get_home(home) / "config.yaml"


def get_env_path(home: Path | None = None) -> Path:
    return get_home(home) / ".env"


def get_state_db_path(home: Path | None = None) -> Path:
    return get_home(home) / "state.db"


def get_memories_dir(home: Path | None = None) -> Path:
    return get_home(home) / "memories"


def get_skills_dir(home: Path | None = None) -> Path:
    return get_home(home) / "skills"


def get_skills_archive_dir(home: Path | None = None) -> Path:
    return get_skills_dir(home) / ".archive"


def get_skill_usage_path(home: Path | None = None) -> Path:
    return get_skills_dir(home) / ".usage.json"


def get_curator_state_path(home: Path | None = None) -> Path:
    return get_skills_dir(home) / ".curator_state"


def get_curator_reports_dir(home: Path | None = None) -> Path:
    return get_skills_dir(home) / ".curator_reports"


def get_logs_dir(home: Path | None = None) -> Path:
    return get_home(home) / "logs"


# ---------------------------------------------------------------------------
# 默认模型与 Agent 常量
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_API_KEY_ENV = "EVOBOT_API_KEY"
DEFAULT_CONTEXT_LENGTH = 128_000
DEFAULT_MAX_ITERATIONS = 90
AGENTS_MD_MAX_CHARS = 8_000

# ---------------------------------------------------------------------------
# F2: 记忆系统常量
# ---------------------------------------------------------------------------
MEMORY_ENTRY_DELIMITER = "\n§\n"
DEFAULT_MEMORY_CHAR_LIMIT = 2200
DEFAULT_USER_CHAR_LIMIT = 1375
DEFAULT_MEMORY_NUDGE_INTERVAL = 10

# ---------------------------------------------------------------------------
# F1: 技能系统与在线审查 / 离线 Curator 常量
# ---------------------------------------------------------------------------
DEFAULT_SKILL_NUDGE_INTERVAL = 10
REVIEW_MAX_ITERATIONS = 16
REVIEW_JOIN_TIMEOUT_SECONDS = 2.0
SKILL_PROMPT_DESC_LIMIT = 60
SKILL_MAX_FILE_CHARS = 100_000
SKILL_VIEW_MAX_CHARS = 20_000
SKILL_SUPPORT_DIRS = ("references", "templates", "scripts")

SKILL_STATE_ACTIVE = "active"
SKILL_STATE_STALE = "stale"
SKILL_STATE_ARCHIVED = "archived"
VALID_SKILL_STATES = {SKILL_STATE_ACTIVE, SKILL_STATE_STALE, SKILL_STATE_ARCHIVED}

CURATOR_DEFAULT_INTERVAL_HOURS = 24 * 7  # 7 days
CURATOR_DEFAULT_MIN_IDLE_HOURS = 2
CURATOR_DEFAULT_STALE_AFTER_DAYS = 14
CURATOR_DEFAULT_ARCHIVE_AFTER_DAYS = 30
CURATOR_DEFAULT_CONSOLIDATE = False
CURATOR_CLAIM_STALE_SECONDS = 3600.0
CURATOR_MAX_ITERATIONS = 30
CURATOR_TICKER_INTERVAL_SECONDS = 600.0

# ---------------------------------------------------------------------------
# F3: 多阶段上下文压缩常量
# ---------------------------------------------------------------------------
DEFAULT_COMPRESSION_THRESHOLD = 0.50
DEFAULT_SUMMARY_TARGET_RATIO = 0.20
DEFAULT_PROTECT_FIRST_N = 3
DEFAULT_PROTECT_LAST_N = 20
PRUNE_MIN_CHARS = 200
PRUNED_TOOL_PLACEHOLDER = "[Old tool output cleared to save context space]"
SKILL_PRUNED_MARKER_PREFIX = "[SKILL_PRUNED:"
INEFFECTIVE_BREAKER_STRIKES = 2
DEFAULT_MIN_SAVINGS_PCT = 10.0
SUMMARY_FAILURE_COOLDOWN_SECONDS = 600.0

# ---------------------------------------------------------------------------
# 终端工具常量
# ---------------------------------------------------------------------------
DEFAULT_TERMINAL_TIMEOUT = 60
MAX_TERMINAL_TIMEOUT = 300
TERMINAL_MAX_OUTPUT_CHARS = 20_000
