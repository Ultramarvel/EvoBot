"""配置模型与加载器（config.yaml + .env）。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from evobot.constants import (
    CURATOR_DEFAULT_ARCHIVE_AFTER_DAYS,
    CURATOR_DEFAULT_CONSOLIDATE,
    CURATOR_DEFAULT_INTERVAL_HOURS,
    CURATOR_DEFAULT_MIN_IDLE_HOURS,
    CURATOR_DEFAULT_STALE_AFTER_DAYS,
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_COMPRESSION_THRESHOLD,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MEMORY_CHAR_LIMIT,
    DEFAULT_MEMORY_NUDGE_INTERVAL,
    DEFAULT_MIN_SAVINGS_PCT,
    DEFAULT_MODEL,
    DEFAULT_PROTECT_FIRST_N,
    DEFAULT_PROTECT_LAST_N,
    DEFAULT_SKILL_NUDGE_INTERVAL,
    DEFAULT_SUMMARY_TARGET_RATIO,
    DEFAULT_TERMINAL_TIMEOUT,
    DEFAULT_USER_CHAR_LIMIT,
    INEFFECTIVE_BREAKER_STRIKES,
    SUMMARY_FAILURE_COOLDOWN_SECONDS,
    get_config_path,
    get_env_path,
    get_home,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    default: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = DEFAULT_API_KEY_ENV
    context_length: int = DEFAULT_CONTEXT_LENGTH

    def resolve_api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") or os.environ.get("OPENAI_API_KEY", "")


@dataclass
class AgentConfig:
    max_iterations: int = DEFAULT_MAX_ITERATIONS


@dataclass
class AuxiliaryTaskConfig:
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None


@dataclass
class AuxiliaryConfig:
    compression: AuxiliaryTaskConfig = field(default_factory=AuxiliaryTaskConfig)
    review: AuxiliaryTaskConfig = field(default_factory=AuxiliaryTaskConfig)
    curator: AuxiliaryTaskConfig = field(default_factory=AuxiliaryTaskConfig)

    def for_task(self, task: str) -> AuxiliaryTaskConfig:
        return getattr(self, task, AuxiliaryTaskConfig())


@dataclass
class CompressionConfig:
    enabled: bool = True
    threshold: float = DEFAULT_COMPRESSION_THRESHOLD
    target_ratio: float = DEFAULT_SUMMARY_TARGET_RATIO
    protect_first_n: int = DEFAULT_PROTECT_FIRST_N
    protect_last_n: int = DEFAULT_PROTECT_LAST_N
    min_savings_pct: float = DEFAULT_MIN_SAVINGS_PCT
    breaker_strikes: int = INEFFECTIVE_BREAKER_STRIKES
    summary_failure_cooldown_seconds: float = SUMMARY_FAILURE_COOLDOWN_SECONDS


@dataclass
class MemoryConfig:
    memory_enabled: bool = True
    user_profile_enabled: bool = True
    memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT
    user_char_limit: int = DEFAULT_USER_CHAR_LIMIT
    nudge_interval: int = DEFAULT_MEMORY_NUDGE_INTERVAL


@dataclass
class SkillsConfig:
    creation_nudge_interval: int = DEFAULT_SKILL_NUDGE_INTERVAL


@dataclass
class CuratorConfig:
    enabled: bool = True
    interval_hours: float = CURATOR_DEFAULT_INTERVAL_HOURS
    min_idle_hours: float = CURATOR_DEFAULT_MIN_IDLE_HOURS
    stale_after_days: int = CURATOR_DEFAULT_STALE_AFTER_DAYS
    archive_after_days: int = CURATOR_DEFAULT_ARCHIVE_AFTER_DAYS
    consolidate: bool = CURATOR_DEFAULT_CONSOLIDATE


@dataclass
class TerminalConfig:
    shell: str | None = None
    timeout: int = DEFAULT_TERMINAL_TIMEOUT


@dataclass
class AppConfig:
    home: Path = field(default_factory=get_home)
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    curator: CuratorConfig = field(default_factory=CuratorConfig)
    terminal: TerminalConfig = field(default_factory=TerminalConfig)


def _apply_section(target: Any, raw: Any) -> None:
    if not isinstance(raw, dict):
        return
    for key, val in raw.items():
        if hasattr(target, key) and val is not None:
            setattr(target, key, val)


def load_config(home: Path | str | None = None) -> AppConfig:
    resolved_home = get_home(home)
    env_file = get_env_path(resolved_home)
    if env_file.exists():
        load_dotenv(env_file, override=False)

    cfg = AppConfig(home=resolved_home)
    cfg_path = get_config_path(resolved_home)
    if cfg_path.exists():
        try:
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Failed to load config.yaml (%s); using defaults", exc)
            raw = {}
        if isinstance(raw, dict):
            _apply_section(cfg.model, raw.get("model"))
            _apply_section(cfg.agent, raw.get("agent"))
            _apply_section(cfg.compression, raw.get("compression"))
            _apply_section(cfg.memory, raw.get("memory"))
            _apply_section(cfg.skills, raw.get("skills"))
            _apply_section(cfg.curator, raw.get("curator"))
            _apply_section(cfg.terminal, raw.get("terminal"))
            aux_raw = raw.get("auxiliary")
            if isinstance(aux_raw, dict):
                for task_name in ("compression", "review", "curator"):
                    _apply_section(getattr(cfg.auxiliary, task_name), aux_raw.get(task_name))

    # 环境变量便捷覆盖
    if env_model := os.environ.get("EVOBOT_MODEL"):
        cfg.model.default = env_model
    if env_base := os.environ.get("EVOBOT_BASE_URL"):
        cfg.model.base_url = env_base
    return cfg
