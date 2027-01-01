"""EvoBot 一键面试演示脚本（离线 FakeLLM，无需 API Key，完整演示三大核心能力）。"""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from evobot.agent.ai_agent import EvoBot, create_default_registry
from evobot.agent.compaction.compressor import ContextCompressor
from evobot.agent.curator import apply_automatic_transitions, maybe_run_curator
from evobot.agent.llm_client import FakeLLM, LLMResponse, Usage
from evobot.agent.prompt_builder import build_skills_index
from evobot.config import load_config
from evobot.constants import SKILL_STATE_ARCHIVED, SKILL_STATE_STALE
from evobot.state.session_db import SessionDB
from evobot.tools import skill_usage
from evobot.utils import atomic_json_write, atomic_write

console = Console()


def _tc(cid: str, name: str, args: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _resp(content: str | None = None, tool_calls: list[dict] | None = None, pt: int = 800, ct: int = 640) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=Usage(prompt_tokens=pt, completion_tokens=30, cached_tokens=ct),
    )


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def demo_f1_skills_and_curator(root: Path) -> None:
    console.print(Panel("[bold cyan]特性 1：技能沉淀与生命周期治理（在线异步沉淀 + 离线周期治理）[/bold cyan]"))
    home = root / "f1"
    cfg = load_config(home)
    cfg.skills.creation_nudge_interval = 10
    cfg.memory.nudge_interval = 0
    cfg.compression.enabled = False

    sample = home / "app.log"
    atomic_write(sample, "ERROR timeout connecting to redis\n")

    script = [_resp(tool_calls=[_tc(f"c{i}", "read_file", {"path": str(sample)})]) for i in range(10)]
    script.append(_resp(content="已完成 10 轮日志排查。"))
    script.append(
        _resp(
            tool_calls=[
                _tc(
                    "bg1",
                    "skill_manage",
                    {
                        "action": "create",
                        "name": "redis-timeout-triage",
                        "category": "ops",
                        "content": (
                            "---\nname: redis-timeout-triage\n"
                            "description: Diagnose Redis connection timeouts and check sentinel quorum in production\n"
                            "---\n# Redis Timeout Triage\n1. Inspect app.log and sentinel quorum.\n"
                        ),
                    },
                )
            ]
        )
    )
    script.append(_resp(content="已提炼技能 redis-timeout-triage。"))

    llm = FakeLLM(script)
    agent = EvoBot(config=cfg, client=llm, cwd=home)
    turn = agent.run_conversation("帮我排查 Redis 连接超时问题")
    assert turn.tool_iterations == 10
    assert agent._bg_review_thread is not None
    agent._bg_review_thread.join(timeout=5.0)

    idx = build_skills_index(agent.skills_dir)
    assert "redis-timeout-triage:" in idx
    console.print(f"[green]✓ 在线沉淀成功[/green]：累计 {turn.tool_iterations} 次工具迭代触发后台审查，生成技能索引：")
    console.print(f"[dim]{idx}[/dim]")

    # 离线 Curator：活跃 -> 陈旧 -> 归档 + 伞形合并
    now = datetime.now(timezone.utc)
    usage = skill_usage.load_usage(agent.skills_dir)
    usage["redis-timeout-triage"]["last_activity_at"] = (now - timedelta(days=15)).isoformat()
    usage["redis-timeout-triage"]["use_count"] = 2
    atomic_json_write(agent.skills_dir / ".usage.json", usage)

    r_stale = apply_automatic_transitions(agent.skills_dir, now=now)
    assert skill_usage.load_usage(agent.skills_dir)["redis-timeout-triage"]["state"] == SKILL_STATE_STALE
    console.print(f"[green]✓ 离线流转 15 天未用 → stale[/green]：{r_stale['counts']}")

    usage = skill_usage.load_usage(agent.skills_dir)
    usage["redis-timeout-triage"]["last_activity_at"] = (now - timedelta(days=31)).isoformat()
    atomic_json_write(agent.skills_dir / ".usage.json", usage)
    r_arch = apply_automatic_transitions(agent.skills_dir, now=now)
    assert skill_usage.load_usage(agent.skills_dir)["redis-timeout-triage"]["state"] == SKILL_STATE_ARCHIVED
    console.print(f"[green]✓ 离线流转 31 天未用 → archived（可恢复，不物理删除）[/green]：{r_arch['counts']}")

    ok_rest, msg = skill_usage.restore_skill(agent.skills_dir, "redis-timeout-triage")
    assert ok_rest
    console.print(f"[green]✓ 归档恢复成功[/green]：{msg}")

    # 演示 LLM 去重合并
    atomic_write(
        agent.skills_dir / "ops" / "redis-sentinel-tip" / "SKILL.md",
        "---\nname: redis-sentinel-tip\ndescription: Quick sentinel quorum tip\n---\nCheck quorum=2.",
    )
    skill_usage.record_created(agent.skills_dir, "redis-sentinel-tip", agent_created=True, category="ops")
    cur_llm = FakeLLM(
        [
            _resp(
                tool_calls=[
                    _tc(
                        "m1",
                        "skill_manage",
                        {
                            "action": "patch",
                            "name": "redis-timeout-triage",
                            "old_string": "1. Inspect app.log and sentinel quorum.",
                            "new_string": "1. Inspect app.log and sentinel quorum (ensure quorum=2).",
                        },
                    ),
                    _tc("m2", "skill_manage", {"action": "delete", "name": "redis-sentinel-tip"}),
                ]
            ),
            _resp(content="已将 redis-sentinel-tip 吸收进伞形技能 redis-timeout-triage 并归档旧技能。"),
        ]
    )
    cur_res = maybe_run_curator(
        cfg,
        client=cur_llm,
        registry=create_default_registry(),
        skills_dir=agent.skills_dir,
        force=True,
        consolidate=True,
    )
    assert cur_res is not None
    console.print(f"[green]✓ LLM 伞形去重合并完成[/green]：报告 -> {cur_res['report_path']}\n")


def demo_f2_memory_and_prompt_cache(root: Path) -> None:
    console.print(Panel("[bold cyan]特性 2：分层记忆系统与 Prompt Cache 协同优化[/bold cyan]"))
    home = root / "f2"
    cfg = load_config(home)
    cfg.skills.creation_nudge_interval = 0
    cfg.memory.nudge_interval = 0
    db = SessionDB(home / "state.db")

    # 历史会话供 FTS5 检索
    hist_sid = db.create_session(model=cfg.model.default)
    db.append_message(hist_sid, "user", content="我们在生产集群选择了 ClickHouse 存储埋点日志。")
    db.append_message(hist_sid, "assistant", content="已记录 ClickHouse 埋点方案。")

    llm = FakeLLM(
        [
            _resp(
                tool_calls=[
                    _tc("mem1", "memory", {"action": "add", "target": "user", "content": "User prefers concise Chinese."})
                ],
                pt=1000,
                ct=0,
            ),
            _resp(content="已持久化到 USER.md。", pt=1150, ct=1000),
            _resp(tool_calls=[_tc("ss1", "session_search", {"query": "ClickHouse"})], pt=1220, ct=1150),
            _resp(content="历史会话显示我们使用 ClickHouse 存储埋点日志。", pt=1350, ct=1220),
        ]
    )
    agent = EvoBot(config=cfg, client=llm, db=db)
    agent.run_conversation("记住我偏好简洁中文回答")
    agent.run_conversation("之前我们埋点日志选了什么数据库？")

    hashes = [_sha8(c["messages"][0]["content"]) for c in llm.calls]
    assert len(set(hashes)) == 1
    console.print(f"[green]✓ 会话内 4 次请求的 System Prompt SHA256 完全一致[/green]：{hashes[0]}（写入记忆未破坏前缀缓存）")
    console.print(f"[green]✓ 缓存命中统计[/green]：{agent.format_usage_summary()}")

    agent.start_new_session()
    assert "User prefers concise Chinese." in agent.ensure_system_prompt()
    console.print(
        f"[green]✓ 新会话刷新冻结快照[/green]：新 System Prompt SHA256={_sha8(agent.ensure_system_prompt())}（已载入 USER.md）\n"
    )
    db.close()


def demo_f3_three_stage_compaction(root: Path) -> None:
    console.print(Panel("[bold cyan]特性 3：多阶段上下文压缩（剪枝 → 分段摘要 → 防震荡熔断）[/bold cyan]"))
    home = root / "f3"
    db = SessionDB(home / "state.db")
    sid = db.create_session(model="demo")

    # 阶段 1：零 LLM 剪枝
    big_out = json.dumps({"exit_code": 0, "output": "\n".join(f"test_{i} PASSED" for i in range(300)), "timed_out": False})
    msgs_s1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "初始目标：修复支付模块单测"},
        {"role": "assistant", "content": "先跑一遍 pytest。"},
        {"role": "assistant", "content": "", "tool_calls": [_tc("t1", "terminal", {"command": "pytest"})]},
        {"role": "tool", "tool_call_id": "t1", "name": "terminal", "content": big_out},
        {"role": "assistant", "content": "单测日志已获取。"},
        {"role": "user", "content": "继续检查边界条件。"},
        {"role": "assistant", "content": "好的。"},
    ]
    llm1 = FakeLLM()
    comp1 = ContextCompressor(client=llm1, context_length=3000, threshold_percent=0.50)
    r1 = comp1.compress(msgs_s1, force=False)
    assert r1.stage == "prune_only" and len(llm1.calls) == 0
    console.print(
        f"[green]✓ 阶段 1 确定性剪枝达标[/green]：~{r1.pre_tokens} → ~{r1.post_tokens} tokens，"
        f"剪枝 {r1.pruned_count} 条，LLM 调用次数 = {len(llm1.calls)}"
    )

    # 阶段 2 + 阶段 3：分段摘要与连续 2 次低收益熔断
    dense = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "初始目标：完成订单服务重构"},
        {"role": "assistant", "content": "收到。"},
    ]
    for i in range(4):
        dense.append({"role": "user", "content": f"步骤 {i} " + ("detail " * 40)})
        dense.append({"role": "assistant", "content": f"结果 {i} " + ("output " * 40)})
    dense.append({"role": "user", "content": "最后验证部署脚本"})
    dense.append({"role": "assistant", "content": "正在验证"})

    llm2 = FakeLLM(
        aux_script=[
            _resp(content="## Goal\n完成订单服务重构。\n## Active State\n验证部署脚本。"),
            _resp(content="ultra verbose bloated summary " * 400),
            _resp(content="ultra verbose bloated summary " * 400),
        ]
    )
    comp2 = ContextCompressor(client=llm2, context_length=1200, threshold_percent=0.50, db=db, session_id=sid)
    r_ok = comp2.compress(dense, force=True)
    assert r_ok.stage == "summary" and r_ok.messages[:3] == dense[:3] and r_ok.messages[-2:] == dense[-2:]
    console.print(
        f"[green]✓ 阶段 2 首尾保留中段摘要[/green]：~{r_ok.pre_tokens} → ~{r_ok.post_tokens} tokens"
        f"（节省 {r_ok.savings_pct:.0f}%，头 3 条与尾部原样保留）"
    )

    comp2.compress(dense, force=True, manual=False)
    comp2.compress(dense, force=True, manual=False)
    allowed, reason = comp2.should_compress(900)
    assert allowed is False and reason == "ineffective"
    console.print(
        f"[green]✓ 阶段 3 防震荡熔断生效[/green]：连续 {comp2.ineffective_compression_count} 次收益 <10%，"
        f"should_compress -> ({allowed}, '{reason}')；手动 /compress 仍可绕过：{comp2.should_compress(900, ignore_guard=True)}\n"
    )
    db.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        demo_f1_skills_and_curator(root)
        demo_f2_memory_and_prompt_cache(root)
        demo_f3_three_stage_compaction(root)
    console.print("[bold green]全部三大核心特性演示与断言通过！[/bold green]")


if __name__ == "__main__":
    main()
