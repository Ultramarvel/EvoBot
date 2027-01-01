"""EvoBot 命令行入口：Rich 交互式 REPL、斜杠命令、Curator 治理子命令与空闲定时检查。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from evobot.agent.ai_agent import EvoBot, create_default_registry
from evobot.agent.curator import load_state, maybe_run_curator, set_paused
from evobot.agent.llm_client import OpenAICompatClient
from evobot.config import AppConfig, load_config
from evobot.constants import (
    CURATOR_TICKER_INTERVAL_SECONDS,
    get_logs_dir,
    get_skills_dir,
    get_state_db_path,
)
from evobot.state.session_db import SessionDB
from evobot.tools import skill_usage

console = Console()


def _setup_logging(config: AppConfig, verbose: bool = False) -> None:
    logs_dir = get_logs_dir(config.home)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "evobot.log"
    handlers: list[logging.Handler] = [logging.FileHandler(log_file, encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _fmt_tool_arg_preview(tool_name: str, args: dict[str, Any]) -> str:
    if tool_name == "terminal":
        return str(args.get("command") or "")[:80]
    if tool_name in ("read_file", "write_file", "patch"):
        return str(args.get("path") or "")
    if tool_name == "memory":
        return f"{args.get('action')} ({args.get('target')})"
    if tool_name in ("skill_view", "skill_manage"):
        act = args.get("action")
        return f"{act} {args.get('name')}" if act else str(args.get("name") or "")
    if tool_name == "session_search":
        return str(args.get("query") or "(recent)")[:60]
    if tool_name == "web_search":
        return str(args.get("query") or "")[:60]
    if tool_name == "web_fetch":
        return str(args.get("url") or "")[:80]
    return json.dumps(args, ensure_ascii=False)[:60]


def _start_curator_background(
    config: AppConfig,
    client: OpenAICompatClient,
    registry: Any,
    agent: EvoBot,
    last_input_ts: list[float],
    stop_event: threading.Event,
) -> None:
    if not config.curator.enabled:
        return

    def _startup_check() -> None:
        try:
            maybe_run_curator(
                config,
                client=client,
                registry=registry,
                skills_dir=agent.skills_dir,
                idle_for_seconds=None,  # 启动时视作已满足空闲条件
                on_summary=lambda s: agent.push_notification(f"🧹 {s}"),
            )
        except Exception:
            logging.getLogger(__name__).exception("Startup curator check failed")

    def _ticker() -> None:
        while not stop_event.wait(CURATOR_TICKER_INTERVAL_SECONDS):
            try:
                idle_s = time.monotonic() - last_input_ts[0]
                maybe_run_curator(
                    config,
                    client=client,
                    registry=registry,
                    skills_dir=agent.skills_dir,
                    idle_for_seconds=idle_s,
                    on_summary=lambda s: agent.push_notification(f"🧹 {s}"),
                )
            except Exception:
                logging.getLogger(__name__).exception("Periodic curator check failed")

    threading.Thread(target=_startup_check, daemon=True, name="evobot-curator-boot").start()
    threading.Thread(target=_ticker, daemon=True, name="evobot-curator-ticker").start()


_SHEEP_ART = (
    '    ,~"~,~"~,\n'
    "  .(  ^   ^  ).\n"
    " (  =(  v  )=  )\n"
    "  `(  `---'  )'\n"
    "     ||   ||"
)


def _print_welcome_banner(agent: EvoBot, config: AppConfig) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(justify="left", no_wrap=True)
    grid.add_column(justify="left")

    art = Text(_SHEEP_ART, style="bold bright_yellow")
    info = Text()
    info.append("🐑 EvoBot ", style="bold bright_yellow")
    info.append("· 自进化AI助手 🏮\n", style="bold bright_red")
    info.append(f"模型: {agent.model}  ·  会话: {agent.session_id}\n", style="dim")
    info.append(f"目录: {config.home}\n", style="dim")
    info.append("命令: ", style="bold dim")
    info.append("/new  /compress  /usage  /skills  /memory  /sessions  /quit", style="bright_yellow")

    grid.add_row(art, info)
    console.print(
        Panel(
            grid,
            title="[bold bright_yellow]✨ 喜气洋洋 ✨[/bold bright_yellow]",
            box=box.ROUNDED,
            border_style="bright_red",
            padding=(0, 2),
        )
    )


def _print_skills_table(skills_dir: Path, *, include_archived: bool = False) -> None:
    usage = skill_usage.load_usage(skills_dir)
    items = skill_usage.discover_skills(skills_dir, include_archived=include_archived)
    table = Table(title="🐑 EvoBot 技能库 ✨", box=box.ROUNDED, border_style="bright_red")
    table.add_column("名称", style="bright_yellow")
    table.add_column("分类")
    table.add_column("状态")
    table.add_column("来源")
    table.add_column("使用次数", justify="right")
    table.add_column("描述")
    for item in items:
        rec = usage.get(item["name"], {})
        state = "archived" if item["archived"] else rec.get("state", "active")
        if rec.get("pinned"):
            state += " 📌"
        table.add_row(
            item["name"],
            item["category"],
            state,
            rec.get("created_by", "user"),
            str(rec.get("use_count", 0)),
            (item["description"] or "")[:60],
        )
    console.print(table)


def _handle_slash_command(cmd_line: str, agent: EvoBot, db: SessionDB) -> bool:
    """处理 REPL 斜杠命令；返回 True 表示退出循环。"""
    parts = cmd_line.strip().split()
    cmd = parts[0].lower()

    if cmd in ("/quit", "/exit", "/q"):
        db.end_session(agent.session_id, reason="exit")
        console.print("[bright_red]🏮 喜气洋洋，下次再见哦~ 🐑✨[/bright_red]")
        return True

    if cmd == "/new":
        new_sid = agent.start_new_session(reason="new")
        console.print(f"[bright_yellow]🐑 已开启新会话：{new_sid} ✨[/bright_yellow]")
        return False

    if cmd == "/compress":
        res = agent.compress_now(force=True, manual=True)
        console.print(
            f"[cyan]🗜 手动压缩完成（{res.stage}）：~{res.pre_tokens:,} → ~{res.post_tokens:,} tokens"
            f"（节省 {res.savings_pct:.0f}%）[/cyan]"
        )
        return False

    if cmd == "/usage":
        console.print(f"[bright_yellow]📊 {agent.format_usage_summary()}[/bright_yellow]")
        console.print(
            f"[dim]会话 {agent.session_id} · 技能迭代计数 {agent._iters_since_skill}/{agent._skill_nudge_interval} · "
            f"记忆轮次计数 {agent._turns_since_memory}/{agent._memory_nudge_interval} · "
            f"熔断无效计数 {agent.compressor.ineffective_compression_count}/{agent.compressor.breaker_strikes}[/dim]"
        )
        return False

    if cmd == "/skills":
        _print_skills_table(agent.skills_dir, include_archived="--all" in parts)
        return False

    if cmd == "/memory":
        if agent.memory_store is None:
            console.print("[yellow]当前未启用记忆存储。[/yellow]")
            return False
        agent.memory_store.load_from_disk()
        console.print(f"[bold bright_yellow]🐑 MEMORY.md[/bold bright_yellow] [dim]({agent.memory_store.usage_str('memory')})[/dim]:")
        for e in agent.memory_store.memory_entries or ["(空)"]:
            console.print(f"  • {e}")
        console.print(f"[bold bright_red]🏮 USER.md[/bold bright_red] [dim]({agent.memory_store.usage_str('user')})[/dim]:")
        for e in agent.memory_store.user_entries or ["(空)"]:
            console.print(f"  • {e}")
        return False

    if cmd == "/sessions":
        sessions = db.recent_sessions(limit=10)
        table = Table(title="🏮 最近对话足迹", box=box.ROUNDED, border_style="bright_yellow")
        table.add_column("ID", style="bright_yellow")
        table.add_column("标题")
        table.add_column("消息数", justify="right")
        table.add_column("开始时间")
        for s in sessions:
            ts = datetime.fromtimestamp(s["started_at"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            table.add_row(s["id"], s.get("title") or "(无标题)", str(s.get("message_count", 0)), ts)
        console.print(table)
        return False

    console.print(
        "[yellow]🐑 咩？没听懂这个命令。支持：/new /compress /usage /skills /memory /sessions /quit[/yellow]"
    )
    return False


class _ThinkingIndicator:
    """终端动态思考/执行动画（Rich Status），在流式首字到达或工具打印前自动收起。"""

    def __init__(self, target_console: Console) -> None:
        self._console = target_console
        self._status: Any = None

    def start(self, text: str = "🐑 思考中...") -> None:
        styled = f"[bright_yellow]{text}[/bright_yellow]"
        if self._status is not None:
            self._status.update(styled)
            return
        status = self._console.status(styled, spinner="dots")
        status.start()
        self._status = status

    def stop(self) -> None:
        if self._status is not None:
            try:
                self._status.stop()
            finally:
                self._status = None


def _run_chat(args: argparse.Namespace, config: AppConfig) -> int:
    if args.model:
        config.model.default = args.model
    if args.skill_nudge is not None:
        config.skills.creation_nudge_interval = int(args.skill_nudge)
    if args.memory_nudge is not None:
        config.memory.nudge_interval = int(args.memory_nudge)

    db = SessionDB(get_state_db_path(config.home))
    client = OpenAICompatClient(config)
    registry = create_default_registry()

    use_stream = not getattr(args, "no_stream", False)
    stream_line_open = [False]
    indicator = _ThinkingIndicator(console)

    def _on_text_delta(chunk: str) -> None:
        indicator.stop()
        if not stream_line_open[0]:
            console.print("[bold bright_yellow]🐑 EvoBot[/bold bright_yellow] ", end="")
        sys.stdout.write(chunk)
        sys.stdout.flush()
        stream_line_open[0] = True

    def _on_tool_call(name: str, targs: dict[str, Any]) -> None:
        indicator.stop()
        if stream_line_open[0]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_line_open[0] = False
        console.print(f"[dim yellow]✨ {name}: {_fmt_tool_arg_preview(name, targs)}[/dim yellow]")
        indicator.start(f"🐑 正在执行 {name}...")

    def _on_tool_result(name: str, targs: dict[str, Any], result_str: str) -> None:
        indicator.start("🐑 喜气洋洋思考中...")

    agent = EvoBot(
        config=config,
        client=client,
        registry=registry,
        db=db,
        session_id=args.resume,
        on_tool_call=_on_tool_call,
        on_tool_result=_on_tool_result,
        on_text_delta=_on_text_delta if use_stream else None,
    )
    agent.ensure_system_prompt()

    stop_event = threading.Event()
    last_input_ts = [time.monotonic()]
    _start_curator_background(config, client, registry, agent, last_input_ts, stop_event)

    _print_welcome_banner(agent, config)

    api_key = config.model.resolve_api_key()
    if not api_key or api_key.startswith("your-"):
        console.print(
            f"[yellow]提示：未配置有效的环境变量 {config.model.api_key_env}（或 OPENAI_API_KEY），"
            f"请先在 {config.home / '.env'} 中填入真实 API Key 后再发送消息。[/yellow]"
        )

    try:
        while True:
            for note in agent.drain_notifications():
                console.print(f"[dim magenta]{note}[/dim magenta]")
            try:
                user_text = console.input("[bold bright_red]🐑 你 > [/bold bright_red]").strip()
            except EOFError:
                db.end_session(agent.session_id, reason="exit")
                break
            except KeyboardInterrupt:
                console.print("\n[dim]🐑 输入 /quit 离开，或继续聊天~[/dim]")
                continue

            if not user_text:
                continue
            last_input_ts[0] = time.monotonic()

            if user_text.startswith("/"):
                if _handle_slash_command(user_text, agent, db):
                    break
                continue

            stream_line_open[0] = False
            indicator.start("🐑 喜气洋洋思考中...")
            try:
                turn = agent.run_conversation(user_text)
            except Exception as exc:
                indicator.stop()
                if stream_line_open[0]:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    stream_line_open[0] = False
                console.print(f"[red]调用失败：{exc}[/red]")
                continue
            finally:
                indicator.stop()

            if stream_line_open[0]:
                sys.stdout.write("\n")
                sys.stdout.flush()
                stream_line_open[0] = False
            if turn.interrupted:
                console.print("[yellow]🐑 本轮已中断。[/yellow]")
            elif turn.final_text and not turn.streamed:
                console.print("[bold bright_yellow]🐑 EvoBot[/bold bright_yellow]")
                console.print(Markdown(turn.final_text))
    finally:
        stop_event.set()
        db.close()
    return 0


def _run_curator_cmd(args: argparse.Namespace, config: AppConfig) -> int:
    skills_dir = get_skills_dir(config.home)
    skills_dir.mkdir(parents=True, exist_ok=True)
    sub = args.curator_cmd

    if sub == "status":
        state = load_state(skills_dir)
        console.print_json(data=state)
        return 0
    if sub == "pause":
        set_paused(skills_dir, True)
        console.print("[yellow]Curator 已暂停。[/yellow]")
        return 0
    if sub == "resume":
        set_paused(skills_dir, False)
        console.print("[green]Curator 已恢复。[/green]")
        return 0
    if sub == "pin":
        ok = skill_usage.set_pinned(skills_dir, args.skill, True)
        console.print(f"[green]已固定技能：{args.skill}[/green]" if ok else f"[red]未找到技能：{args.skill}[/red]")
        return 0 if ok else 1
    if sub == "unpin":
        ok = skill_usage.set_pinned(skills_dir, args.skill, False)
        console.print(f"[green]已取消固定：{args.skill}[/green]" if ok else f"[red]未找到技能：{args.skill}[/red]")
        return 0 if ok else 1
    if sub == "restore":
        ok, msg = skill_usage.restore_skill(skills_dir, args.skill)
        console.print(f"[green]{msg}[/green]" if ok else f"[red]{msg}[/red]")
        return 0 if ok else 1
    if sub == "run":
        do_cons = True if args.consolidate else config.curator.consolidate
        client = OpenAICompatClient(config) if do_cons else None
        registry = create_default_registry() if do_cons else None
        res = maybe_run_curator(
            config,
            client=client,
            registry=registry,
            skills_dir=skills_dir,
            force=bool(args.force or args.dry_run or args.consolidate),
            dry_run=bool(args.dry_run),
            consolidate=do_cons,
        )
        if res is None:
            console.print("[dim]未满足周期/空闲触发条件（可用 --force 强制运行）。[/dim]")
        else:
            console.print(f"[green]{res['summary']}[/green]")
            console.print(f"[dim]报告已写入：{res['report_path']}[/dim]")
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evobot", description="EvoBot — 自进化通用智能体框架")
    parser.add_argument("--home", default=None, help="覆盖 EVOBOT_HOME 数据目录")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志到 stderr")

    subparsers = parser.add_subparsers(dest="command")

    # chat (默认)
    p_chat = subparsers.add_parser("chat", help="启动交互式对话 REPL")
    p_chat.add_argument("--resume", default=None, help="续接指定 session_id")
    p_chat.add_argument("--model", default=None, help="覆盖默认模型名")
    p_chat.add_argument("--skill-nudge", type=int, default=None, help="覆盖技能沉淀迭代阈值（默认 10）")
    p_chat.add_argument("--memory-nudge", type=int, default=None, help="覆盖记忆审查轮次阈值（默认 10）")
    p_chat.add_argument("--no-stream", action="store_true", help="关闭流式输出，改为整段 Markdown 渲染")

    # curator
    p_cur = subparsers.add_parser("curator", help="离线技能生命周期治理")
    cur_sub = p_cur.add_subparsers(dest="curator_cmd", required=True)
    cur_sub.add_parser("status", help="查看 Curator 状态")
    p_crun = cur_sub.add_parser("run", help="执行一次 Curator 治理")
    p_crun.add_argument("--dry-run", action="store_true", help="仅预览，不修改技能库")
    p_crun.add_argument("--consolidate", action="store_true", help="启用 LLM 伞形去重合并")
    p_crun.add_argument("--force", action="store_true", help="忽略周期与空闲限制强制运行")
    cur_sub.add_parser("pause", help="暂停自动治理")
    cur_sub.add_parser("resume", help="恢复自动治理")
    p_pin = cur_sub.add_parser("pin", help="固定技能（跳过自动流转）")
    p_pin.add_argument("skill")
    p_unpin = cur_sub.add_parser("unpin", help="取消固定技能")
    p_unpin.add_argument("skill")
    p_restore = cur_sub.add_parser("restore", help="从归档恢复技能")
    p_restore.add_argument("skill")

    # skills
    p_sk = subparsers.add_parser("skills", help="查看本地技能库")
    sk_sub = p_sk.add_subparsers(dest="skills_cmd", required=True)
    p_slist = sk_sub.add_parser("list", help="列出技能")
    p_slist.add_argument("--all", action="store_true", help="包含已归档技能")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # 默认无子命令时自动进入 chat
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    known_cmds = {"chat", "curator", "skills", "-h", "--help"}
    if not raw_argv or (raw_argv[0] not in known_cmds and not raw_argv[0].startswith("-")):
        raw_argv = ["chat", *raw_argv]
    elif raw_argv[0].startswith("-") and not any(tok in known_cmds for tok in raw_argv):
        # 例如 `evobot --home ...` 无子命令时进入 chat
        if "-h" not in raw_argv and "--help" not in raw_argv:
            raw_argv.append("chat")

    args = parser.parse_args(raw_argv)
    config = load_config(args.home)
    _setup_logging(config, verbose=args.verbose)

    if args.command in (None, "chat"):
        if not hasattr(args, "resume"):
            args.resume = None
            args.model = None
            args.skill_nudge = None
            args.memory_nudge = None
            args.no_stream = False
        return _run_chat(args, config)
    if args.command == "curator":
        return _run_curator_cmd(args, config)
    if args.command == "skills" and args.skills_cmd == "list":
        _print_skills_table(get_skills_dir(config.home), include_archived=bool(args.all))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
