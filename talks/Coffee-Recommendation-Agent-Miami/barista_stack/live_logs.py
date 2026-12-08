"""Structured live event logging and CLI tailer for behind-the-scenes stage demos."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from barista_stack.config import RuntimeConfig, get_config

StageName = Literal[
    "USER",
    "SESSION",
    "LLM_THINK",
    "TOOL_CALL",
    "RAG_RESULT",
    "ADK_BRIDGE",
    "LLM_OUTPUT",
    "HOT_ADD",
    "CONFIG",
    "ERROR",
]


class LiveLogEvent(BaseModel):
    """Structured stage telemetry event emitted during agent turns and runtime changes."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    turn_id: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now().strftime("%H:%M:%S.%f")[:-3]
    )
    elapsed_ms: float = 0.0
    session_id: str = ""
    stage: StageName
    title: str
    detail: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class _TurnContext(BaseModel):
    """In-flight turn metadata bound across async/thread execution boundaries."""

    turn_id: str
    session_id: str
    started_perf: float


_CTX_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_TURN_CTX_VAR: ContextVar[Optional[_TurnContext]] = ContextVar(
    "_barista_live_turn_ctx", default=None
)
_CALLBACK_VAR: ContextVar[Optional[Callable[[LiveLogEvent], None]]] = ContextVar(
    "_barista_live_callback", default=None
)
_FALLBACK_TURN_CTX: Optional[_TurnContext] = None
_FALLBACK_CALLBACK: Optional[Callable[[LiveLogEvent], None]] = None

_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"
_ANSI_BOLD = "\033[1m"
_STAGE_ANSI: dict[str, str] = {
    "USER": "\033[97;44m",
    "SESSION": "\033[30;104m",
    "LLM_THINK": "\033[97;45m",
    "TOOL_CALL": "\033[30;43m",
    "RAG_RESULT": "\033[30;42m",
    "ADK_BRIDGE": "\033[30;46m",
    "LLM_OUTPUT": "\033[30;102m",
    "HOT_ADD": "\033[97;41m",
    "CONFIG": "\033[30;47m",
    "ERROR": "\033[97;41m",
}


def bind_live_turn_context(
    turn_id: str,
    session_id: str,
    started_perf: float,
    callback: Optional[Callable[[LiveLogEvent], None]] = None,
) -> None:
    """Bind the active turn context and optional event callback for this execution."""
    global _FALLBACK_TURN_CTX, _FALLBACK_CALLBACK
    ctx = _TurnContext(
        turn_id=turn_id,
        session_id=session_id,
        started_perf=started_perf,
    )
    _TURN_CTX_VAR.set(ctx)
    _CALLBACK_VAR.set(callback)
    with _CTX_LOCK:
        _FALLBACK_TURN_CTX = ctx
        _FALLBACK_CALLBACK = callback


def clear_live_turn_context() -> None:
    """Clear the active turn context and callback."""
    global _FALLBACK_TURN_CTX, _FALLBACK_CALLBACK
    _TURN_CTX_VAR.set(None)
    _CALLBACK_VAR.set(None)
    with _CTX_LOCK:
        _FALLBACK_TURN_CTX = None
        _FALLBACK_CALLBACK = None


def _get_active_turn_state() -> (
    tuple[Optional[_TurnContext], Optional[Callable[[LiveLogEvent], None]]]
):
    """Return the active turn context and callback, falling back across thread hops."""
    ctx = _TURN_CTX_VAR.get()
    cb = _CALLBACK_VAR.get()
    if ctx is not None or cb is not None:
        return ctx, cb
    with _CTX_LOCK:
        return _FALLBACK_TURN_CTX, _FALLBACK_CALLBACK


def emit_live_event(
    stage: StageName,
    title: str,
    detail: str = "",
    payload: Optional[dict[str, Any]] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
    elapsed_ms: Optional[float] = None,
    config: Optional[RuntimeConfig] = None,
) -> LiveLogEvent:
    """Create, persist (JSONL), and dispatch a LiveLogEvent without failing inference."""
    cfg = config or get_config()
    ctx, cb = _get_active_turn_state()

    resolved_turn_id = turn_id if turn_id is not None else (ctx.turn_id if ctx else "")
    resolved_session_id = (
        session_id if session_id is not None else (ctx.session_id if ctx else "")
    )
    if elapsed_ms is not None:
        resolved_elapsed_ms = round(float(elapsed_ms), 1)
    elif ctx is not None:
        resolved_elapsed_ms = round((time.perf_counter() - ctx.started_perf) * 1000.0, 1)
    else:
        resolved_elapsed_ms = 0.0

    event = LiveLogEvent(
        turn_id=resolved_turn_id,
        session_id=resolved_session_id,
        elapsed_ms=resolved_elapsed_ms,
        stage=stage,
        title=title,
        detail=detail,
        payload=payload or {},
    )

    try:
        log_path = cfg.live_log_path
        with _WRITE_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")
    except OSError:
        pass

    if cb is not None:
        try:
            cb(event)
        except Exception:
            pass

    return event


def read_recent_live_events(
    limit: int = 80,
    config: Optional[RuntimeConfig] = None,
) -> list[LiveLogEvent]:
    """Read up to the most recent `limit` LiveLogEvent entries from JSONL."""
    cfg = config or get_config()
    log_path = cfg.live_log_path
    if not log_path.exists():
        return []

    events: list[LiveLogEvent] = []
    try:
        with _WRITE_LOCK:
            lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    for line in lines[-max(1, int(limit)) :]:
        raw = line.strip()
        if not raw:
            continue
        try:
            events.append(LiveLogEvent.model_validate_json(raw))
        except Exception:
            continue
    return events


def clear_live_events(config: Optional[RuntimeConfig] = None) -> None:
    """Truncate the JSONL live event log file."""
    cfg = config or get_config()
    log_path = cfg.live_log_path
    try:
        with _WRITE_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
    except OSError:
        pass


def format_ansi_event(event: LiveLogEvent) -> str:
    """Render a colorized terminal line block for a single LiveLogEvent."""
    badge_color = _STAGE_ANSI.get(event.stage, "\033[97;40m")
    badge = f"{badge_color} {event.stage:<10} {_ANSI_RESET}"
    meta_parts = [event.timestamp]
    if event.elapsed_ms > 0:
        meta_parts.append(f"+{event.elapsed_ms:.0f}ms")
    if event.session_id:
        meta_parts.append(f"sess={event.session_id}")
    if event.turn_id:
        meta_parts.append(f"turn={event.turn_id}")
    meta = f"{_ANSI_DIM}[{' | '.join(meta_parts)}]{_ANSI_RESET}"

    lines = [f"{meta} {badge} {_ANSI_BOLD}{event.title}{_ANSI_RESET}"]
    if event.detail:
        for detail_line in event.detail.splitlines():
            lines.append(f"    {_ANSI_DIM}│{_ANSI_RESET} {detail_line}")
    return "\n".join(lines)


def _tail_live_logs(follow: bool, lines_count: int) -> int:
    """Print recent stage events and optionally follow live appends."""
    cfg = get_config()
    recent = read_recent_live_events(limit=lines_count, config=cfg)
    print(f"🎬 Coffee Barista Live Stage Logs ({cfg.live_log_path})")
    if not recent:
        print("  (waiting for interactions — trigger a prompt in :8501 or :8080/api/chat)")
    else:
        for ev in recent:
            print(format_ansi_event(ev))

    if not follow:
        return 0

    offset = cfg.live_log_path.stat().st_size if cfg.live_log_path.exists() else 0
    try:
        while True:
            time.sleep(0.15)
            if not cfg.live_log_path.exists():
                offset = 0
                continue
            size = cfg.live_log_path.stat().st_size
            if size < offset:
                offset = 0
                print(f"\n{_ANSI_DIM}── logs cleared ──{_ANSI_RESET}")
            if size > offset:
                with cfg.live_log_path.open("r", encoding="utf-8") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                    offset = fh.tell()
                for line in chunk.splitlines():
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        ev = LiveLogEvent.model_validate_json(raw)
                        print(format_ansi_event(ev), flush=True)
                    except Exception:
                        continue
    except KeyboardInterrupt:
        print("\nStopped tailing live logs.")
    return 0


def main() -> None:
    """CLI entrypoint for inspecting or tailing behind-the-scenes agent logs."""
    parser = argparse.ArgumentParser(
        description="View or tail behind-the-scenes logs for the Miami Barista Agent."
    )
    parser.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Follow live events continuously as interactions happen.",
    )
    parser.add_argument(
        "-n",
        "--lines",
        type=int,
        default=30,
        help="Number of recent events to print initially (default: 30).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing live events log and exit.",
    )
    args = parser.parse_args()

    if args.clear:
        clear_live_events()
        print("🧹 Cleared live stage logs.")
        return

    sys.exit(_tail_live_logs(follow=args.follow, lines_count=args.lines))


if __name__ == "__main__":
    main()
