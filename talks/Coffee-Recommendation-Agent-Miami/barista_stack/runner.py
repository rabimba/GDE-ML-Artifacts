"""ADK InMemoryRunner wrapper with turn telemetry and sync/async Streamlit safety."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import queue
import time
import uuid
from typing import Any, Callable, Iterator, Literal, Optional

from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import BaseModel, Field

from agent import build_barista_agent
from barista_stack.config import RuntimeConfig, get_config
from barista_stack.live_logs import (
    LiveLogEvent,
    bind_live_turn_context,
    clear_live_turn_context,
    emit_live_event,
)
from barista_stack.tools import (
    ToolCallTrace,
    clear_tool_traces,
    pop_tool_traces,
    set_active_tool_config,
)


class TurnTelemetry(BaseModel):
    """Structured telemetry and output for a single Barista agent turn."""

    session_id: str
    user_id: str
    llm_provider: str
    model_name: str
    rag_mode: str
    response_text: str
    thinking_text: str = ""
    tool_traces: list[ToolCallTrace] = Field(default_factory=list)
    adk_events: list[dict[str, Any]] = Field(default_factory=list)
    ttft_ms: float = 0.0
    total_latency_ms: float = 0.0


def _active_model_name(config: RuntimeConfig) -> str:
    """Return the configured model identifier for the active LLM provider."""
    if config.llm_provider == "ollama":
        return config.ollama_model
    return config.gemini_model


def _serialize_event(event: Any) -> dict[str, Any]:
    """Extract a JSON-serializable summary of an ADK Event."""
    parts_summary: list[dict[str, Any]] = []
    content = getattr(event, "content", None)
    for part in getattr(content, "parts", None) or []:
        part_info: dict[str, Any] = {}
        is_thought = bool(getattr(part, "thought", False))
        if is_thought:
            part_info["thought"] = True
        text = getattr(part, "text", None)
        if text:
            part_info["text_preview"] = text[:200]
            part_info["text_length"] = len(text)
        func_call = getattr(part, "function_call", None)
        if func_call is not None:
            part_info["function_call"] = {
                "name": getattr(func_call, "name", ""),
                "args": getattr(func_call, "args", {}) or {},
            }
        func_resp = getattr(part, "function_response", None)
        if func_resp is not None:
            resp_data = getattr(func_resp, "response", None)
            part_info["function_response"] = {
                "name": getattr(func_resp, "name", ""),
                "preview": str(resp_data)[:200] if resp_data is not None else "",
            }
        if part_info:
            parts_summary.append(part_info)

    return {
        "id": getattr(event, "id", None),
        "author": getattr(event, "author", None),
        "is_final_response": bool(event.is_final_response()),
        "partial": getattr(event, "partial", None),
        "error_code": getattr(event, "error_code", None),
        "error_message": getattr(event, "error_message", None),
        "parts": parts_summary,
    }


class BaristaSessionRunner:
    """Session-aware ADK InMemoryRunner wrapper for the Miami Barista Agent."""

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self.config: RuntimeConfig = config or get_config()
        self.app_name: str = "coffee_recommendation_agent"
        self.agent = build_barista_agent(self.config)
        self.runner = InMemoryRunner(agent=self.agent, app_name=self.app_name)

    def update_config(self, new_config: RuntimeConfig) -> None:
        """Rebuild the ADK agent and InMemoryRunner with updated configuration."""
        self.config = new_config
        set_active_tool_config(self.config)
        self.agent = build_barista_agent(self.config)
        self.runner = InMemoryRunner(agent=self.agent, app_name=self.app_name)

    async def _ensure_session(self, user_id: str, session_id: str) -> None:
        """Ensure an ADK session exists in InMemorySessionService."""
        session = await self.runner.session_service.get_session(
            app_name=self.app_name,
            user_id=user_id,
            session_id=session_id,
        )
        if session is None:
            await self.runner.session_service.create_session(
                app_name=self.app_name,
                user_id=user_id,
                session_id=session_id,
            )

    async def ask_async(
        self,
        prompt: str,
        session_id: str,
        user_id: str = "miami_user",
        event_callback: Optional[Callable[[LiveLogEvent], None]] = None,
    ) -> TurnTelemetry:
        """Run one conversational turn asynchronously, collecting telemetry & live events."""
        set_active_tool_config(self.config)
        clear_tool_traces()

        turn_id = uuid.uuid4().hex[:8]
        started = time.perf_counter()
        bind_live_turn_context(
            turn_id=turn_id,
            session_id=session_id,
            started_perf=started,
            callback=event_callback,
        )

        try:
            emit_live_event(
                stage="USER",
                title=f"Guest prompt ({len(prompt)} chars)",
                detail=prompt,
                config=self.config,
            )

            await self._ensure_session(user_id=user_id, session_id=session_id)
            emit_live_event(
                stage="SESSION",
                title=f"ADK Session ready • {session_id}",
                detail=(
                    f"Model: {_active_model_name(self.config)} ({self.config.llm_provider}) "
                    f"• RAG: {self.config.rag_mode}"
                ),
                config=self.config,
            )

            ttft_ms: Optional[float] = None
            thinking_chunks: list[str] = []
            final_chunks: list[str] = []
            fallback_assistant_chunks: list[str] = []
            adk_events: list[dict[str, Any]] = []
            error_messages: list[str] = []

            message = types.Content(
                role="user",
                parts=[types.Part(text=prompt)],
            )

            async for event in self.runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=message,
            ):
                adk_events.append(_serialize_event(event))

                err_msg = getattr(event, "error_message", None)
                if err_msg:
                    error_messages.append(str(err_msg))
                    emit_live_event(
                        stage="ERROR",
                        title="ADK Event Error",
                        detail=str(err_msg),
                        config=self.config,
                    )

                content = getattr(event, "content", None)
                parts = getattr(content, "parts", None) or []
                is_final = bool(event.is_final_response())

                event_final_texts: list[str] = []
                event_any_texts: list[str] = []

                for part in parts:
                    func_call = getattr(part, "function_call", None)
                    if func_call is not None:
                        fc_name = str(getattr(func_call, "name", "") or "unknown_tool")
                        fc_args = getattr(func_call, "args", None) or {}
                        emit_live_event(
                            stage="TOOL_CALL",
                            title=f"FunctionCall → {fc_name}({json.dumps(fc_args, ensure_ascii=False)})",
                            detail="Model paused generation and requested grounded tool execution",
                            payload={"name": fc_name, "args": fc_args},
                            config=self.config,
                        )

                    func_resp = getattr(part, "function_response", None)
                    if func_resp is not None:
                        fr_name = str(getattr(func_resp, "name", "") or "unknown_tool")
                        emit_live_event(
                            stage="ADK_BRIDGE",
                            title=f"FunctionResponse → {fr_name} injected into context",
                            detail=(
                                f"ADK mapped tool payload back to {_active_model_name(self.config)} "
                                "for grounded synthesis"
                            ),
                            config=self.config,
                        )

                    text = getattr(part, "text", None)
                    if not text:
                        continue
                    if getattr(part, "thought", False):
                        cleaned_thought = text.strip()
                        thinking_chunks.append(text)
                        if cleaned_thought:
                            emit_live_event(
                                stage="LLM_THINK",
                                title=f"{_active_model_name(self.config)} internal reasoning",
                                detail=cleaned_thought,
                                config=self.config,
                            )
                        continue

                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)

                    event_any_texts.append(text)
                    if is_final:
                        event_final_texts.append(text)

                if event_final_texts:
                    final_chunks.append("".join(event_final_texts))
                elif event_any_texts and not getattr(event, "partial", False):
                    fallback_assistant_chunks.append("".join(event_any_texts))

            total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            tool_traces = pop_tool_traces()

            if final_chunks:
                response_text = "\n".join(
                    chunk.strip() for chunk in final_chunks if chunk.strip()
                )
            elif fallback_assistant_chunks:
                response_text = "\n".join(
                    chunk.strip() for chunk in fallback_assistant_chunks if chunk.strip()
                )
            elif error_messages:
                response_text = f"Agent error: {'; '.join(error_messages)}"
            else:
                response_text = ""

            thinking_text = "\n".join(
                chunk.strip() for chunk in thinking_chunks if chunk.strip()
            )
            final_ttft = ttft_ms if ttft_ms is not None else total_latency_ms

            emit_live_event(
                stage="LLM_OUTPUT",
                title=(
                    f"Grounded reply complete • TTFT {final_ttft:.0f} ms "
                    f"• Total {total_latency_ms:.0f} ms"
                ),
                detail=response_text or "(empty response)",
                payload={
                    "ttft_ms": final_ttft,
                    "total_latency_ms": total_latency_ms,
                    "tool_count": len(tool_traces),
                },
                config=self.config,
            )

            return TurnTelemetry(
                session_id=session_id,
                user_id=user_id,
                llm_provider=self.config.llm_provider,
                model_name=_active_model_name(self.config),
                rag_mode=self.config.rag_mode,
                response_text=response_text,
                thinking_text=thinking_text,
                tool_traces=tool_traces,
                adk_events=adk_events,
                ttft_ms=final_ttft,
                total_latency_ms=total_latency_ms,
            )
        finally:
            clear_live_turn_context()

    def stream_sync(
        self,
        prompt: str,
        session_id: str,
        user_id: str = "miami_user",
    ) -> Iterator[tuple[Literal["event", "done"], Any]]:
        """Execute one turn in a background thread and yield live events immediately."""
        event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        def _push_event(ev: LiveLogEvent) -> None:
            event_queue.put(("event", ev))

        def _worker() -> None:
            try:
                telemetry = asyncio.run(
                    self.ask_async(
                        prompt=prompt,
                        session_id=session_id,
                        user_id=user_id,
                        event_callback=_push_event,
                    )
                )
                event_queue.put(("done", telemetry))
            except Exception as exc:
                event_queue.put(("error", exc))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(_worker)
            while True:
                kind, payload = event_queue.get()
                if kind == "event":
                    yield ("event", payload)
                elif kind == "done":
                    future.result()
                    yield ("done", payload)
                    return
                elif kind == "error":
                    raise payload

    def ask_sync(
        self,
        prompt: str,
        session_id: str,
        user_id: str = "miami_user",
    ) -> TurnTelemetry:
        """Run one conversational turn synchronously, safe inside running event loops."""
        try:
            asyncio.get_running_loop()
            has_running_loop = True
        except RuntimeError:
            has_running_loop = False

        if not has_running_loop:
            return asyncio.run(
                self.ask_async(prompt=prompt, session_id=session_id, user_id=user_id)
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                lambda: asyncio.run(
                    self.ask_async(
                        prompt=prompt,
                        session_id=session_id,
                        user_id=user_id,
                    )
                )
            )
            return future.result()
