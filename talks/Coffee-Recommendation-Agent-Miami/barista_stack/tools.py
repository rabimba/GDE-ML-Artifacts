"""ADK function tools and thread/context-safe telemetry tracing for the Miami Barista Agent."""

from __future__ import annotations

import json
import math
import threading
import time
from contextvars import ContextVar
from typing import Any, Optional

from pydantic import BaseModel, Field

from barista_stack.config import RuntimeConfig, get_config
from barista_stack.firestore_twin import LocalFirestoreVectorStore
from barista_stack.live_logs import emit_live_event
from barista_stack.menu_loader import load_json


class ToolCallTrace(BaseModel):
    """Telemetry captured for a single tool invocation during an agent turn."""

    tool_name: str
    arguments: dict[str, Any]
    rag_mode: str
    items_returned: int
    approx_tokens: int
    full_menu_tokens: int
    latency_ms: float
    vector_matches: list[dict[str, Any]] = Field(default_factory=list)
    raw_preview: str = ""


_TRACE_LOCK = threading.Lock()
_TRACE_LIST_VAR: ContextVar[Optional[list[ToolCallTrace]]] = ContextVar(
    "_barista_tool_traces", default=None
)
_FALLBACK_TRACES: list[ToolCallTrace] = []

_CONFIG_LOCK = threading.Lock()
_CONFIG_VAR: ContextVar[Optional[RuntimeConfig]] = ContextVar(
    "_barista_tool_config", default=None
)
_FALLBACK_CONFIG: Optional[RuntimeConfig] = None


def clear_tool_traces() -> None:
    """Reset tool traces for the current async context and fallback buffer."""
    _TRACE_LIST_VAR.set([])
    with _TRACE_LOCK:
        _FALLBACK_TRACES.clear()


def record_tool_trace(trace: ToolCallTrace) -> None:
    """Append a ToolCallTrace in a context- and thread-safe manner and emit live log."""
    ctx_traces = _TRACE_LIST_VAR.get()
    with _TRACE_LOCK:
        if ctx_traces is not None:
            ctx_traces.append(trace)
        else:
            _FALLBACK_TRACES.append(trace)

    if trace.tool_name == "get_menu":
        title = f"get_menu() → {trace.items_returned} items ({trace.latency_ms:.1f} ms)"
        detail = (
            f"Source: static menu.json • Prompt payload: ~{trace.approx_tokens} tokens "
            "(100% of catalog)"
        )
    elif trace.tool_name == "search_menu_semantic":
        excl_label = trace.arguments.get("exclude_allergens") or "none"
        saved_pct = (
            round((1.0 - trace.approx_tokens / trace.full_menu_tokens) * 100.0, 1)
            if trace.full_menu_tokens > 0
            else 0.0
        )
        top_matches_str = (
            " • ".join(
                f"#{idx} {m.get('name')} (${float(m.get('price') or 0.0):.2f}, "
                f"sim={float(m.get('cosine_similarity') or 0.0):.4f})"
                for idx, m in enumerate(trace.vector_matches[:5], start=1)
            )
            or "No matching items"
        )
        title = (
            f"search_menu_semantic() → {trace.items_returned} COSINE matches "
            f"({trace.latency_ms:.1f} ms)"
        )
        detail = (
            f"Allergen gate: exclude={excl_label} • Context: ~{trace.approx_tokens} tok "
            f"vs {trace.full_menu_tokens} full ({saved_pct}% saved)\n"
            f"Top matches: {top_matches_str}"
        )
    else:
        title = f"{trace.tool_name}() → {trace.items_returned} items ({trace.latency_ms:.1f} ms)"
        detail = f"Prompt payload: ~{trace.approx_tokens} tokens"

    emit_live_event(
        stage="RAG_RESULT",
        title=title,
        detail=detail,
        payload=trace.model_dump(),
        config=get_active_tool_config(),
    )


def pop_tool_traces() -> list[ToolCallTrace]:
    """Return and clear all tool traces recorded since the last clear/pop."""
    ctx_traces = _TRACE_LIST_VAR.get()
    with _TRACE_LOCK:
        collected: list[ToolCallTrace] = []
        if ctx_traces is not None:
            collected.extend(ctx_traces)
            ctx_traces.clear()
        if _FALLBACK_TRACES:
            collected.extend(_FALLBACK_TRACES)
            _FALLBACK_TRACES.clear()
        return collected


def set_active_tool_config(config: RuntimeConfig) -> None:
    """Bind the active RuntimeConfig for tool calls in this context and fallback."""
    global _FALLBACK_CONFIG
    _CONFIG_VAR.set(config)
    with _CONFIG_LOCK:
        _FALLBACK_CONFIG = config


def get_active_tool_config() -> RuntimeConfig:
    """Return the active RuntimeConfig for the current context or global default."""
    cfg = _CONFIG_VAR.get()
    if cfg is not None:
        return cfg
    with _CONFIG_LOCK:
        if _FALLBACK_CONFIG is not None:
            return _FALLBACK_CONFIG
    return get_config()


def _estimate_tokens(text: str) -> int:
    """Approximate token count using ~4 characters per token."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _compute_full_menu_tokens(cfg: RuntimeConfig) -> int:
    """Compute approximate token count for the full static menu.json payload."""
    try:
        full_data = load_json(cfg.menu_path)
        full_payload = json.dumps(full_data, indent=2, ensure_ascii=False)
        return _estimate_tokens(full_payload)
    except Exception:
        return 0


def get_menu() -> str:
    """Return the full cafe menu as a formatted JSON string.

    Slide 13 baseline RAG tool: loads the local menu.json catalog and returns
    every item with its id, name, category, temperature, description, price,
    tags, and allergens.
    """
    cfg = get_active_tool_config()
    started = time.perf_counter()
    data = load_json(cfg.menu_path)
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    approx_tokens = _estimate_tokens(payload)

    record_tool_trace(
        ToolCallTrace(
            tool_name="get_menu",
            arguments={},
            rag_mode="json_tool",
            items_returned=len(data),
            approx_tokens=approx_tokens,
            full_menu_tokens=approx_tokens,
            latency_ms=latency_ms,
            vector_matches=[],
            raw_preview=payload[:1200],
        )
    )
    return payload


def search_menu_semantic(
    query: str,
    exclude_allergens: str = "",
    top_k: int = 5,
) -> str:
    """Search the cafe menu semantically using COSINE vector similarity.

    Slide 17 vector search tool: embeds the customer's query and retrieves the
    top_k most relevant menu items from the Firestore vector store twin,
    optionally excluding items containing specified allergens.

    Args:
        query: Natural-language description of what the customer wants
            (for example, "strong warm espresso" or "dairy-free iced coffee").
        exclude_allergens: Optional comma-separated allergens to filter out
            (for example, "dairy" or "dairy,wheat").
        top_k: Maximum number of matching menu items to return (default 5).
    """
    cfg = get_active_tool_config()
    started = time.perf_counter()

    excluded = [
        part.strip().lower()
        for part in exclude_allergens.split(",")
        if part.strip()
    ]
    bounded_k = max(1, min(int(top_k), 25))

    store = LocalFirestoreVectorStore(cfg)
    if store.count() == 0:
        store.seed_from_menu_json(cfg.menu_path)

    matches, embed_result = store.find_nearest(
        query=query,
        limit=bounded_k,
        distance_measure="COSINE",
        exclude_allergens=excluded or None,
    )

    vector_matches = [
        {
            "id": match.id,
            "name": match.item.get("name", ""),
            "price": match.item.get("price"),
            "cosine_similarity": round(float(match.cosine_similarity), 4),
            "cosine_distance": round(float(match.cosine_distance), 4),
            "allergens": match.item.get("allergens", []),
            "tags": match.item.get("tags", []),
        }
        for match in matches
    ]

    response_obj = {
        "query": query,
        "excluded_allergens": excluded,
        "embedding_provider": embed_result.provider,
        "embedding_model": embed_result.model,
        "results": [
            {
                **match.item,
                "cosine_similarity": round(float(match.cosine_similarity), 4),
                "cosine_distance": round(float(match.cosine_distance), 4),
            }
            for match in matches
        ],
    }
    payload = json.dumps(response_obj, indent=2, ensure_ascii=False)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    record_tool_trace(
        ToolCallTrace(
            tool_name="search_menu_semantic",
            arguments={
                "query": query,
                "exclude_allergens": exclude_allergens,
                "top_k": bounded_k,
            },
            rag_mode="vector_search",
            items_returned=len(matches),
            approx_tokens=_estimate_tokens(payload),
            full_menu_tokens=_compute_full_menu_tokens(cfg),
            latency_ms=latency_ms,
            vector_matches=vector_matches,
            raw_preview=payload[:1200],
        )
    )
    return payload
