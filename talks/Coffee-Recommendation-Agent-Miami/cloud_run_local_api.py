"""Local Cloud Run container runtime twin exposing FastAPI endpoints on port 8080."""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, Literal, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from barista_stack.config import PROJECT_ROOT, check_ollama_health, get_config
from barista_stack.firestore_twin import LocalFirestoreVectorStore
from barista_stack.live_logs import (
    clear_live_events,
    emit_live_event,
    read_recent_live_events,
)
from barista_stack.menu_loader import MenuItem, load_json
from barista_stack.runner import BaristaSessionRunner, TurnTelemetry

app = FastAPI(
    title="Coffee Recommendation Agent — Local Cloud Run Twin",
    version="0.1.0",
    description=(
        "Local Cloud Run runtime twin mirroring Slide 15 (Cloud Run source-based "
        "build + IAM) and Slide 17 (Firestore COSINE vector search + hot menu updates)."
    ),
)

_RUNNER: Optional[BaristaSessionRunner] = None
_RUNNER_LOCK = asyncio.Lock()


class VectorSearchRequest(BaseModel):
    """Request payload for direct Firestore vector search testing."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=25)
    exclude_allergens: list[str] = Field(default_factory=list)
    distance_measure: str = "COSINE"


class ChatRequest(BaseModel):
    """Request payload for running a grounded ADK Barista agent turn."""

    query: str = Field(..., min_length=1)
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    user_id: str = "miami_user"
    rag_mode: Optional[Literal["json_tool", "vector_search"]] = None
    llm_provider: Optional[Literal["ollama", "gemini"]] = None


def _get_procfile_entrypoint() -> str:
    """Read the buildpack entrypoint from Procfile if available."""
    procfile = PROJECT_ROOT / "Procfile"
    if procfile.exists():
        content = procfile.read_text(encoding="utf-8").strip()
        if content:
            return content
    return "web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0"


async def _get_runner(
    rag_mode: Optional[Literal["json_tool", "vector_search"]] = None,
    llm_provider: Optional[Literal["ollama", "gemini"]] = None,
) -> BaristaSessionRunner:
    """Return a shared BaristaSessionRunner configured for the requested mode/provider."""
    global _RUNNER
    overrides: dict[str, Any] = {}
    if rag_mode is not None:
        overrides["rag_mode"] = rag_mode
    if llm_provider is not None:
        overrides["llm_provider"] = llm_provider
    target_config = get_config(**overrides)

    async with _RUNNER_LOCK:
        if _RUNNER is None:
            _RUNNER = BaristaSessionRunner(config=target_config)
        elif (
            _RUNNER.config.rag_mode != target_config.rag_mode
            or _RUNNER.config.llm_provider != target_config.llm_provider
        ):
            _RUNNER.update_config(target_config)
        return _RUNNER


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    """Liveness and dependency health check for Ollama and local vector store."""
    cfg = get_config()
    ollama_status = check_ollama_health(cfg.ollama_base_url)
    store = LocalFirestoreVectorStore(cfg)
    return {
        "status": "ok",
        "service": "barista-agent-local-cloudrun",
        "ollama": ollama_status,
        "vector_count": store.count(),
    }


@app.get("/api/menu")
def get_menu_endpoint() -> dict[str, Any]:
    """Return the static menu.json catalog."""
    cfg = get_config()
    items = load_json(cfg.menu_path)
    return {
        "items": items,
        "count": len(items),
        "source": "menu.json",
    }


@app.post("/api/menu/items")
def upsert_menu_item(item: MenuItem) -> dict[str, Any]:
    """Hot-add or update a MenuItem in the Firestore vector store without restart."""
    cfg = get_config()
    store = LocalFirestoreVectorStore(cfg)
    if store.count() == 0:
        store.seed_from_menu_json(cfg.menu_path)
    upsert_result = store.upsert_item(item)
    emit_live_event(
        stage="HOT_ADD",
        title=f"API Hot-Added MenuItem: {item.name} (${item.price:.2f})",
        detail=(
            f"POST /api/menu/items • id={item.id} • "
            f"{upsert_result.get('dimension', 768)}d vector live immediately"
        ),
        payload={"item": item.model_dump(), "details": upsert_result},
        config=cfg,
    )
    return {
        "status": "upserted",
        "item": item.model_dump(),
        "details": upsert_result,
        "total_vector_items": store.count(),
    }


@app.post("/api/menu/reset")
def reset_menu_vectors() -> dict[str, Any]:
    """Reset the local Firestore vector store back to the default menu.json items."""
    cfg = get_config()
    store = LocalFirestoreVectorStore(cfg)
    result = store.reset_to_menu_json(cfg.menu_path)
    emit_live_event(
        stage="HOT_ADD",
        title=f"API Reset Vector Store → {store.count()} items",
        detail="POST /api/menu/reset • Restored baseline menu.json index",
        payload={"total_vector_items": store.count()},
        config=cfg,
    )
    return {
        "status": "reset",
        "total_vector_items": store.count(),
        "details": result,
    }


@app.post("/api/vector-search")
def vector_search(request: VectorSearchRequest) -> dict[str, Any]:
    """Execute COSINE find_nearest() directly against the local vector store."""
    cfg = get_config()
    store = LocalFirestoreVectorStore(cfg)
    if store.count() == 0:
        store.seed_from_menu_json(cfg.menu_path)

    matches, embed_result = store.find_nearest(
        query=request.query,
        limit=request.top_k,
        distance_measure=request.distance_measure,
        exclude_allergens=request.exclude_allergens or None,
    )
    return {
        "query": request.query,
        "top_k": request.top_k,
        "exclude_allergens": request.exclude_allergens,
        "distance_measure": request.distance_measure,
        "embedding_latency_ms": embed_result.latency_ms,
        "embedding_provider": embed_result.provider,
        "embedding_model": embed_result.model,
        "embedding_dimensions": embed_result.dimensions,
        "matches": [m.model_dump() for m in matches],
    }


@app.post("/api/chat", response_model=TurnTelemetry)
async def chat(request: ChatRequest) -> TurnTelemetry:
    """Run a single conversational turn through the Google ADK Barista agent."""
    runner = await _get_runner(
        rag_mode=request.rag_mode,
        llm_provider=request.llm_provider,
    )
    return await runner.ask_async(
        prompt=request.query,
        session_id=request.session_id,
        user_id=request.user_id,
    )


@app.get("/api/logs/recent")
def get_recent_logs(limit: int = 60) -> dict[str, Any]:
    """Return recent behind-the-scenes live events for stage observability."""
    cfg = get_config()
    events = read_recent_live_events(limit=max(1, min(int(limit), 500)), config=cfg)
    return {
        "count": len(events),
        "events": [ev.model_dump() for ev in events],
    }


@app.delete("/api/logs")
def delete_logs() -> dict[str, Any]:
    """Clear the behind-the-scenes live events log."""
    cfg = get_config()
    clear_live_events(cfg)
    return {"status": "cleared"}


@app.get("/api/cloud-run-manifest")
def cloud_run_manifest() -> dict[str, Any]:
    """Return Slide 15 Cloud Run service account, IAM roles, and buildpack metadata."""
    port = int(os.getenv("PORT", "8080"))
    return {
        "service": "barista-agent",
        "service_account": "barista-agent-sa",
        "roles": [
            "roles/aiplatform.user",
            "roles/datastore.user",
        ],
        "buildpack_entrypoint": _get_procfile_entrypoint(),
        "port": port,
        "source_based_deploy": "gcloud run deploy barista-agent --source .",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
