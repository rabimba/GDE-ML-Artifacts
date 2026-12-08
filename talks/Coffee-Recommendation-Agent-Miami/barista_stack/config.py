"""Configuration and runtime health checks for the Miami Coffee Barista Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RuntimeConfig(BaseModel):
    """Runtime settings for LLM inference, embeddings, RAG mode, and storage paths."""

    llm_provider: Literal["ollama", "gemini"] = "ollama"
    ollama_model: str = "ollama_chat/gemma4:latest"
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_provider: Literal["ollama", "gemini", "deterministic"] = "ollama"
    ollama_embed_model: str = "nomic-embed-text:latest"
    gemini_model: str = "gemini-3.5-flash"
    gemini_embed_model: str = "text-embedding-004"
    rag_mode: Literal["json_tool", "vector_search"] = "json_tool"
    menu_path: Path = Field(default_factory=lambda: PROJECT_ROOT / "menu.json")
    vector_db_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / ".data" / "firestore_twin.db"
    )
    live_log_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / ".data" / "live_events.jsonl"
    )
    firestore_project_id: Optional[str] = None
    firestore_collection: str = "coffee_menu"


def get_config(**overrides: Any) -> RuntimeConfig:
    """Build a RuntimeConfig from environment variables with explicit keyword overrides."""
    env_values: dict[str, Any] = {}

    if val := os.getenv("BARISTA_LLM_PROVIDER"):
        env_values["llm_provider"] = val.strip().lower()
    if val := os.getenv("BARISTA_OLLAMA_MODEL"):
        env_values["ollama_model"] = val.strip()

    ollama_url = os.getenv("BARISTA_OLLAMA_BASE_URL") or os.getenv("OLLAMA_API_BASE")
    if ollama_url:
        env_values["ollama_base_url"] = ollama_url.strip().rstrip("/")

    if val := os.getenv("BARISTA_EMBEDDING_PROVIDER"):
        env_values["embedding_provider"] = val.strip().lower()
    if val := os.getenv("BARISTA_OLLAMA_EMBED_MODEL"):
        env_values["ollama_embed_model"] = val.strip()
    if val := os.getenv("BARISTA_GEMINI_MODEL"):
        env_values["gemini_model"] = val.strip()
    if val := os.getenv("BARISTA_GEMINI_EMBED_MODEL"):
        env_values["gemini_embed_model"] = val.strip()
    if val := os.getenv("BARISTA_RAG_MODE"):
        env_values["rag_mode"] = val.strip().lower()
    if val := os.getenv("BARISTA_MENU_PATH"):
        env_values["menu_path"] = Path(val.strip())
    if val := os.getenv("BARISTA_VECTOR_DB_PATH"):
        env_values["vector_db_path"] = Path(val.strip())
    if val := os.getenv("BARISTA_LIVE_LOG_PATH"):
        env_values["live_log_path"] = Path(val.strip())
    if val := os.getenv("FIRESTORE_PROJECT_ID"):
        env_values["firestore_project_id"] = val.strip()
    if val := os.getenv("FIRESTORE_COLLECTION"):
        env_values["firestore_collection"] = val.strip()

    for key, value in overrides.items():
        if value is not None or key == "firestore_project_id":
            env_values[key] = value

    has_explicit_log_path = bool(os.getenv("BARISTA_LIVE_LOG_PATH")) or (
        "live_log_path" in overrides and overrides["live_log_path"] is not None
    )
    if not has_explicit_log_path and "vector_db_path" in env_values:
        env_values["live_log_path"] = (
            Path(env_values["vector_db_path"]).parent / "live_events.jsonl"
        )

    return RuntimeConfig(**env_values)


def check_ollama_health(base_url: Optional[str] = None) -> dict[str, Any]:
    """Check whether local Ollama is reachable and has gemma4 and nomic-embed-text."""
    target_url = (base_url or get_config().ollama_base_url).rstrip("/")
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{target_url}/api/tags")
            resp.raise_for_status()
            payload = resp.json()
        raw_models = payload.get("models", [])
        models = [
            str(m.get("name", ""))
            for m in raw_models
            if isinstance(m, dict) and m.get("name")
        ]
        has_gemma4 = any("gemma4" in name.lower() for name in models)
        has_nomic_embed = any("nomic-embed-text" in name.lower() for name in models)
        return {
            "reachable": True,
            "models": models,
            "has_gemma4": has_gemma4,
            "has_nomic_embed": has_nomic_embed,
        }
    except Exception:
        return {
            "reachable": False,
            "models": [],
            "has_gemma4": False,
            "has_nomic_embed": False,
        }
