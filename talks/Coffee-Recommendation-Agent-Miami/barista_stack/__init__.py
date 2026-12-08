"""Core RAG, menu loading, embedding, and Firestore twin stack for the Miami Barista Agent."""

from typing import Any

from barista_stack.config import PROJECT_ROOT, RuntimeConfig, check_ollama_health, get_config
from barista_stack.embeddings import EmbeddingResult, EmbeddingService
from barista_stack.firestore_twin import LocalFirestoreVectorStore, VectorMatch
from barista_stack.menu_loader import (
    MenuItem,
    format_item_for_embedding,
    load_json,
    load_menu_items,
)

__all__ = [
    "PROJECT_ROOT",
    "RuntimeConfig",
    "get_config",
    "check_ollama_health",
    "MenuItem",
    "load_json",
    "load_menu_items",
    "format_item_for_embedding",
    "EmbeddingResult",
    "EmbeddingService",
    "VectorMatch",
    "LocalFirestoreVectorStore",
    "seed_menu_vectors",
]


def __getattr__(name: str) -> Any:
    if name == "seed_menu_vectors":
        from barista_stack.seed_embeddings import seed_menu_vectors

        return seed_menu_vectors
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
