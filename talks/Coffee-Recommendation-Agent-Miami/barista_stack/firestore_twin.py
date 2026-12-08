"""Local SQLite + NumPy twin of Google Cloud Firestore Native Mode Vector Search."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel

from barista_stack.config import RuntimeConfig, get_config
from barista_stack.embeddings import EmbeddingResult, EmbeddingService, _l2_normalize
from barista_stack.menu_loader import (
    MenuItem,
    format_item_for_embedding,
    load_menu_items,
)


class VectorMatch(BaseModel):
    """A single nearest-neighbor match returned by Firestore vector search."""

    id: str
    item: dict[str, Any]
    cosine_similarity: float
    cosine_distance: float


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _expand_excluded_allergens(exclude_allergens: Optional[list[str]]) -> set[str]:
    """Normalize allergen exclusions and map dairy/lactose/milk aliases."""
    if not exclude_allergens:
        return set()
    expanded: set[str] = set()
    for raw in exclude_allergens:
        token = raw.strip().lower()
        if not token:
            continue
        expanded.add(token)
        if token in {"lactose", "milk", "dairy"}:
            expanded.update({"dairy", "milk", "lactose"})
    return expanded


class LocalFirestoreVectorStore:
    """SQLite-backed vector store mirroring Firestore find_nearest(COSINE) semantics."""

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        embedder: Optional[EmbeddingService] = None,
    ) -> None:
        self.config = config or get_config()
        self.embedder = embedder or EmbeddingService(self.config)
        self.db_path = Path(self.config.vector_db_path)
        self.collection = self.config.firestore_collection
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        collection TEXT NOT NULL,
                        data_json TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        embed_model TEXT NOT NULL,
                        embed_provider TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vector_indexes (
                        collection TEXT PRIMARY KEY,
                        field_path TEXT NOT NULL,
                        dimension INTEGER NOT NULL,
                        distance_measure TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def seed_from_menu_json(
        self, menu_path: Optional[Path] = None, force: bool = False
    ) -> dict[str, Any]:
        """Seed Firestore twin documents and vector index from menu.json."""
        existing_count = self.count()
        if not force and existing_count > 0:
            info = self.get_index_info()
            return {
                "seeded": False,
                "skipped": True,
                "count": existing_count,
                "dimension": info.get("dimension", 0),
                "provider": (info.get("embed_providers") or ["unknown"])[0],
                "model": (info.get("embed_models") or ["unknown"])[0],
                "collection": self.collection,
                "db_path": str(self.db_path),
            }

        target_menu = Path(menu_path) if menu_path is not None else self.config.menu_path
        items = load_menu_items(target_menu)
        texts = [format_item_for_embedding(item) for item in items]
        embeddings = self.embedder.embed_batch(texts)

        now = _utc_now_iso()
        dimension = embeddings[0].dimensions if embeddings else 0
        provider = embeddings[0].provider if embeddings else self.config.embedding_provider
        model = embeddings[0].model if embeddings else self.config.ollama_embed_model

        with closing(self._connect()) as conn:
            with conn:
                if force:
                    conn.execute(
                        "DELETE FROM documents WHERE collection = ?",
                        (self.collection,),
                    )
                for item, emb in zip(items, embeddings):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO documents (
                            id, collection, data_json, embedding_json,
                            embed_model, embed_provider, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item.id,
                            self.collection,
                            json.dumps(item.model_dump()),
                            json.dumps(emb.vector),
                            emb.model,
                            emb.provider,
                            now,
                        ),
                    )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO vector_indexes (
                        collection, field_path, dimension, distance_measure, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (self.collection, "embedding", dimension, "COSINE", now),
                )

        return {
            "seeded": True,
            "skipped": False,
            "count": len(items),
            "dimension": dimension,
            "provider": provider,
            "model": model,
            "collection": self.collection,
            "db_path": str(self.db_path),
        }

    def upsert_item(self, item: dict[str, Any] | MenuItem) -> dict[str, Any]:
        """Validate, embed, and upsert a single menu item into the vector store."""
        menu_item = item if isinstance(item, MenuItem) else MenuItem.model_validate(item)
        item_dict = menu_item.model_dump()
        emb = self.embedder.embed_text(format_item_for_embedding(menu_item))
        now = _utc_now_iso()

        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO documents (
                        id, collection, data_json, embedding_json,
                        embed_model, embed_provider, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        menu_item.id,
                        self.collection,
                        json.dumps(item_dict),
                        json.dumps(emb.vector),
                        emb.model,
                        emb.provider,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO vector_indexes (
                        collection, field_path, dimension, distance_measure, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (self.collection, "embedding", emb.dimensions, "COSINE", now),
                )

        return {
            "id": menu_item.id,
            "item": item_dict,
            "dimension": emb.dimensions,
            "provider": emb.provider,
            "model": emb.model,
            "latency_ms": emb.latency_ms,
        }

    def delete_item(self, item_id: str) -> bool:
        """Delete a menu item by ID from the active collection."""
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    "DELETE FROM documents WHERE id = ? AND collection = ?",
                    (item_id, self.collection),
                )
                return cur.rowcount > 0

    def reset_to_menu_json(
        self, menu_path: Optional[Path] = None
    ) -> dict[str, Any]:
        """Reset the vector store cleanly to the items in menu.json."""
        return self.seed_from_menu_json(menu_path=menu_path, force=True)

    def list_items(self) -> list[dict[str, Any]]:
        """Return all menu items currently stored in the active collection."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT data_json FROM documents WHERE collection = ? ORDER BY rowid ASC",
                (self.collection,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def count(self) -> int:
        """Return the number of documents in the active collection."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE collection = ?",
                (self.collection,),
            ).fetchone()
        return int(row[0]) if row else 0

    def get_index_info(self) -> dict[str, Any]:
        """Return metadata about the active collection's vector index and documents."""
        with closing(self._connect()) as conn:
            idx_row = conn.execute(
                """
                SELECT collection, field_path, dimension, distance_measure, created_at
                FROM vector_indexes
                WHERE collection = ?
                """,
                (self.collection,),
            ).fetchone()
            doc_rows = conn.execute(
                """
                SELECT DISTINCT embed_provider, embed_model
                FROM documents
                WHERE collection = ?
                """,
                (self.collection,),
            ).fetchall()
            count_row = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE collection = ?",
                (self.collection,),
            ).fetchone()

        doc_count = int(count_row[0]) if count_row else 0
        providers = sorted({str(r[0]) for r in doc_rows if r[0]})
        models = sorted({str(r[1]) for r in doc_rows if r[1]})

        if idx_row:
            return {
                "collection": idx_row[0],
                "field_path": idx_row[1],
                "dimension": int(idx_row[2]),
                "distance_measure": idx_row[3],
                "created_at": idx_row[4],
                "document_count": doc_count,
                "embed_providers": providers,
                "embed_models": models,
                "db_path": str(self.db_path),
            }
        return {
            "collection": self.collection,
            "field_path": "embedding",
            "dimension": 0,
            "distance_measure": "COSINE",
            "created_at": None,
            "document_count": doc_count,
            "embed_providers": providers,
            "embed_models": models,
            "db_path": str(self.db_path),
        }

    def find_nearest(
        self,
        query: str,
        limit: int = 5,
        distance_measure: str = "COSINE",
        exclude_allergens: Optional[list[str]] = None,
    ) -> tuple[list[VectorMatch], EmbeddingResult]:
        """Run exact COSINE nearest-neighbor search over L2-normalized vectors."""
        if distance_measure.upper() != "COSINE":
            raise ValueError(
                f"Unsupported distance_measure '{distance_measure}'; expected 'COSINE'."
            )

        query_emb = self.embedder.embed_text(query)
        if limit <= 0:
            return [], query_emb

        excluded = _expand_excluded_allergens(exclude_allergens)

        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, data_json, embedding_json
                FROM documents
                WHERE collection = ?
                """,
                (self.collection,),
            ).fetchall()

        candidates: list[tuple[str, dict[str, Any], list[float]]] = []
        q_dim = len(query_emb.vector)
        for doc_id, data_json, embedding_json in rows:
            item = json.loads(data_json)
            item_allergens = {
                str(a).strip().lower() for a in item.get("allergens", [])
            }
            if excluded and (excluded & item_allergens):
                continue
            vec = json.loads(embedding_json)
            if len(vec) != q_dim:
                continue
            candidates.append((str(doc_id), item, vec))

        if not candidates:
            return [], query_emb

        q_arr = np.asarray(_l2_normalize(query_emb.vector), dtype=np.float32)
        matrix = np.asarray(
            [_l2_normalize(vec) for _, _, vec in candidates], dtype=np.float32
        )
        similarities = matrix @ q_arr

        ranked_indices = np.argsort(-similarities)[:limit]
        matches: list[VectorMatch] = []
        for idx in ranked_indices:
            doc_id, item, _ = candidates[int(idx)]
            sim = float(np.clip(similarities[int(idx)], -1.0, 1.0))
            dist = float(1.0 - sim)
            matches.append(
                VectorMatch(
                    id=doc_id,
                    item=item,
                    cosine_similarity=sim,
                    cosine_distance=dist,
                )
            )
        return matches, query_emb
