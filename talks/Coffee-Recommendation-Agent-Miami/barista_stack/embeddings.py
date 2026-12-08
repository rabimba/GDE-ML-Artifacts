"""Embedding service with Ollama nomic-embed-text, Gemini, and deterministic fallback."""

from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Optional

import httpx
import numpy as np
from pydantic import BaseModel

from barista_stack.config import RuntimeConfig, get_config

HASH_EMBED_DIM = 768
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class EmbeddingResult(BaseModel):
    """Normalized embedding vector with provider metadata and timing."""

    vector: list[float]
    dimensions: int
    provider: str
    model: str
    latency_ms: float


def _l2_normalize(vec: list[float] | np.ndarray) -> list[float]:
    """L2-normalize a vector, returning a unit-norm float list."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0:
        return []
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    else:
        arr = arr.copy()
        arr[0] = 1.0
    return [float(x) for x in arr]


def _hash_embed(text: str, dim: int = HASH_EMBED_DIM) -> list[float]:
    """Deterministic 768-dim signed hashing embedder over word tokens and char trigrams."""
    vec = np.zeros(dim, dtype=np.float32)
    lowered = text.lower().strip()

    if lowered:
        raw_tokens = _TOKEN_RE.findall(lowered)
        tokens: list[str] = []
        for tok in raw_tokens:
            tokens.append(tok)
            if "-" in tok:
                tokens.extend(part for part in tok.split("-") if part)

        for tok in tokens:
            digest = hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 2.0

        padded = f" {lowered} "
        for i in range(max(0, len(padded) - 2)):
            trigram = padded[i : i + 3]
            digest = hashlib.blake2b(
                f"c:{trigram}".encode("utf-8"), digest_size=8
            ).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 1.0

    return _l2_normalize(vec)


class EmbeddingService:
    """Computes L2-normalized text embeddings using Ollama, Gemini, or deterministic hash."""

    def __init__(self, config: Optional[RuntimeConfig] = None) -> None:
        self.config = config or get_config()

    def embed_text(self, text: str) -> EmbeddingResult:
        """Embed a single text string."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed a batch of texts, falling back cleanly if remote providers fail."""
        if not texts:
            return []

        provider = self.config.embedding_provider
        t0 = time.perf_counter()

        if provider == "ollama":
            vectors = self._try_ollama_embed(texts)
            if vectors is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return [
                    EmbeddingResult(
                        vector=vec,
                        dimensions=len(vec),
                        provider="ollama",
                        model=self.config.ollama_embed_model,
                        latency_ms=latency_ms,
                    )
                    for vec in vectors
                ]

        elif provider == "gemini":
            vectors = self._try_gemini_embed(texts)
            if vectors is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return [
                    EmbeddingResult(
                        vector=vec,
                        dimensions=len(vec),
                        provider="gemini",
                        model=self.config.gemini_embed_model,
                        latency_ms=latency_ms,
                    )
                    for vec in vectors
                ]

        vectors = [_hash_embed(text, HASH_EMBED_DIM) for text in texts]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [
            EmbeddingResult(
                vector=vec,
                dimensions=len(vec),
                provider="deterministic",
                model="hash-768d",
                latency_ms=latency_ms,
            )
            for vec in vectors
        ]

    def _try_ollama_embed(self, texts: list[str]) -> Optional[list[list[float]]]:
        """Attempt embedding via Ollama's /api/embed endpoint."""
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/embed"
        payload = {"model": self.config.ollama_embed_model, "input": texts}
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            raw_embeddings = body.get("embeddings")
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
                return None
            return [_l2_normalize(vec) for vec in raw_embeddings]
        except Exception:
            return None

    def _try_gemini_embed(self, texts: list[str]) -> Optional[list[list[float]]]:
        """Attempt embedding via google-genai when an API key is configured."""
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            response = client.models.embed_content(
                model=self.config.gemini_embed_model,
                contents=texts,
            )
            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(texts):
                return None
            return [_l2_normalize(item.values) for item in embeddings]
        except Exception:
            return None
