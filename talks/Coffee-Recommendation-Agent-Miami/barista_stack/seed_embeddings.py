"""CLI and helper to seed the local Firestore vector twin from menu.json."""

from __future__ import annotations

import argparse
import json
from typing import Any, Optional

from barista_stack.config import RuntimeConfig, get_config
from barista_stack.firestore_twin import LocalFirestoreVectorStore


def seed_menu_vectors(
    force: bool = True, config: Optional[RuntimeConfig] = None
) -> dict[str, Any]:
    """Seed the local Firestore vector store from menu.json."""
    cfg = config or get_config()
    store = LocalFirestoreVectorStore(config=cfg)
    return store.seed_from_menu_json(force=force)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed local Firestore vector twin with menu item embeddings."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute embeddings and overwrite existing documents.",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini", "deterministic"],
        default=None,
        help="Override embedding provider.",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["embedding_provider"] = args.provider
    cfg = get_config(**overrides)
    result = seed_menu_vectors(force=args.force, config=cfg)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
