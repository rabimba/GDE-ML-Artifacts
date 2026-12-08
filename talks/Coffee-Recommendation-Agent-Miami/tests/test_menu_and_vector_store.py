"""Pytest suite for menu.json, MenuLoader, EmbeddingService, and LocalFirestoreVectorStore."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from barista_stack.config import PROJECT_ROOT, RuntimeConfig, check_ollama_health, get_config
from barista_stack.embeddings import HASH_EMBED_DIM, EmbeddingService
from barista_stack.firestore_twin import LocalFirestoreVectorStore
from barista_stack.menu_loader import (
    MenuItem,
    format_item_for_embedding,
    load_json,
    load_menu_items,
)


def _isolated_store(
    tmp_path: Path, provider: str = "deterministic"
) -> LocalFirestoreVectorStore:
    """Create a LocalFirestoreVectorStore backed by an isolated temporary SQLite DB."""
    cfg = get_config(
        embedding_provider=provider,
        vector_db_path=tmp_path / "firestore_twin_test.db",
        menu_path=PROJECT_ROOT / "menu.json",
    )
    return LocalFirestoreVectorStore(config=cfg)


def test_menu_json_schema_and_slide12_ground_truth() -> None:
    """Validate menu.json has 12 items, required fields, no matcha/frappuccino, and Slide 12 truth."""
    raw_items = load_json(PROJECT_ROOT / "menu.json")
    assert len(raw_items) == 12

    required_keys = {
        "id",
        "name",
        "category",
        "temperature",
        "description",
        "price",
        "tags",
        "allergens",
    }
    raw_text = json.dumps(raw_items).lower()
    assert "matcha" not in raw_text
    assert "frappuccino" not in raw_text

    by_id: dict[str, MenuItem] = {}
    for raw in raw_items:
        assert required_keys.issubset(raw.keys())
        item = MenuItem.model_validate(raw)
        assert item.price > 0
        by_id[item.id] = item

    assert len(by_id) == 12
    assert by_id["pumpkin-latte"].name == "Pumpkin Latte"
    assert by_id["pumpkin-latte"].price == pytest.approx(4.75)
    assert by_id["pumpkin-latte"].allergens == ["dairy"]

    assert by_id["croissant"].name == "Croissant"
    assert by_id["croissant"].price == pytest.approx(3.50)
    assert set(by_id["croissant"].allergens) == {"wheat", "dairy"}


def test_load_json_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """load_json('menu.json') resolves against PROJECT_ROOT even from another working directory."""
    monkeypatch.chdir(tmp_path)
    items = load_json("menu.json")
    assert len(items) == 12
    models = load_menu_items("menu.json")
    assert len(models) == 12
    assert any(m.id == "miami-cafecito" for m in models)


def test_format_item_for_embedding_includes_dairy_free_hints() -> None:
    """format_item_for_embedding emits rich searchable text and dairy-free/lactose-free hints."""
    items = {m.id: m for m in load_menu_items(PROJECT_ROOT / "menu.json")}
    oat_text = format_item_for_embedding(items["oat-milk-latte"])
    assert "Oat Milk Latte" in oat_text
    assert "$5.25" in oat_text
    assert "dairy-free lactose-free" in oat_text.lower()

    espresso_text = format_item_for_embedding(items["espresso"])
    assert "Allergen-free" in espresso_text


def test_embedding_service_deterministic_and_fallback() -> None:
    """EmbeddingService produces deterministic L2-normalized 768-dim vectors and falls back cleanly."""
    cfg_det = RuntimeConfig(embedding_provider="deterministic")
    svc_det = EmbeddingService(cfg_det)

    res1 = svc_det.embed_text("strong warm espresso")
    res2 = svc_det.embed_text("strong warm espresso")
    assert res1.provider == "deterministic"
    assert res1.model == "hash-768d"
    assert res1.dimensions == HASH_EMBED_DIM
    assert len(res1.vector) == HASH_EMBED_DIM
    assert res1.vector == res2.vector
    norm = math.sqrt(sum(v * v for v in res1.vector))
    assert norm == pytest.approx(1.0, abs=1e-4)

    # Unreachable Ollama endpoint must cleanly fall back to deterministic embeddings
    cfg_bad_ollama = RuntimeConfig(
        embedding_provider="ollama",
        ollama_base_url="http://127.0.0.1:59999",
    )
    res_fallback = EmbeddingService(cfg_bad_ollama).embed_text("oat milk latte")
    assert res_fallback.provider == "deterministic"
    assert res_fallback.dimensions == HASH_EMBED_DIM


def test_embedding_service_live_ollama_if_available() -> None:
    """When local Ollama + nomic-embed-text:latest are reachable, verify 768-dim live embeddings."""
    health = check_ollama_health()
    if not (health.get("reachable") and health.get("has_nomic_embed")):
        pytest.skip("Local Ollama with nomic-embed-text:latest not reachable in this environment")

    svc = EmbeddingService(RuntimeConfig(embedding_provider="ollama"))
    res = svc.embed_text("strong warm Cuban coffee")
    assert res.provider == "ollama"
    assert "nomic-embed-text" in res.model
    assert res.dimensions == 768
    norm = math.sqrt(sum(v * v for v in res.vector))
    assert norm == pytest.approx(1.0, abs=1e-4)


def test_vector_store_seed_cosine_search_and_allergen_filtering(tmp_path: Path) -> None:
    """LocalFirestoreVectorStore seeds 12 items, runs COSINE search, and filters dairy/lactose/milk."""
    store = _isolated_store(tmp_path, provider="deterministic")
    seed_summary = store.seed_from_menu_json(force=True)
    assert seed_summary["seeded"] is True
    assert seed_summary["count"] == 12
    assert seed_summary["dimension"] == HASH_EMBED_DIM
    assert store.count() == 12

    # Non-forced second seed should skip cleanly
    skipped_summary = store.seed_from_menu_json(force=False)
    assert skipped_summary["skipped"] is True
    assert skipped_summary["count"] == 12

    index_info = store.get_index_info()
    assert index_info["distance_measure"] == "COSINE"
    assert index_info["dimension"] == HASH_EMBED_DIM
    assert index_info["document_count"] == 12

    matches, query_emb = store.find_nearest("strong warm espresso", limit=4)
    assert query_emb.dimensions == HASH_EMBED_DIM
    assert len(matches) == 4
    sims = [m.cosine_similarity for m in matches]
    assert sims == sorted(sims, reverse=True)
    for m in matches:
        assert m.cosine_distance == pytest.approx(1.0 - m.cosine_similarity, abs=1e-5)

    # Dairy / lactose / milk aliases must all exclude dairy items
    for alias in (["dairy"], ["lactose"], ["milk"]):
        filtered, _ = store.find_nearest(
            "warm creamy latte", limit=12, exclude_allergens=alias
        )
        assert filtered
        for m in filtered:
            allergens_lower = {a.lower() for a in m.item.get("allergens", [])}
            assert "dairy" not in allergens_lower


def test_vector_store_upsert_delete_and_reset(tmp_path: Path) -> None:
    """LocalFirestoreVectorStore supports live upsert_item(), delete_item(), and reset_to_menu_json()."""
    store = _isolated_store(tmp_path, provider="deterministic")
    store.seed_from_menu_json(force=True)
    assert store.count() == 12

    hot_item = MenuItem(
        id="key-lime-cold-brew-float",
        name="Key Lime Cold Brew Float",
        category="Miami Signatures",
        temperature="iced",
        description="Cold brew topped with tangy dairy-free key lime coconut sorbet.",
        price=5.95,
        tags=["cold", "miami", "citrus", "dairy-free"],
        allergens=[],
    )
    upsert_res = store.upsert_item(hot_item)
    assert upsert_res["id"] == "key-lime-cold-brew-float"
    assert store.count() == 13

    matches, _ = store.find_nearest("Key Lime Cold Brew Float", limit=3)
    assert any(m.id == "key-lime-cold-brew-float" for m in matches)

    assert store.delete_item("key-lime-cold-brew-float") is True
    assert store.delete_item("nonexistent-id") is False
    assert store.count() == 12

    # Re-add and verify reset restores exact 12 default items
    store.upsert_item(hot_item)
    assert store.count() == 13
    reset_res = store.reset_to_menu_json()
    assert reset_res["count"] == 12
    assert store.count() == 12
    assert all(item["id"] != "key-lime-cold-brew-float" for item in store.list_items())
