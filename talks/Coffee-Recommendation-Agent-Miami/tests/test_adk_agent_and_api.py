"""Pytest suite for agent.py, ToolCallTrace, FastAPI Cloud Run twin, and Streamlit AppTest."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from google.adk.models.lite_llm import LiteLlm
from streamlit.testing.v1 import AppTest

import agent as barista_agent_module
import cloud_run_local_api
from barista_stack.config import PROJECT_ROOT, get_config
from barista_stack.live_logs import (
    clear_live_events,
    emit_live_event,
    format_ansi_event,
    read_recent_live_events,
)
from barista_stack.tools import (
    clear_tool_traces,
    get_menu,
    pop_tool_traces,
    search_menu_semantic,
    set_active_tool_config,
)


def test_agent_configuration_by_rag_mode_and_provider() -> None:
    """Validate build_barista_agent uses instruction=, mode-scoped tools, and LiteLlm/Gemini."""
    assert barista_agent_module.barista_agent is barista_agent_module.root_agent
    assert barista_agent_module.barista_agent.instruction
    assert "STRICT GROUNDING RULES" in barista_agent_module.barista_prompt

    cfg_json = get_config(llm_provider="ollama", rag_mode="json_tool")
    agent_json = barista_agent_module.build_barista_agent(cfg_json)
    assert isinstance(agent_json.model, LiteLlm)
    assert agent_json.model.model == cfg_json.ollama_model
    assert [fn.__name__ for fn in agent_json.tools] == ["get_menu"]
    assert "Slide 13 JSON Tool" in str(agent_json.instruction)

    cfg_vec = get_config(llm_provider="ollama", rag_mode="vector_search")
    agent_vec = barista_agent_module.build_barista_agent(cfg_vec)
    assert isinstance(agent_vec.model, LiteLlm)
    assert [fn.__name__ for fn in agent_vec.tools] == ["search_menu_semantic"]
    assert "Slide 17 Vector Search" in str(agent_vec.instruction)

    cfg_gemini = get_config(llm_provider="gemini", rag_mode="vector_search")
    agent_gemini = barista_agent_module.build_barista_agent(cfg_gemini)
    assert agent_gemini.model == cfg_gemini.gemini_model


def test_tool_call_trace_recording_for_json_and_vector_modes(tmp_path: Path) -> None:
    """Validate ToolCallTrace capture for get_menu() and search_menu_semantic() in isolation."""
    cfg = get_config(
        rag_mode="json_tool",
        embedding_provider="deterministic",
        menu_path=PROJECT_ROOT / "menu.json",
        vector_db_path=tmp_path / "tools_test.db",
    )
    set_active_tool_config(cfg)
    clear_tool_traces()

    menu_payload = json.loads(get_menu())
    assert len(menu_payload) == 12

    traces = pop_tool_traces()
    assert len(traces) == 1
    assert traces[0].tool_name == "get_menu"
    assert traces[0].rag_mode == "json_tool"
    assert traces[0].items_returned == 12
    assert traces[0].approx_tokens > 0
    assert traces[0].approx_tokens == traces[0].full_menu_tokens
    assert pop_tool_traces() == []

    # Switch to vector search tool
    cfg_vec = get_config(
        rag_mode="vector_search",
        embedding_provider="deterministic",
        menu_path=PROJECT_ROOT / "menu.json",
        vector_db_path=tmp_path / "tools_test.db",
    )
    set_active_tool_config(cfg_vec)
    clear_tool_traces()

    search_payload = json.loads(
        search_menu_semantic(
            query="warm dairy-free oat milk coffee",
            exclude_allergens="dairy",
            top_k=3,
        )
    )
    assert search_payload["excluded_allergens"] == ["dairy"]
    assert len(search_payload["results"]) == 3
    for item in search_payload["results"]:
        assert "dairy" not in [a.lower() for a in item.get("allergens", [])]

    vec_traces = pop_tool_traces()
    assert len(vec_traces) == 1
    tr = vec_traces[0]
    assert tr.tool_name == "search_menu_semantic"
    assert tr.rag_mode == "vector_search"
    assert tr.items_returned == 3
    assert len(tr.vector_matches) == 3
    assert tr.approx_tokens < tr.full_menu_tokens


def test_live_logs_emit_read_format_and_tool_hooks(tmp_path: Path) -> None:
    """Validate live JSONL event logging, ANSI formatting, and automatic tool emission."""
    cfg = get_config(
        rag_mode="vector_search",
        embedding_provider="deterministic",
        menu_path=PROJECT_ROOT / "menu.json",
        vector_db_path=tmp_path / "live_logs_test.db",
    )
    assert cfg.live_log_path == tmp_path / "live_events.jsonl"

    clear_live_events(cfg)
    assert read_recent_live_events(limit=20, config=cfg) == []

    ev = emit_live_event(
        stage="USER",
        title="Stage test prompt",
        detail="Hello Miami",
        session_id="abc123",
        turn_id="turn01",
        elapsed_ms=12.3,
        config=cfg,
    )
    ansi = format_ansi_event(ev)
    assert "USER" in ansi
    assert "Stage test prompt" in ansi
    assert "Hello Miami" in ansi

    set_active_tool_config(cfg)
    clear_tool_traces()
    get_menu()
    search_menu_semantic(query="warm oat latte", exclude_allergens="dairy", top_k=2)

    recent = read_recent_live_events(limit=20, config=cfg)
    assert [r.stage for r in recent] == ["USER", "RAG_RESULT", "RAG_RESULT"]
    assert "get_menu()" in recent[1].title
    assert "search_menu_semantic()" in recent[2].title
    assert "exclude=dairy" in recent[2].detail

    clear_live_events(cfg)
    assert read_recent_live_events(limit=20, config=cfg) == []


def test_cloud_run_local_api_endpoints_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate FastAPI Cloud Run twin endpoints on an isolated SQLite vector DB."""
    db_path = tmp_path / "api_test_twin.db"
    monkeypatch.setenv("BARISTA_VECTOR_DB_PATH", str(db_path))
    monkeypatch.setenv("BARISTA_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("BARISTA_MENU_PATH", str(PROJECT_ROOT / "menu.json"))

    client = TestClient(cloud_run_local_api.app)

    health = client.get("/healthz")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["service"] == "barista-agent-local-cloudrun"
    assert health_data["vector_count"] == 0

    menu_resp = client.get("/api/menu")
    assert menu_resp.status_code == 200
    menu_data = menu_resp.json()
    assert menu_data["count"] == 12
    assert menu_data["source"] == "menu.json"

    manifest_resp = client.get("/api/cloud-run-manifest")
    assert manifest_resp.status_code == 200
    manifest = manifest_resp.json()
    assert manifest["service"] == "barista-agent"
    assert manifest["service_account"] == "barista-agent-sa"
    assert manifest["roles"] == ["roles/aiplatform.user", "roles/datastore.user"]

    # Vector search auto-seeds the isolated DB and enforces allergen exclusions
    vs_resp = client.post(
        "/api/vector-search",
        json={
            "query": "strong warm espresso",
            "top_k": 4,
            "exclude_allergens": ["dairy"],
        },
    )
    assert vs_resp.status_code == 200
    vs_data = vs_resp.json()
    assert vs_data["distance_measure"] == "COSINE"
    assert vs_data["embedding_dimensions"] == 768
    assert len(vs_data["matches"]) == 4
    for match in vs_data["matches"]:
        allergens = {a.lower() for a in match["item"].get("allergens", [])}
        assert "dairy" not in allergens

    # Hot-add an item via /api/menu/items, then reset via /api/menu/reset
    hot_payload = {
        "id": "key-lime-cold-brew-float",
        "name": "Key Lime Cold Brew Float",
        "category": "Miami Signatures",
        "temperature": "iced",
        "description": "Cold brew with dairy-free key lime coconut sorbet.",
        "price": 5.95,
        "tags": ["cold", "miami", "dairy-free"],
        "allergens": [],
    }
    upsert_resp = client.post("/api/menu/items", json=hot_payload)
    assert upsert_resp.status_code == 200
    upsert_data = upsert_resp.json()
    assert upsert_data["status"] == "upserted"
    assert upsert_data["total_vector_items"] == 13

    reset_resp = client.post("/api/menu/reset")
    assert reset_resp.status_code == 200
    reset_data = reset_resp.json()
    assert reset_data["status"] == "reset"
    assert reset_data["total_vector_items"] == 12

    logs_resp = client.get("/api/logs/recent?limit=10")
    assert logs_resp.status_code == 200
    logs_data = logs_resp.json()
    assert logs_data["count"] >= 2
    assert any(ev["stage"] == "HOT_ADD" for ev in logs_data["events"])

    del_resp = client.delete("/api/logs")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "cleared"
    assert client.get("/api/logs/recent").json()["count"] == 0


def test_streamlit_apptest_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run headless Streamlit AppTest smoke checks against app.py on an isolated vector DB."""
    db_path = tmp_path / "streamlit_smoke.db"
    monkeypatch.setenv("BARISTA_VECTOR_DB_PATH", str(db_path))
    monkeypatch.setenv("BARISTA_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("BARISTA_MENU_PATH", str(PROJECT_ROOT / "menu.json"))

    app_file = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()
    assert not at.exception
    tab_labels = {t.label for t in at.tabs}
    assert {
        "☕ AI Barista Chat (Slides 13–14 & 16)",
        "🧭 Firestore Vector Search & Hot-Add Studio (Slide 17)",
        "☁️ Cloud Run & Least-Privilege IAM (Slide 15)",
        "🎤 Miami Talk Slide Map (Slides 1–19)",
    }.issubset(tab_labels)
    assert at.session_state["rag_mode"] == "json_tool"
    assert at.session_state["llm_provider"] == "ollama"
    assert at.session_state["show_live_console"] is True

    # Toggle sidebar RAG radio to Slide 17 vector_search and rerun
    rag_radio = at.sidebar.radio(key="sidebar_rag_radio")
    rag_radio.set_value("vector_search").run()
    assert not at.exception
    assert at.session_state["rag_mode"] == "vector_search"

    # Toggle Behind-the-Scenes Live Console off and verify clean render
    console_toggle = at.sidebar.toggle(key="sidebar_live_console_toggle")
    console_toggle.set_value(False).run()
    assert not at.exception
    assert at.session_state["show_live_console"] is False

    # Toggle sidebar LLM provider to gemini and check warning when GOOGLE_API_KEY is absent
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        prov_radio = at.sidebar.radio(key="sidebar_provider_radio")
        prov_radio.set_value("gemini").run()
        assert not at.exception
        assert any("GOOGLE_API_KEY" in w.value for w in at.sidebar.warning)
