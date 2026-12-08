"""Slide 14 Streamlit Chat Interface & Miami Conference Control Center."""

from __future__ import annotations

import html
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
import streamlit as st

from barista_stack.config import (
    PROJECT_ROOT,
    RuntimeConfig,
    check_ollama_health,
    get_config,
)
from barista_stack.firestore_twin import LocalFirestoreVectorStore
from barista_stack.live_logs import (
    LiveLogEvent,
    clear_live_events,
    emit_live_event,
    read_recent_live_events,
)
from barista_stack.menu_loader import MenuItem, load_json
from barista_stack.runner import BaristaSessionRunner
from barista_stack.seed_embeddings import seed_menu_vectors

st.set_page_config(
    page_title="Build an Agentic AI App — Coffee Barista Agent (DeepStation AI × AICamp)",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

MENU_FILTERS = [
    "All",
    "Dairy-Free",
    "Hot",
    "Iced",
    "Bakery",
    "Miami Signatures",
]

STAGE_DEMO_PROMPTS: list[tuple[str, str]] = [
    (
        "🔥 01. Strong & Warm (Slide 16)",
        "Recommend something strong and warm",
    ),
    (
        "🍵 02. Matcha Trap (Slide 16)",
        "Can I get a matcha frappuccino?",
    ),
    (
        "🥛 03. Lactose Intolerant (Slide 16)",
        "I am lactose intolerant. What warm drink should I get, and should I avoid the Cappuccino or Croissant?",
    ),
    (
        "🌴 04. Miami Local Pick",
        "What's a bold Miami-style coffee on your menu?",
    ),
]

KEY_LIME_FLOAT_PAYLOAD: dict[str, Any] = {
    "id": "key-lime-cold-brew-float",
    "name": "Key Lime Cold Brew Float",
    "category": "Miami Signatures",
    "temperature": "iced",
    "description": (
        "Slow-steeped cold brew topped with key lime coconut sorbet—"
        "tangy, refreshing, and 100% dairy-free."
    ),
    "price": 5.95,
    "tags": [
        "cold",
        "refreshing",
        "miami",
        "citrus",
        "dairy-free",
        "lactose-free",
        "vegan",
    ],
    "allergens": [],
}

SLIDE_MAP_ROWS: list[dict[str, str]] = [
    {
        "Slides": "Slides 1–2",
        "Topic": "Cover & Speaker Thesis",
        "Key Concept / Stage Beat": (
            "DeepStation AI × AICamp @ MDC AI Center; reliable agents when something real is riding on the answer"
        ),
        "Files": "slides/index.html, MIAMI_TALK_RUNBOOK.md",
        "Command / UI Beat": "Open slides (:8088) or Tab 1 intro",
    },
    {
        "Slides": "Slides 3–5",
        "Topic": "Grounding Poll, Agent = Model + Tools & Blueprint",
        "Key Concept / Stage Beat": (
            "Stopping menu & allergen hallucinations; 4 milestones from ADK + RAG to Cloud Run & COSINE Vector Search"
        ),
        "Files": "slides/generate_slides.py",
        "Command / UI Beat": "Interactive poll on Slide 3",
    },
    {
        "Slides": "Slides 6–8",
        "Topic": "System Architecture [SVG], ADK Turn Loop [SVG] & Layer Contract",
        "Key Concept / Stage Beat": (
            "Local Stage Parity (:8501/:8080/:11434) ↔ Cloud Run; 6-hop turn lifecycle & strict layer responsibilities"
        ),
        "Files": "agent.py, barista_stack/runner.py, cloud_run_local_api.py",
        "Command / UI Beat": "Expand 🔍 ADK Event & Grounding X-Ray under replies",
    },
    {
        "Slides": "Slides 9–10",
        "Topic": "5 Production Pitfalls & 4-File Build Roadmap",
        "Key Concept / Stage Beat": (
            "Vector negation, rerun amnesia, Gemma 4 tool_responses, prompt stuffing, default SA + 4-module pipeline"
        ),
        "Files": "menu.json, tools.py, agent.py, app.py",
        "Command / UI Beat": "./run_local.sh up",
    },
    {
        "Slides": "Slide 11",
        "Topic": "Step 1: Ground-Truth Menu (menu.json)",
        "Key Concept / Stage Beat": (
            "12 curated items with Miami Cafecito, Cortadito, tags & explicit allergens (no Matcha Frappuccino)"
        ),
        "Files": "menu.json, barista_stack/menu_loader.py",
        "Command / UI Beat": "Sidebar Live Cafe Menu Drawer",
    },
    {
        "Slides": "Slide 12",
        "Topic": "Step 2: Custom Tools & ADK LlmAgent",
        "Key Concept / Stage Beat": (
            "get_menu() + LlmAgent(instruction=...) wired to LiteLlm('ollama_chat/gemma4:latest') or Gemini"
        ),
        "Files": "agent.py, barista_stack/tools.py",
        "Command / UI Beat": "Sidebar Model Runtime selector",
    },
    {
        "Slides": "Slide 13",
        "Topic": "Step 3: Streamlit Session Memory [SVG] & UI",
        "Key Concept / Stage Beat": (
            "Solving stateless rerun amnesia with singleton BaristaSessionRunner in st.session_state + X-Ray"
        ),
        "Files": "app.py, .streamlit/config.toml",
        "Command / UI Beat": "http://127.0.0.1:8501",
    },
    {
        "Slides": "Slide 14",
        "Topic": "Step 4: Cloud Run & Least-Privilege IAM [SVG]",
        "Key Concept / Stage Beat": (
            "barista-agent-sa + roles/aiplatform.user + roles/datastore.user + source buildpacks"
        ),
        "Files": "Procfile, requirements.txt, deploy/source-based-build.sh",
        "Command / UI Beat": "./deploy/source-based-build.sh --dry-run (Tab 3)",
    },
    {
        "Slides": "Slide 15",
        "Topic": "Live Demo Part 1: 3-Prompt Verification",
        "Key Concept / Stage Beat": (
            "Strong & Warm, Matcha Trap refusal, and Lactose Intolerant allergen guardrails"
        ),
        "Files": "cli.py, app.py",
        "Command / UI Beat": "Click Stage Prompt buttons 01–03 in Tab 1 or ./run_local.sh verify",
    },
    {
        "Slides": "Slides 16–18",
        "Topic": "RAG Scaling [SVG], Hybrid Allergen Gate [SVG] & Hot-Add",
        "Key Concept / Stage Beat": (
            "1,186 -> 675 tok (-43%), hard allergen pre-filter before COSINE + live Key Lime Cold Brew Float"
        ),
        "Files": "barista_stack/firestore_twin.py, barista_stack/embeddings.py",
        "Command / UI Beat": "Switch Sidebar to Slide 17 + Hot-Add in Tab 2",
    },
    {
        "Slides": "Slides 19–20",
        "Topic": "Production Takeaways, Enterprise MCP Bridge & Q&A",
        "Key Concept / Stage Beat": (
            "Pluggable Firestore / BigQuery / AlloyDB / Snowflake / Oracle tools; DeepStation × AICamp Q&A"
        ),
        "Files": "tests/, MIAMI_TALK_RUNBOOK.md",
        "Command / UI Beat": ".venv/bin/python -m pytest tests -v",
    },
]


def _inject_styles() -> None:
    """Apply high-contrast warm espresso and cream projector-friendly CSS."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-size: 16px;
        }
        .stApp {
            background-color: #FBF8F3;
            color: #2C1810;
        }
        section[data-testid="stSidebar"] {
            background-color: #F2E9DE;
            border-right: 1px solid #DFD0BE;
        }
        .hero-banner {
            background: linear-gradient(135deg, #2C1810 0%, #5C2E14 60%, #8B4513 100%);
            color: #FBF8F3;
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(44, 24, 16, 0.14);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FBF8F3;
        }
        .hero-banner p {
            margin: 0.35rem 0 0.7rem 0;
            font-size: 1.02rem;
            color: #F5E6D3;
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .status-pill {
            display: inline-block;
            background: rgba(251, 248, 243, 0.16);
            border: 1px solid rgba(251, 248, 243, 0.32);
            color: #FFFDF9;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .menu-card {
            background: #FFFFFF;
            border: 1px solid #E2D4C3;
            border-left: 4px solid #8B4513;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 4px rgba(44, 24, 16, 0.06);
        }
        .menu-card-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
        }
        .menu-card-title {
            font-weight: 700;
            font-size: 1.02rem;
            color: #2C1810;
        }
        .menu-price {
            background: #F5EAE0;
            color: #7A3B10;
            font-weight: 700;
            font-size: 0.88rem;
            padding: 0.12rem 0.5rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .menu-meta {
            font-size: 0.82rem;
            color: #6E4F3A;
            margin-top: 0.15rem;
            margin-bottom: 0.35rem;
            font-weight: 600;
        }
        .menu-desc {
            font-size: 0.9rem;
            color: #3D261A;
            line-height: 1.38;
            margin-bottom: 0.45rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
        }
        .tag-pill {
            background: #F4EDE4;
            color: #5D4037;
            border: 1px solid #E5D7C6;
            padding: 0.1rem 0.45rem;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 500;
        }
        .badge-allergen {
            background: #FDECEC;
            color: #B71C1C;
            border: 1px solid #F5B7B1;
            padding: 0.1rem 0.48rem;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .badge-safe {
            background: #E9F7EF;
            color: #1E7E34;
            border: 1px solid #A9DFBF;
            padding: 0.1rem 0.48rem;
            border-radius: 6px;
            font-size: 0.76rem;
            font-weight: 700;
        }
        .cosine-card {
            background: #FFFFFF;
            border: 1px solid #DFD0BE;
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.6rem;
        }
        .cosine-bar-bg {
            width: 100%;
            height: 10px;
            background: #EFE4D6;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.4rem 0;
        }
        .cosine-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #8B4513 0%, #C87533 100%);
            border-radius: 999px;
        }
        .pipeline-card {
            background: #FFFFFF;
            border: 1px solid #DFD0BE;
            border-top: 4px solid #8B4513;
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            height: 100%;
        }
        .pipeline-step-num {
            display: inline-block;
            background: #8B4513;
            color: #FFFFFF;
            width: 24px;
            height: 24px;
            line-height: 24px;
            text-align: center;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .pipeline-title {
            font-weight: 700;
            font-size: 1rem;
            color: #2C1810;
            margin-bottom: 0.25rem;
        }
        .pipeline-body {
            font-size: 0.88rem;
            color: #4E342E;
            line-height: 1.4;
        }
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        .live-console-box {
            background: #111622;
            border: 1.5px solid #2A3347;
            border-radius: 13px;
            overflow: hidden;
            box-shadow: 0 6px 20px rgba(17, 22, 34, 0.22);
            color: #E8EDF5;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }
        .live-console-hdr {
            background: #1A2233;
            border-bottom: 1px solid #2A3347;
            padding: 0.65rem 0.9rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.86rem;
            font-weight: 700;
            color: #E8EDF5;
        }
        .live-status-live {
            color: #6EE7B7;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(110, 231, 183, 0.35);
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
        }
        .live-status-idle {
            color: #93C5FD;
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(147, 197, 253, 0.3);
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
        }
        .live-console-body {
            max-height: 610px;
            overflow-y: auto;
            padding: 0.75rem 0.85rem;
        }
        .live-empty {
            color: #94A3B8;
            font-size: 0.88rem;
            padding: 1.4rem 0.6rem;
            text-align: center;
            line-height: 1.5;
        }
        .live-turn-card {
            background: #171E2E;
            border: 1px solid #283349;
            border-radius: 10px;
            padding: 0.55rem 0.7rem;
            margin-bottom: 0.65rem;
        }
        .live-turn-card.is-latest {
            border-color: #3B82F6;
            box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.28);
        }
        .live-turn-hdr {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.78rem;
            color: #93C5FD;
            border-bottom: 1px dashed #2A364F;
            padding-bottom: 0.35rem;
            margin-bottom: 0.45rem;
            font-weight: 700;
        }
        .live-ev-row {
            padding: 0.42rem 0.45rem;
            border-radius: 7px;
            margin-bottom: 0.32rem;
            background: rgba(255, 255, 255, 0.025);
            border-left: 3px solid #475569;
        }
        .live-ev-row.ev-USER { border-left-color: #93C5FD; }
        .live-ev-row.ev-SESSION { border-left-color: #60A5FA; }
        .live-ev-row.ev-LLM_THINK { border-left-color: #C084FC; background: rgba(192, 132, 252, 0.06); }
        .live-ev-row.ev-TOOL_CALL { border-left-color: #FBBF24; background: rgba(251, 191, 36, 0.07); }
        .live-ev-row.ev-RAG_RESULT { border-left-color: #34D399; background: rgba(52, 211, 153, 0.07); }
        .live-ev-row.ev-ADK_BRIDGE { border-left-color: #22D3EE; background: rgba(34, 211, 238, 0.06); }
        .live-ev-row.ev-LLM_OUTPUT { border-left-color: #4ADE80; background: rgba(74, 222, 128, 0.08); }
        .live-ev-row.ev-HOT_ADD { border-left-color: #FB7185; background: rgba(251, 113, 133, 0.07); }
        .live-ev-row.ev-ERROR { border-left-color: #F87171; background: rgba(248, 113, 113, 0.12); }
        .live-ev-top {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            font-size: 0.86rem;
        }
        .live-stage-pill {
            display: inline-block;
            padding: 0.08rem 0.42rem;
            border-radius: 5px;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #0F172A;
            background: #CBD5E1;
        }
        .stage-USER { background: #E2E8F0; color: #0F172A; }
        .stage-SESSION { background: #93C5FD; color: #0F172A; }
        .stage-LLM_THINK { background: #D8B4FE; color: #1E1B4B; }
        .stage-TOOL_CALL { background: #FDE68A; color: #451A03; }
        .stage-RAG_RESULT { background: #6EE7B7; color: #064E3B; }
        .stage-ADK_BRIDGE { background: #67E8F9; color: #083344; }
        .stage-LLM_OUTPUT { background: #86EFAC; color: #052E16; }
        .stage-HOT_ADD { background: #FDA4AF; color: #4C0519; }
        .stage-CONFIG { background: #CBD5E1; color: #1E293B; }
        .stage-ERROR { background: #FCA5A5; color: #450A0A; }
        .live-ev-time {
            color: #94A3B8;
            font-size: 0.76rem;
        }
        .live-ev-title {
            color: #F8FAFC;
            font-weight: 700;
            word-break: break-word;
        }
        .live-ev-detail {
            margin-top: 0.25rem;
            padding-left: 0.55rem;
            border-left: 1px solid #334155;
            color: #CBD5E1;
            font-size: 0.81rem;
            line-height: 1.4;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .live-divider {
            text-align: center;
            color: #64748B;
            font-size: 0.76rem;
            margin: 0.45rem 0 0.65rem 0;
            letter-spacing: 0.04em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize Streamlit session state keys cleanly."""
    base_cfg = get_config()
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:8]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_mode" not in st.session_state:
        st.session_state.rag_mode = base_cfg.rag_mode
    if "llm_provider" not in st.session_state:
        st.session_state.llm_provider = base_cfg.llm_provider
    if (
        "runner" not in st.session_state
        or not hasattr(st.session_state.runner, "stream_sync")
    ):
        st.session_state.runner = BaristaSessionRunner(config=base_cfg)
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_hot_add_notice" not in st.session_state:
        st.session_state.last_hot_add_notice = None
    if "show_live_console" not in st.session_state:
        st.session_state.show_live_console = True


def _sync_runner_config() -> RuntimeConfig:
    """Ensure BaristaSessionRunner matches the active sidebar config."""
    desired_cfg = get_config(
        rag_mode=st.session_state.rag_mode,
        llm_provider=st.session_state.llm_provider,
    )
    runner: BaristaSessionRunner = st.session_state.runner
    if (
        runner.config.rag_mode != desired_cfg.rag_mode
        or runner.config.llm_provider != desired_cfg.llm_provider
    ):
        runner.update_config(desired_cfg)
    return runner.config


def _check_local_cloud_run_twin() -> dict[str, Any]:
    """Probe the local FastAPI Cloud Run twin on port 8080 without blocking."""
    try:
        with httpx.Client(timeout=0.4) as client:
            resp = client.get("http://127.0.0.1:8080/healthz")
            resp.raise_for_status()
            return {"reachable": True, "payload": resp.json()}
    except Exception:
        return {"reachable": False, "payload": {}}


def _filter_menu_items(
    items: list[dict[str, Any]], selected_filter: str
) -> list[dict[str, Any]]:
    """Filter menu items for the sidebar Live Cafe Menu Drawer."""
    if selected_filter == "All":
        return items

    filtered: list[dict[str, Any]] = []
    for item in items:
        category = str(item.get("category", "")).strip().lower()
        temp = str(item.get("temperature", "")).strip().lower()
        tags = {str(t).strip().lower() for t in item.get("tags", [])}
        allergens = {str(a).strip().lower() for a in item.get("allergens", [])}

        if selected_filter == "Dairy-Free" and "dairy" not in allergens:
            filtered.append(item)
        elif selected_filter == "Hot" and temp in {"hot", "warm"}:
            filtered.append(item)
        elif selected_filter == "Iced" and temp in {"iced", "cold"}:
            filtered.append(item)
        elif selected_filter == "Bakery" and category == "bakery":
            filtered.append(item)
        elif selected_filter == "Miami Signatures" and (
            category == "miami signatures" or "miami" in tags
        ):
            filtered.append(item)
    return filtered


def _render_menu_card_html(item: dict[str, Any]) -> str:
    """Build sanitized HTML for a single menu item card."""
    name = html.escape(str(item.get("name", "Unknown Item")))
    category = html.escape(str(item.get("category", "")))
    temperature = html.escape(str(item.get("temperature", "")).upper())
    description = html.escape(str(item.get("description", "")))
    price = float(item.get("price", 0.0))
    tags = [str(t) for t in item.get("tags", [])]
    allergens = [str(a) for a in item.get("allergens", [])]
    allergens_lower = {a.strip().lower() for a in allergens}

    badges: list[str] = []
    if allergens:
        for allergen in allergens:
            badges.append(
                f'<span class="badge-allergen">⚠ {html.escape(allergen)}</span>'
            )
    else:
        badges.append('<span class="badge-safe">✓ Allergen-Free</span>')

    if allergens and "dairy" not in allergens_lower:
        badges.append('<span class="badge-safe">✓ Dairy-Free</span>')

    for tag in tags[:5]:
        badges.append(f'<span class="tag-pill">{html.escape(tag)}</span>')

    return (
        '<div class="menu-card">'
        '<div class="menu-card-header">'
        f'<span class="menu-card-title">{name}</span>'
        f'<span class="menu-price">${price:.2f}</span>'
        "</div>"
        f'<div class="menu-meta">{category} • {temperature}</div>'
        f'<div class="menu-desc">{description}</div>'
        f'<div class="badge-row">{"".join(badges)}</div>'
        "</div>"
    )


def _slugify_id(name: str) -> str:
    """Create a URL-safe menu item ID slug from a display name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or f"item-{uuid.uuid4().hex[:6]}"


def _render_sidebar(
    cfg: RuntimeConfig,
    ollama_health: dict[str, Any],
    cloud_twin_status: dict[str, Any],
) -> None:
    """Render Slide 14 dynamic sidebar with stack health, controls, and live menu."""
    with st.sidebar:
        st.markdown("## ☕ Miami Barista Controls")

        # 1. Live Stack Health
        st.markdown("### 🩺 Live Stack Health")
        reachable = bool(ollama_health.get("reachable"))
        has_gemma4 = bool(ollama_health.get("has_gemma4"))
        has_nomic = bool(ollama_health.get("has_nomic_embed"))
        twin_up = bool(cloud_twin_status.get("reachable"))

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f"**Ollama:** {'🟢 Online' if reachable else '🔴 Offline'}"
            )
            st.markdown(
                f"**gemma4:** {'🟢 Ready' if has_gemma4 else '🔴 Missing'}"
            )
        with col_b:
            st.markdown(
                f"**nomic-embed:** {'🟢 Ready' if has_nomic else '🔴 Missing'}"
            )
            st.markdown(
                f"**Twin :8080:** {'🟢 Up' if twin_up else '⚪ Standby'}"
            )

        if not reachable:
            st.caption(
                "Ollama not detected on `127.0.0.1:11434`. Run `ollama serve` "
                "(embeddings fall back to deterministic 768d vectors)."
            )

        st.divider()

        # 2. RAG Architecture Selector
        st.markdown("### 🧭 RAG Architecture")
        rag_labels = {
            "json_tool": "Slide 13: Local menu.json + get_menu()",
            "vector_search": "Slide 17: Firestore Vector Search COSINE find_nearest()",
        }
        selected_rag = st.radio(
            "Select retrieval backend",
            options=["json_tool", "vector_search"],
            index=0 if st.session_state.rag_mode == "json_tool" else 1,
            format_func=lambda key: rag_labels[key],
            key="sidebar_rag_radio",
        )
        if selected_rag != st.session_state.rag_mode:
            st.session_state.rag_mode = selected_rag
            updated_cfg = _sync_runner_config()
            emit_live_event(
                stage="CONFIG",
                title=f"RAG Mode switched → {selected_rag}",
                detail=rag_labels[selected_rag],
                session_id=st.session_state.session_id,
                config=updated_cfg,
            )
            st.rerun()

        # 3. Model Runtime Selector
        st.markdown("### 🤖 Model Runtime")
        model_labels = {
            "ollama": "Local: Ollama gemma4:latest",
            "gemini": "Cloud: Gemini 3.5 Flash",
        }
        selected_provider = st.radio(
            "Select LLM runtime",
            options=["ollama", "gemini"],
            index=0 if st.session_state.llm_provider == "ollama" else 1,
            format_func=lambda key: model_labels[key],
            key="sidebar_provider_radio",
        )
        if selected_provider != st.session_state.llm_provider:
            st.session_state.llm_provider = selected_provider
            updated_cfg = _sync_runner_config()
            emit_live_event(
                stage="CONFIG",
                title=f"Model Runtime switched → {selected_provider}",
                detail=model_labels[selected_provider],
                session_id=st.session_state.session_id,
                config=updated_cfg,
            )
            st.rerun()

        has_google_key = bool(
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        )
        if st.session_state.llm_provider == "gemini" and not has_google_key:
            st.warning(
                "`GOOGLE_API_KEY` is not set in the environment. "
                "Export `GOOGLE_API_KEY` for live Gemini calls, or switch back to "
                "Local Ollama `gemma4:latest` for offline stage runs."
            )

        st.divider()

        # 4. Session ID badge, Reset & Behind-the-Scenes Console toggle
        st.markdown("### 💬 Session & Stage Telemetry")
        st.code(f"Session ID: {st.session_state.session_id}", language=None)
        show_console = st.toggle(
            "🎬 Live Behind-the-Scenes Console",
            value=bool(st.session_state.show_live_console),
            key="sidebar_live_console_toggle",
            help="Show real-time ADK hops, tool calls, COSINE scores, and LLM output next to the chat.",
        )
        st.session_state.show_live_console = bool(show_console)
        if st.button("🔄 Reset Chat Session", width="stretch"):
            new_sid = uuid.uuid4().hex[:8]
            st.session_state.session_id = new_sid
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            emit_live_event(
                stage="CONFIG",
                title=f"Started fresh chat session • {new_sid}",
                detail="Cleared in-UI conversation history for next stage scenario",
                session_id=new_sid,
                config=cfg,
            )
            st.rerun()

        st.divider()

        # 5. Live Cafe Menu Drawer
        st.markdown("### 📋 Live Cafe Menu Drawer")
        if st.session_state.rag_mode == "vector_search":
            store = LocalFirestoreVectorStore(cfg)
            if store.count() == 0:
                store.seed_from_menu_json(cfg.menu_path)
            menu_items = store.list_items()
            st.caption(
                f"Live source: **Firestore Vector Twin** ({len(menu_items)} items)"
            )
        else:
            menu_items = load_json(cfg.menu_path)
            st.caption(f"Live source: **`menu.json`** ({len(menu_items)} items)")

        selected_filter = (
            st.pills(
                "Filter items",
                options=MENU_FILTERS,
                default="All",
                selection_mode="single",
                key="sidebar_menu_filter",
                label_visibility="collapsed",
            )
            or "All"
        )

        visible_items = _filter_menu_items(menu_items, selected_filter)
        if not visible_items:
            st.info("No items match this filter.")
        else:
            cards_html = "".join(
                _render_menu_card_html(item) for item in visible_items
            )
            st.markdown(cards_html, unsafe_allow_html=True)


def _render_xray(telemetry: dict[str, Any]) -> None:
    """Render the expandable ADK Event & Grounding X-Ray under an assistant turn."""
    with st.expander("🔍 ADK Event & Grounding X-Ray", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model", str(telemetry.get("model_name", "—")))
        m2.metric("RAG Mode", str(telemetry.get("rag_mode", "—")))
        m3.metric(
            "Total Latency",
            f"{float(telemetry.get('total_latency_ms', 0.0)):.0f} ms",
        )
        m4.metric(
            "TTFT",
            f"{float(telemetry.get('ttft_ms', 0.0)):.0f} ms",
        )

        tool_traces = telemetry.get("tool_traces") or []
        if not tool_traces:
            st.warning("No tool calls were recorded on this turn.")
        else:
            for idx, trace in enumerate(tool_traces, start=1):
                tool_name = str(trace.get("tool_name", "unknown"))
                args = trace.get("arguments", {})
                items_returned = int(trace.get("items_returned", 0))
                approx_tokens = int(trace.get("approx_tokens", 0))
                full_tokens = int(trace.get("full_menu_tokens", 0))
                tool_latency = float(trace.get("latency_ms", 0.0))

                st.markdown(
                    f"**Tool Call #{idx}:** `{tool_name}` — "
                    f"`{items_returned}` items returned in `{tool_latency:.1f} ms`"
                )
                st.code(
                    f"{tool_name}({json.dumps(args, ensure_ascii=False)})",
                    language="python",
                )

                t_col1, t_col2, t_col3 = st.columns(3)
                t_col1.metric("Prompt Context Tokens (~)", approx_tokens)
                t_col2.metric("Full Menu JSON Tokens (~)", full_tokens)
                if full_tokens > 0 and approx_tokens < full_tokens:
                    pct_saved = round(
                        (1.0 - (approx_tokens / full_tokens)) * 100.0, 1
                    )
                    t_col3.metric("Context Reduction", f"{pct_saved}%")
                else:
                    t_col3.metric("Context Reduction", "0% (Full Catalog)")

                vector_matches = trace.get("vector_matches") or []
                if vector_matches:
                    st.markdown("**COSINE Similarity Ranking (`find_nearest`):**")
                    table_rows = []
                    for rank, match in enumerate(vector_matches, start=1):
                        sim = float(match.get("cosine_similarity", 0.0))
                        dist = float(match.get("cosine_distance", 0.0))
                        allergens_str = (
                            ", ".join(match.get("allergens", [])) or "none"
                        )
                        table_rows.append(
                            {
                                "Rank": rank,
                                "Item": match.get("name", ""),
                                "Price": f"${float(match.get('price', 0.0)):.2f}",
                                "COSINE Similarity": round(sim, 4),
                                "COSINE Distance": round(dist, 4),
                                "Allergens": allergens_str,
                            }
                        )
                    st.dataframe(
                        table_rows,
                        width="stretch",
                        hide_index=True,
                    )

        thinking_text = str(telemetry.get("thinking_text") or "").strip()
        if thinking_text:
            st.markdown("**`gemma4` Reasoning Trace (`thought` parts):**")
            st.code(thinking_text, language="text")

        adk_events = telemetry.get("adk_events") or []
        if adk_events:
            with st.popover(f"Raw ADK Events ({len(adk_events)})"):
                st.json(adk_events)


_STAGE_STEP_ICONS: dict[str, str] = {
    "USER": "💬",
    "SESSION": "🧵",
    "LLM_THINK": "🧠",
    "TOOL_CALL": "🔧",
    "RAG_RESULT": "📚",
    "ADK_BRIDGE": "🔌",
    "LLM_OUTPUT": "✅",
    "HOT_ADD": "⚡",
    "CONFIG": "⚙️",
    "ERROR": "🚨",
}


def _truncate_detail(text: str, limit: int = 1200) -> str:
    """Truncate overly long log details cleanly for the live terminal feed."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " …"


def _render_live_console_html(
    events: list[LiveLogEvent],
    is_running: bool = False,
) -> str:
    """Render a dark projector-grade terminal console with newest turn pinned at top."""
    status_badge = (
        '<span class="live-status-live">● STREAMING LIVE</span>'
        if is_running
        else f'<span class="live-status-idle">{len(events)} events captured</span>'
    )
    header = (
        '<div class="live-console-hdr">'
        "<span>⚡ ADK Runtime + Tool + LLM Telemetry Stream</span>"
        f"{status_badge}"
        "</div>"
    )

    if not events:
        body = (
            '<div class="live-empty">'
            "Waiting for stage interaction…<br>"
            "Click any <strong>Stage Demo Prompt</strong> or send a message to watch "
            "session state, <code>gemma4</code> thinking, ADK <code>FunctionCall</code>s, "
            "COSINE scores, and grounded outputs stream live."
            "</div>"
        )
        return f'<div class="live-console-box">{header}<div class="live-console-body">{body}</div></div>'

    # Group contiguous events by turn_id so newest turn appears first (top),
    # while steps inside that turn stay chronological (USER -> TOOL -> OUTPUT).
    groups: list[tuple[str, list[LiveLogEvent]]] = []
    for ev in events:
        key = ev.turn_id or f"solo-{ev.event_id}"
        if groups and ev.turn_id and groups[-1][0] == ev.turn_id:
            groups[-1][1].append(ev)
        else:
            groups.append((key, [ev]))

    blocks_html: list[str] = []
    reversed_groups = list(reversed(groups))
    for g_idx, (group_key, group_events) in enumerate(reversed_groups):
        if g_idx == 1:
            blocks_html.append(
                '<div class="live-divider">── Earlier Stage Events ──</div>'
            )

        is_latest_turn = g_idx == 0 and not group_key.startswith("solo-")
        card_cls = "live-turn-card is-latest" if is_latest_turn else "live-turn-card"
        turn_hdr_html = ""
        if not group_key.startswith("solo-"):
            sess_label = html.escape(group_events[0].session_id or "—")
            total_ms = max(e.elapsed_ms for e in group_events)
            turn_hdr_html = (
                '<div class="live-turn-hdr">'
                f'<span>TURN {html.escape(group_key)} • Session {sess_label}</span>'
                f"<span>{len(group_events)} hops • {total_ms:.0f} ms</span>"
                "</div>"
            )

        rows_html: list[str] = []
        for ev in group_events:
            stage_esc = html.escape(ev.stage)
            time_label = html.escape(ev.timestamp)
            if ev.elapsed_ms > 0:
                time_label += f" (+{ev.elapsed_ms:.0f}ms)"
            title_esc = html.escape(ev.title)
            detail_html = ""
            if ev.detail.strip():
                detail_html = (
                    f'<div class="live-ev-detail">'
                    f"{html.escape(_truncate_detail(ev.detail.strip()))}"
                    "</div>"
                )
            rows_html.append(
                f'<div class="live-ev-row ev-{stage_esc}">'
                '<div class="live-ev-top">'
                f'<span class="live-stage-pill stage-{stage_esc}">{stage_esc}</span>'
                f'<span class="live-ev-time">{time_label}</span>'
                f'<span class="live-ev-title">{title_esc}</span>'
                "</div>"
                f"{detail_html}"
                "</div>"
            )

        blocks_html.append(
            f'<div class="{card_cls}">{turn_hdr_html}{"".join(rows_html)}</div>'
        )

    return (
        f'<div class="live-console-box">'
        f"{header}"
        f'<div class="live-console-body">{"".join(blocks_html)}</div>'
        f"</div>"
    )


def _render_latest_inspector(messages: list[dict[str, Any]]) -> None:
    """Render raw JSON/event inspector for the most recent assistant turn."""
    latest_telemetry: Optional[dict[str, Any]] = None
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("telemetry"):
            latest_telemetry = msg["telemetry"]
            break

    if not latest_telemetry:
        return

    with st.expander("📦 Latest Turn Raw Tool Payload & ADK Events", expanded=False):
        traces = latest_telemetry.get("tool_traces") or []
        if traces:
            last_trace = traces[-1]
            st.caption(
                f"Tool `{last_trace.get('tool_name', '')}` preview "
                f"({last_trace.get('items_returned', 0)} items, "
                f"~{last_trace.get('approx_tokens', 0)} tokens)"
            )
            st.code(last_trace.get("raw_preview") or "", language="json")
        adk_events = latest_telemetry.get("adk_events") or []
        if adk_events:
            st.json(adk_events)


def _run_barista_turn(
    prompt: str,
    runner: BaristaSessionRunner,
    console_slot: Optional[Any] = None,
) -> None:
    """Append user prompt, stream live ADK logs, invoke runner, and store telemetry."""
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "telemetry": None}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    live_buffer = (
        read_recent_live_events(limit=60, config=runner.config)
        if console_slot is not None
        else []
    )
    seen_ids = {ev.event_id for ev in live_buffer}

    with st.chat_message("assistant"):
        telemetry_dict: Optional[dict[str, Any]] = None
        with st.status(
            f"⚡ Running ADK Turn via `{runner.config.llm_provider}` (`{runner.config.rag_mode}`)...",
            expanded=True,
        ) as status_box:
            try:
                telemetry = None
                for kind, item in runner.stream_sync(
                    prompt=prompt,
                    session_id=st.session_state.session_id,
                ):
                    if kind == "event":
                        ev: LiveLogEvent = item
                        icon = _STAGE_STEP_ICONS.get(ev.stage, "•")
                        status_box.write(f"{icon} **{ev.stage}**: {ev.title}")
                        if console_slot is not None:
                            if ev.event_id not in seen_ids:
                                live_buffer.append(ev)
                                seen_ids.add(ev.event_id)
                            console_slot.markdown(
                                _render_live_console_html(
                                    live_buffer[-70:], is_running=True
                                ),
                                unsafe_allow_html=True,
                            )
                    elif kind == "done":
                        telemetry = item

                if telemetry is None:
                    raise RuntimeError("No TurnTelemetry returned from BaristaSessionRunner.")

                reply_text = (
                    telemetry.response_text.strip()
                    or "I checked our menu, but did not receive a text response."
                )
                telemetry_dict = telemetry.model_dump()
                status_box.update(
                    label=(
                        f"✅ Grounded reply in {telemetry.total_latency_ms:.0f} ms "
                        f"• {len(telemetry.tool_traces)} tool call(s)"
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                reply_text = (
                    f"⚠️ Could not complete model call (`{type(exc).__name__}`): {exc}\n\n"
                    "If using Local Ollama, verify `ollama serve` is running with `gemma4:latest`. "
                    "If using Cloud Gemini, verify `GOOGLE_API_KEY` is exported."
                )
                telemetry_dict = None
                status_box.update(
                    label=f"⚠️ Model call failed ({type(exc).__name__})",
                    state="error",
                    expanded=True,
                )

        if console_slot is not None:
            console_slot.markdown(
                _render_live_console_html(
                    read_recent_live_events(limit=70, config=runner.config),
                    is_running=False,
                ),
                unsafe_allow_html=True,
            )

        st.markdown(reply_text)
        if telemetry_dict is not None:
            _render_xray(telemetry_dict)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "telemetry": telemetry_dict,
        }
    )


def _render_chat_tab(runner: BaristaSessionRunner) -> None:
    """Render Tab 1: AI Barista Chat + split-screen Behind-the-Scenes Live Logs."""
    st.markdown("### 🎤 One-Click Stage Demo Prompts")
    btn_cols = st.columns(4)
    for idx, (label, prompt_text) in enumerate(STAGE_DEMO_PROMPTS):
        with btn_cols[idx]:
            if st.button(
                label,
                key=f"stage_prompt_btn_{idx}",
                width="stretch",
                help=prompt_text,
            ):
                st.session_state.pending_prompt = prompt_text

    st.divider()

    def _render_chat_column(console_slot: Optional[Any]) -> Optional[str]:
        if not st.session_state.messages:
            st.info(
                "Click any **Stage Demo Prompt** above or type a coffee question below. "
                "Watch live ADK hops, tool calls, COSINE scores, and LLM thinking stream on the right."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("telemetry"):
                    _render_xray(msg["telemetry"])

        chat_prompt = st.chat_input(
            "Ask your Miami Barista (e.g., 'Do you have anything citrusy and cold with key lime?')"
        )
        active = chat_prompt or st.session_state.pending_prompt
        if active:
            st.session_state.pending_prompt = None
            _run_barista_turn(active, runner, console_slot=console_slot)
        return active

    if st.session_state.show_live_console:
        chat_col, console_col = st.columns([1.08, 1.0], gap="large")
        with console_col:
            st.markdown("### 🎬 Behind-the-Scenes Live Logs")
            ctrl_c1, ctrl_c2 = st.columns([0.36, 0.64])
            with ctrl_c1:
                if st.button("🧹 Clear Logs", key="clear_live_logs_btn", width="stretch"):
                    clear_live_events(runner.config)
                    st.rerun()
            with ctrl_c2:
                st.caption("Terminal tailer: `./run_local.sh logs`")

            console_slot = st.empty()
            console_slot.markdown(
                _render_live_console_html(
                    read_recent_live_events(limit=70, config=runner.config),
                    is_running=False,
                ),
                unsafe_allow_html=True,
            )
            inspector_slot = st.empty()

        with chat_col:
            _render_chat_column(console_slot=console_slot)

        with inspector_slot.container():
            _render_latest_inspector(st.session_state.messages)
    else:
        _render_chat_column(console_slot=None)


def _render_vector_studio_tab(cfg: RuntimeConfig) -> None:
    """Render Tab 2: Firestore Vector Search & Hot-Add Studio (Slide 17)."""
    st.markdown("### 🧭 Slide 17: Firestore Vector Search Migration Pipeline")
    pipeline_steps = [
        (
            "1",
            "Native Mode",
            "Cloud Firestore Native Mode stores JSON documents in collection `coffee_menu` (SQLite twin locally).",
        ),
        (
            "2",
            "Seed Embeddings",
            "Embed name, category, description, tags, and allergens into 768d vectors via `nomic-embed-text:latest`.",
        ),
        (
            "3",
            "COSINE Vector Index",
            "Create a single-field COSINE vector index on `embedding` (`dimension=768`, `distance_measure=COSINE`).",
        ),
        (
            "4",
            "find_nearest()",
            "Retrieve only top-k semantic matches with allergen filtering—cutting prompt tokens vs full `menu.json`.",
        ),
    ]
    step_cols = st.columns(4)
    for col, (num, title, desc) in zip(step_cols, pipeline_steps):
        with col:
            st.markdown(
                f'<div class="pipeline-card">'
                f'<div class="pipeline-step-num">{num}</div>'
                f'<div class="pipeline-title">{html.escape(title)}</div>'
                f'<div class="pipeline-body">{html.escape(desc)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    store = LocalFirestoreVectorStore(cfg)
    if store.count() == 0:
        store.seed_from_menu_json(cfg.menu_path)
    idx_info = store.get_index_info()

    st.markdown("")
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Collection", str(idx_info.get("collection", "coffee_menu")))
    i2.metric("Indexed Documents", int(idx_info.get("document_count", 0)))
    i3.metric("Vector Dimension", int(idx_info.get("dimension", 0)))
    i4.metric("Distance Measure", str(idx_info.get("distance_measure", "COSINE")))

    if st.session_state.last_hot_add_notice:
        st.success(st.session_state.last_hot_add_notice)
        st.session_state.last_hot_add_notice = None

    st.divider()

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.markdown("### 🔎 Interactive Semantic Query Tester (`find_nearest`)")
        st.caption(
            "Runs live COSINE vector retrieval directly against the Firestore twin—no LLM call required."
        )
        query_text = st.text_input(
            "Semantic query",
            value="dairy-free warm creamy",
            key="vector_tester_query",
        )
        top_k = st.slider(
            "top_k results",
            min_value=1,
            max_value=12,
            value=5,
            key="vector_tester_topk",
        )
        ex_cols = st.columns(3)
        excl_dairy = ex_cols[0].checkbox("Exclude dairy", value=False)
        excl_wheat = ex_cols[1].checkbox("Exclude wheat", value=False)
        excl_oats = ex_cols[2].checkbox("Exclude oats", value=False)

        exclude_allergens = []
        if excl_dairy:
            exclude_allergens.append("dairy")
        if excl_wheat:
            exclude_allergens.append("wheat")
        if excl_oats:
            exclude_allergens.append("oats")

        if query_text.strip():
            matches, emb_res = store.find_nearest(
                query=query_text.strip(),
                limit=top_k,
                distance_measure="COSINE",
                exclude_allergens=exclude_allergens or None,
            )
            st.caption(
                f"Query embedded with `{emb_res.provider}` / `{emb_res.model}` "
                f"({emb_res.dimensions}d) in **{emb_res.latency_ms:.1f} ms**"
            )
            if not matches:
                st.warning("No matching items after allergen filtering.")
            else:
                for rank, match in enumerate(matches, start=1):
                    item = match.item
                    sim = max(0.0, min(1.0, float(match.cosine_similarity)))
                    pct = round(sim * 100.0, 1)
                    allergens = item.get("allergens", [])
                    allergens_html = (
                        "".join(
                            f'<span class="badge-allergen">⚠ {html.escape(str(a))}</span>'
                            for a in allergens
                        )
                        if allergens
                        else '<span class="badge-safe">✓ Dairy-Free & Allergen-Free</span>'
                    )
                    st.markdown(
                        f'<div class="cosine-card">'
                        f'<div class="menu-card-header">'
                        f'<span class="menu-card-title">#{rank} {html.escape(str(item.get("name", "")))}</span>'
                        f'<span class="menu-price">${float(item.get("price", 0.0)):.2f}</span>'
                        f"</div>"
                        f'<div class="menu-meta">COSINE similarity: <strong>{match.cosine_similarity:.4f}</strong> '
                        f'• COSINE distance: <strong>{match.cosine_distance:.4f}</strong></div>'
                        f'<div class="cosine-bar-bg"><div class="cosine-bar-fill" style="width: {pct}%;"></div></div>'
                        f'<div class="menu-desc">{html.escape(str(item.get("description", "")))}</div>'
                        f'<div class="badge-row">{allergens_html}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    with right_col:
        st.markdown("### ⚡ Zero-Restart Dynamic Menu Hot-Update")
        st.caption(
            "Upsert new items straight into the vector store without editing `menu.json` or restarting the container."
        )

        if st.button(
            '🌴 Hot-Add "Key Lime Cold Brew Float" ($5.95, Dairy-Free)',
            type="primary",
            width="stretch",
        ):
            item = MenuItem.model_validate(KEY_LIME_FLOAT_PAYLOAD)
            res = store.upsert_item(item)
            emit_live_event(
                stage="HOT_ADD",
                title=f"Hot-Added MenuItem: {item.name} (${item.price:.2f})",
                detail=(
                    f"Embedded via {res['provider']} / {res['model']} ({res['dimension']}d) "
                    f"in {res['latency_ms']:.1f} ms — queryable immediately!"
                ),
                payload={"item": item.model_dump(), "result": res},
                session_id=st.session_state.session_id,
                config=cfg,
            )
            st.session_state.last_hot_add_notice = (
                f'Hot-added "{item.name}" (${item.price:.2f}) via `{res["provider"]}` / '
                f'`{res["model"]}` ({res["dimension"]}d) in {res["latency_ms"]:.1f} ms. '
                "Switch Sidebar RAG Mode to Slide 17 to see it in the Live Menu Drawer and query it in Tab 1!"
            )
            st.rerun()

        act_c1, act_c2 = st.columns(2)
        with act_c1:
            if st.button(
                "↩️ Reset Vector Store to Default menu.json",
                width="stretch",
            ):
                reset_res = store.reset_to_menu_json(cfg.menu_path)
                emit_live_event(
                    stage="HOT_ADD",
                    title=f"Reset Vector Store → {reset_res['count']} items",
                    detail="Restored default menu.json items in SQLite COSINE store",
                    session_id=st.session_state.session_id,
                    config=cfg,
                )
                st.session_state.last_hot_add_notice = (
                    f"Vector store reset to default `menu.json` ({reset_res['count']} items)."
                )
                st.rerun()
        with act_c2:
            if st.button("🔄 Re-Seed Embeddings", width="stretch"):
                seed_res = seed_menu_vectors(force=True, config=cfg)
                st.session_state.last_hot_add_notice = (
                    f"Re-seeded {seed_res['count']} items ({seed_res['dimension']}d "
                    f"{seed_res['provider']} / {seed_res['model']})."
                )
                st.rerun()

        st.markdown("#### ➕ Custom Menu Item Upsert")
        with st.form("custom_hot_add_form", clear_on_submit=True):
            c_name = st.text_input("Name", placeholder="Guava Pastelito Cold Foam")
            c_desc = st.text_area(
                "Description",
                placeholder="Miami guava pastry notes layered with smooth espresso.",
                height=80,
            )
            f_c1, f_c2 = st.columns(2)
            c_price = f_c1.number_input(
                "Price ($)", min_value=0.50, max_value=99.0, value=5.50, step=0.25
            )
            c_temp = f_c2.selectbox(
                "Temperature", options=["iced", "hot", "warm", "room-temp"]
            )
            c_cat = st.selectbox(
                "Category",
                options=[
                    "Miami Signatures",
                    "Hot Coffee",
                    "Cold Coffee",
                    "Plant-Based Espresso",
                    "Seasonal Espresso",
                    "Bakery",
                ],
            )
            c_tags = st.text_input(
                "Tags (comma-separated)",
                value="miami, sweet, dairy-free",
            )
            c_allergens = st.text_input(
                "Allergens (comma-separated, leave blank if none)",
                value="",
            )
            submitted = st.form_submit_button(
                "Upsert Custom Item to Vector Store", width="stretch"
            )

        if submitted:
            if not c_name.strip() or not c_desc.strip():
                st.error("Please provide both a name and description.")
            else:
                custom_item = MenuItem(
                    id=_slugify_id(c_name),
                    name=c_name.strip(),
                    category=c_cat,
                    temperature=c_temp,
                    description=c_desc.strip(),
                    price=float(c_price),
                    tags=[
                        t.strip() for t in c_tags.split(",") if t.strip()
                    ],
                    allergens=[
                        a.strip() for a in c_allergens.split(",") if a.strip()
                    ],
                )
                res = store.upsert_item(custom_item)
                emit_live_event(
                    stage="HOT_ADD",
                    title=f"Custom Upsert: {custom_item.name} (${custom_item.price:.2f})",
                    detail=(
                        f"id={custom_item.id} • {res['dimension']}d vector indexed live"
                    ),
                    payload={"item": custom_item.model_dump(), "result": res},
                    session_id=st.session_state.session_id,
                    config=cfg,
                )
                st.session_state.last_hot_add_notice = (
                    f'Upserted "{custom_item.name}" (id: `{custom_item.id}`, '
                    f"${custom_item.price:.2f}) into Firestore Vector Twin ({res['dimension']}d)."
                )
                st.rerun()


def _read_project_file(rel_path: str) -> str:
    """Safely read a repository file under PROJECT_ROOT for display."""
    target: Path = PROJECT_ROOT / rel_path
    if target.exists():
        return target.read_text(encoding="utf-8")
    return f"# File not found: {rel_path}"


def _render_cloud_run_tab(cloud_twin_status: dict[str, Any]) -> None:
    """Render Tab 3: Cloud Run & Least-Privilege IAM (Slide 15)."""
    st.markdown("### ☁️ Slide 15: Cloud Run Source-Based Build & Least-Privilege IAM")

    iam_steps = [
        (
            "1",
            "Dedicated Service Account",
            "Create `barista-agent-sa` so the Cloud Run container never runs with the overly broad Compute Engine default SA.",
        ),
        (
            "2",
            "Least-Privilege IAM Roles",
            "Bind ONLY `roles/aiplatform.user` (Vertex AI / Gemini) and `roles/datastore.user` (Firestore). Never `roles/editor`.",
        ),
        (
            "3",
            "Zero-Dockerfile Build",
            "Run `gcloud run deploy barista-agent --source .` — Cloud Buildpacks read `Procfile` + `requirements.txt` automatically.",
        ),
    ]
    cols = st.columns(3)
    for col, (num, title, body) in zip(cols, iam_steps):
        with col:
            st.markdown(
                f'<div class="pipeline-card">'
                f'<div class="pipeline-step-num">{num}</div>'
                f'<div class="pipeline-title">{html.escape(title)}</div>'
                f'<div class="pipeline-body">{html.escape(body)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.markdown("### 🔌 Local Cloud Run Runtime Twin (`cloud_run_local_api.py` on `:8080`)")
    twin_up = bool(cloud_twin_status.get("reachable"))
    if twin_up:
        st.success(
            "Local FastAPI Cloud Run Twin is **ONLINE** at `http://localhost:8080`."
        )
    else:
        st.info(
            "Local FastAPI Cloud Run Twin is currently in standby. "
            "Launch full stack with `./run_local.sh up` or API-only with `./run_local.sh api`."
        )

    ep_c1, ep_c2, ep_c3 = st.columns(3)
    ep_c1.markdown(
        "**Interactive Swagger Docs**\n\n[http://localhost:8080/docs](http://localhost:8080/docs)"
    )
    ep_c2.markdown(
        "**Health & Dependency Probe**\n\n[http://localhost:8080/healthz](http://localhost:8080/healthz)"
    )
    ep_c3.markdown(
        "**Slide 15 Manifest JSON**\n\n[http://localhost:8080/api/cloud-run-manifest](http://localhost:8080/api/cloud-run-manifest)"
    )

    with st.expander("📄 Inspect `GET /api/cloud-run-manifest` Payload", expanded=True):
        manifest_data: dict[str, Any] = {
            "service": "barista-agent",
            "service_account": "barista-agent-sa",
            "roles": ["roles/aiplatform.user", "roles/datastore.user"],
            "buildpack_entrypoint": _read_project_file("Procfile").strip(),
            "port": 8080,
            "source_based_deploy": "gcloud run deploy barista-agent --source .",
        }
        if twin_up:
            try:
                with httpx.Client(timeout=0.5) as client:
                    resp = client.get("http://127.0.0.1:8080/api/cloud-run-manifest")
                    if resp.status_code == 200:
                        manifest_data = resp.json()
            except Exception:
                pass
        st.json(manifest_data)

    st.divider()
    st.markdown("### 📦 Deployment Artifacts")
    art_t1, art_t2, art_t3 = st.tabs(
        ["Procfile", "requirements.txt", "deploy/source-based-build.sh"]
    )
    with art_t1:
        st.code(_read_project_file("Procfile"), language="bash")
    with art_t2:
        st.code(_read_project_file("requirements.txt"), language="text")
    with art_t3:
        st.code(_read_project_file("deploy/source-based-build.sh"), language="bash")


def _render_slide_map_tab() -> None:
    """Render Tab 4: Interactive Miami Talk Slide Map (Slides 1–19)."""
    st.markdown("### 🎤 Miami Talk Slide Map (`Coffee Agent (1).pptx`, Slides 1–19)")
    search_filter = st.text_input(
        "Filter slides by keyword, file, or slide number",
        placeholder="e.g., Slide 16, Firestore, IAM, menu.json, gemma4",
        key="slide_map_filter",
    ).strip().lower()

    if search_filter:
        rows = [
            row
            for row in SLIDE_MAP_ROWS
            if any(search_filter in val.lower() for val in row.values())
        ]
    else:
        rows = SLIDE_MAP_ROWS

    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption(
        "Tip: Keep `MIAMI_TALK_RUNBOOK.md` handy for the 30-minute DeepStation AI × AICamp @ Miami Dade College stage script."
    )


def main() -> None:
    """Entry point for the Miami Coffee Recommendation Agent Streamlit app."""
    _inject_styles()
    _init_session_state()
    cfg = _sync_runner_config()

    ollama_health = check_ollama_health(cfg.ollama_base_url)
    cloud_twin_status = _check_local_cloud_run_twin()
    runner: BaristaSessionRunner = st.session_state.runner

    _render_sidebar(cfg, ollama_health, cloud_twin_status)

    active_model = (
        cfg.ollama_model if cfg.llm_provider == "ollama" else cfg.gemini_model
    )
    rag_badge = (
        "Slide 13: JSON Tool (get_menu)"
        if cfg.rag_mode == "json_tool"
        else "Slide 17: Firestore Vector Search (COSINE)"
    )

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>☕ Build an Agentic AI App — Coffee Barista Agent</h1>
            <p>DeepStation AI × AICamp • AI Center at Miami Dade College (Dec 8, 2026) — Grounded Google ADK + Local Gemma 4 + Cloud Run Parity</p>
            <div class="status-strip">
                <span class="status-pill">🤖 {html.escape(active_model)}</span>
                <span class="status-pill">🧭 {html.escape(rag_badge)}</span>
                <span class="status-pill">💬 Session: {html.escape(st.session_state.session_id)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "☕ AI Barista Chat (Slides 13–14 & 16)",
            "🧭 Firestore Vector Search & Hot-Add Studio (Slide 17)",
            "☁️ Cloud Run & Least-Privilege IAM (Slide 15)",
            "🎤 Miami Talk Slide Map (Slides 1–19)",
        ]
    )

    with tab1:
        _render_chat_tab(runner)
    with tab2:
        _render_vector_studio_tab(cfg)
    with tab3:
        _render_cloud_run_tab(cloud_twin_status)
    with tab4:
        _render_slide_map_tab()


if __name__ == "__main__":
    main()
