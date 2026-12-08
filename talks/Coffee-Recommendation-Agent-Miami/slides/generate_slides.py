#!/usr/bin/env python3
"""Generate the auditorium-scale 20-slide web presentation & synchronized speaker console
for DeepStation AI x AICamp @ Miami Dade College (Dec 8, 2026).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

SLIDES_DIR = Path(__file__).resolve().parent
DEMO_URL = "http://127.0.0.1:8501"
API_DOCS_URL = "http://127.0.0.1:8080/docs"


def _demo_pills() -> str:
    return (
        '<div class="demo-pill-bar">'
        f'<a class="demo-pill demo-pill-primary" href="{DEMO_URL}" target="_blank" rel="noopener">☕ Open Live Demo (:8501)</a>'
        f'<a class="demo-pill" href="{API_DOCS_URL}" target="_blank" rel="noopener">⚡ API Twin (:8080/docs)</a>'
        "</div>"
    )


def _code_card(title: str, code: str, fill: bool = True) -> str:
    cls = "terminal-card fill-card" if fill else "terminal-card"
    return (
        f'<div class="{cls}">'
        '<div class="term-header">'
        '<div class="term-dots"><span class="dot-r"></span><span class="dot-y"></span><span class="dot-g"></span></div>'
        f'<span class="term-title">{html.escape(title)}</span>'
        '<button class="copy-btn" onclick="copyCode(this)">📋 Copy</button>'
        "</div>"
        f'<pre class="term-body"><code>{html.escape(code)}</code></pre>'
        "</div>"
    )


SVG_ARCH_SYSTEM = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="End-to-End Local-First and Cloud Run Architecture">
  <defs>
    <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A73E8"/>
    </marker>
    <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
    <marker id="arrD" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#5F6368"/>
    </marker>
  </defs>

  <!-- Outer Cloud Run / Local Twin Boundary -->
  <rect x="334" y="10" width="760" height="660" rx="22" fill="#F8FAFF" stroke="#1A73E8" stroke-width="3.5" stroke-dasharray="12 7"/>
  <rect x="356" y="24" width="560" height="44" rx="22" fill="#1A73E8"/>
  <text x="636" y="53" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#FFFFFF">Cloud Run Container  ↔  Local FastAPI Twin (:8080)</text>

  <!-- Col 1: Clients & Stage Interfaces (Full Height) -->
  <rect x="10" y="24" width="268" height="632" rx="20" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2.5"/>
  <rect x="10" y="24" width="268" height="64" rx="20" fill="#202124"/>
  <rect x="10" y="68" width="268" height="20" fill="#202124"/>
  <text x="144" y="64" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#FFFFFF">1. Stage Clients</text>

  <rect x="28" y="112" width="232" height="156" rx="14" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2.5"/>
  <text x="144" y="150" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">Streamlit UI</text>
  <text x="144" y="184" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#8A4B00">app.py (:8501)</text>
  <text x="144" y="218" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Chat + Menu Drawer</text>
  <text x="144" y="244" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Event X-Ray + Hot-Add</text>

  <rect x="28" y="290" width="232" height="156" rx="14" fill="#F1F3F4" stroke="#DADCE0" stroke-width="2"/>
  <text x="144" y="330" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">FastAPI Twin</text>
  <text x="144" y="364" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#174EA6">:8080/docs</text>
  <text x="144" y="398" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">/api/chat  /healthz</text>
  <text x="144" y="424" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">/api/menu/items</text>

  <rect x="28" y="468" width="232" height="162" rx="14" fill="#F1F3F4" stroke="#DADCE0" stroke-width="2"/>
  <text x="144" y="508" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">CLI Verifier</text>
  <text x="144" y="542" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17.5" font-weight="700" fill="#137333">--verify-slides</text>
  <text x="144" y="576" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Automated Slide 15</text>
  <text x="144" y="602" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">&amp; Slide 18 E2E Gate</text>

  <!-- Arrows Col 1 <-> Col 2 -->
  <line x1="278" y1="255" x2="346" y2="255" stroke="#1A73E8" stroke-width="4" marker-end="url(#arrB)"/>
  <text x="312" y="242" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="16" font-weight="700" fill="#174EA6">Prompt</text>
  <line x1="346" y1="305" x2="278" y2="305" stroke="#137333" stroke-width="4" marker-end="url(#arrG)"/>
  <text x="312" y="330" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="16" font-weight="700" fill="#137333">X-Ray</text>

  <!-- Col 2: ADK Runtime -->
  <rect x="356" y="88" width="352" height="564" rx="18" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <text x="532" y="130" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#174EA6">2. Google ADK Runtime</text>

  <rect x="376" y="152" width="312" height="146" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="532" y="192" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">InMemoryRunner</text>
  <text x="532" y="226" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Persists session history</text>
  <text x="532" y="252" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">&amp; streams ADK events</text>
  <text x="532" y="282" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#1A73E8">barista_stack/runner.py</text>

  <rect x="376" y="316" width="312" height="164" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="532" y="356" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">LlmAgent (barista)</text>
  <text x="532" y="390" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Strict menu-only &amp;</text>
  <text x="532" y="416" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">allergen-safe prompt</text>
  <text x="532" y="446" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#1A73E8">agent.py (instruction=)</text>
  <text x="532" y="470" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="16" fill="#137333">ToolCallTrace capture</text>

  <rect x="376" y="498" width="312" height="136" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="532" y="534" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#137333">Pluggable RAG Tools</text>
  <text x="532" y="568" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17.5" font-weight="700" fill="#202124">get_menu()</text>
  <text x="532" y="596" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17.5" font-weight="700" fill="#202124">search_menu_semantic()</text>
  <text x="532" y="622" text-anchor="middle" font-family="Roboto, sans-serif" font-size="16" fill="#3C4043">barista_stack/tools.py</text>

  <!-- Col 3: Data Grounding Layer -->
  <rect x="740" y="316" width="336" height="336" rx="18" fill="#FFFFFF" stroke="#34A853" stroke-width="2.5"/>
  <text x="908" y="358" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#137333">3. Grounding Data Layer</text>

  <rect x="760" y="382" width="296" height="114" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2"/>
  <text x="908" y="420" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">Phase 1: menu.json</text>
  <text x="908" y="452" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">12 items · prices · tags</text>
  <text x="908" y="478" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#137333">Explicit dairy/wheat/oats</text>

  <rect x="760" y="514" width="296" height="118" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="908" y="552" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#174EA6">Phase 2: Vector Store</text>
  <text x="908" y="584" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">SQLite COSINE Twin</text>
  <text x="908" y="610" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#174EA6">↔ Cloud Firestore Index</text>

  <!-- Arrow Tools <-> Data Layer -->
  <line x1="688" y1="566" x2="734" y2="566" stroke="#137333" stroke-width="4" marker-end="url(#arrG)" marker-start="url(#arrG)"/>

  <!-- Col 4: Model & Embed Runtimes (Full Height) -->
  <rect x="1140" y="24" width="350" height="632" rx="20" fill="#FFFFFF" stroke="#EA4335" stroke-width="2.5"/>
  <rect x="1140" y="24" width="350" height="64" rx="20" fill="#FCE8E6"/>
  <rect x="1140" y="68" width="350" height="20" fill="#FCE8E6"/>
  <text x="1315" y="64" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#C5221F">4. Model &amp; Embed</text>

  <rect x="1160" y="108" width="310" height="222" rx="16" fill="#F8F9FA" stroke="#202124" stroke-width="2.5"/>
  <text x="1315" y="148" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">Stage Mode: 100% Local</text>
  <text x="1315" y="186" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="19" font-weight="700" fill="#1A73E8">ollama_chat/gemma4</text>
  <text x="1315" y="218" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Native tools + thinking</text>
  <text x="1315" y="258" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#137333">nomic-embed-text</text>
  <text x="1315" y="286" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">768-dim local vectors</text>
  <text x="1315" y="314" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="16" fill="#5F6368">127.0.0.1:11434</text>

  <rect x="1160" y="350" width="310" height="202" rx="16" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <text x="1315" y="390" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#174EA6">Cloud Mode: 1-Click</text>
  <text x="1315" y="430" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="19.5" font-weight="700" fill="#1A73E8">gemini-3.5-flash</text>
  <text x="1315" y="468" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18.5" font-weight="700" fill="#137333">text-embedding-004</text>
  <text x="1315" y="506" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Vertex AI / Gemini API</text>
  <text x="1315" y="534" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="16" fill="#5F6368">GOOGLE_API_KEY</text>

  <rect x="1160" y="574" width="310" height="60" rx="12" fill="#202124"/>
  <text x="1315" y="611" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#FFFFFF">Zero Agent Rewrite on Switch</text>

  <!-- Arrows Agent <-> Models & Data <-> Embedder -->
  <line x1="688" y1="220" x2="1132" y2="220" stroke="#1A73E8" stroke-width="4" marker-end="url(#arrB)" marker-start="url(#arrB)"/>
  <text x="910" y="204" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#174EA6">LiteLlm / Gemini SDK</text>
  <line x1="1076" y1="570" x2="1134" y2="446" stroke="#5F6368" stroke-width="3" stroke-dasharray="7 5" marker-end="url(#arrD)"/>
</svg>
"""

SVG_ADK_LOOP = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Anatomy of One Grounded ADK Turn">
  <defs>
    <marker id="loopB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A73E8"/>
    </marker>
    <marker id="loopG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
  </defs>

  <!-- Step 1 -->
  <rect x="14" y="18" width="456" height="280" rx="20" fill="#F8F9FA" stroke="#DADCE0" stroke-width="2.5"/>
  <circle cx="64" cy="68" r="26" fill="#1A73E8"/>
  <text x="64" y="77" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">1</text>
  <text x="108" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#202124">User Prompt &amp; Session</text>
  <text x="38" y="124" font-family="Roboto, sans-serif" font-size="20" fill="#3C4043">Guest: “Lactose intolerant, warm drink?”</text>
  <rect x="38" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="54" y="188" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#174EA6">get_or_create_session(session_id)</text>
  <text x="54" y="222" font-family="Roboto Mono, monospace" font-size="16.5" fill="#3C4043">runner.run_async(new_message=...)</text>
  <text x="54" y="254" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Appends user Content to session log</text>

  <line x1="470" y1="158" x2="514" y2="158" stroke="#1A73E8" stroke-width="4.5" marker-end="url(#loopB)"/>

  <!-- Step 2 -->
  <rect x="522" y="18" width="456" height="280" rx="20" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <circle cx="572" cy="68" r="26" fill="#1A73E8"/>
  <text x="572" y="77" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">2</text>
  <text x="616" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#174EA6">Model Plans Tool Call</text>
  <text x="546" y="124" font-family="Roboto, sans-serif" font-size="20" fill="#202124">LlmAgent emits structured FunctionCall</text>
  <rect x="546" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="562" y="188" font-family="Roboto Mono, monospace" font-size="16.5" fill="#202124">thinking: "Must check allergens first"</text>
  <text x="562" y="222" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#137333">search_menu_semantic("warm","dairy")</text>
  <text x="562" y="254" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">No answer generated yet—waits for tool</text>

  <line x1="978" y1="158" x2="1022" y2="158" stroke="#137333" stroke-width="4.5" marker-end="url(#loopG)"/>

  <!-- Step 3 -->
  <rect x="1030" y="18" width="456" height="280" rx="20" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <circle cx="1080" cy="68" r="26" fill="#137333"/>
  <text x="1080" y="77" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">3</text>
  <text x="1124" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#137333">Python Tool &amp; Gate</text>
  <text x="1054" y="124" font-family="Roboto, sans-serif" font-size="20" fill="#202124">ADK invokes Python + hard allergen filter</text>
  <rect x="1054" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="1070" y="188" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#C5221F">exclude=["dairy"] -&gt; drops Cappuccino</text>
  <text x="1070" y="222" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#137333">COSINE top: Oat Milk Latte ($5.25)</text>
  <text x="1070" y="254" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Records ToolCallTrace (675 tok, 30ms)</text>

  <!-- Connector 3 -> 4 -->
  <path d="M 1258 298 L 1258 358" stroke="#137333" stroke-width="4.5" fill="none" marker-end="url(#loopG)"/>

  <!-- Step 4 -->
  <rect x="1030" y="368" width="456" height="292" rx="20" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2.5"/>
  <circle cx="1080" cy="418" r="26" fill="#B06000"/>
  <text x="1080" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">4</text>
  <text x="1124" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#202124">Tool Role Injection</text>
  <text x="1054" y="474" font-family="Roboto, sans-serif" font-size="20" fill="#3C4043">ADK maps model-specific tool response</text>
  <rect x="1054" y="500" width="408" height="134" rx="12" fill="#FFFFFF" stroke="#FBBC04" stroke-width="2"/>
  <text x="1070" y="538" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#8A4B00">role="tool_responses" (Gemma 4)</text>
  <text x="1070" y="572" font-family="Roboto Mono, monospace" font-size="16.5" fill="#3C4043">role="function" (Gemini 3.5 Flash)</text>
  <text x="1070" y="608" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Prevents model tool-loop stalls</text>

  <line x1="1030" y1="514" x2="986" y2="514" stroke="#1A73E8" stroke-width="4.5" marker-end="url(#loopB)"/>

  <!-- Step 5 -->
  <rect x="522" y="368" width="456" height="292" rx="20" fill="#FCE8E6" stroke="#EA4335" stroke-width="2.5"/>
  <circle cx="572" cy="418" r="26" fill="#C5221F"/>
  <text x="572" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">5</text>
  <text x="616" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#C5221F">Grounded Synthesis</text>
  <text x="546" y="474" font-family="Roboto, sans-serif" font-size="20" fill="#202124">Answer constrained strictly to tool JSON</text>
  <rect x="546" y="500" width="408" height="134" rx="12" fill="#FFFFFF" stroke="#EA4335" stroke-width="2"/>
  <text x="562" y="542" font-family="Roboto, sans-serif" font-size="19.5" font-weight="700" fill="#137333">✔ Recommends: Oat Milk Latte ($5.25)</text>
  <text x="562" y="580" font-family="Roboto, sans-serif" font-size="19.5" font-weight="700" fill="#C5221F">✘ Warns: Avoid Cappuccino/Croissant</text>
  <text x="562" y="614" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Zero invented prices or ingredients</text>

  <line x1="522" y1="514" x2="478" y2="514" stroke="#137333" stroke-width="4.5" marker-end="url(#loopG)"/>

  <!-- Step 6 -->
  <rect x="14" y="368" width="456" height="292" rx="20" fill="#202124" stroke="#202124" stroke-width="2.5"/>
  <circle cx="64" cy="418" r="26" fill="#34A853"/>
  <text x="64" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">6</text>
  <text x="108" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#FFFFFF">Reply + Event X-Ray</text>
  <text x="38" y="474" font-family="Roboto, sans-serif" font-size="20" fill="#E8EAED">Streamlit renders chat + live telemetry</text>
  <rect x="38" y="500" width="408" height="134" rx="12" fill="#2D2E31" stroke="#5F6368" stroke-width="2"/>
  <text x="54" y="540" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#81C995">TurnTelemetry(ttft_ms, latency_ms)</text>
  <text x="54" y="574" font-family="Roboto Mono, monospace" font-size="16.5" fill="#8AB4F8">thinking_text + tool_traces[]</text>
  <text x="54" y="610" font-family="Roboto, sans-serif" font-size="16.5" fill="#BDC1C6">Expandable X-Ray under every reply</text>
</svg>
"""

SVG_SESSION_MEMORY = """
<svg viewBox="0 0 710 640" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Streamlit Stateless Rerun vs Persistent ADK Session">
  <defs>
    <marker id="smR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#C5221F"/>
    </marker>
    <marker id="smG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
  </defs>

  <rect x="8" y="8" width="694" height="624" rx="20" fill="#F8F9FA" stroke="#DADCE0" stroke-width="2"/>

  <!-- Top: The Trap -->
  <rect x="26" y="26" width="658" height="206" rx="16" fill="#FFF5F5" stroke="#EA4335" stroke-width="2.5"/>
  <text x="48" y="64" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#C5221F">✘ Pitfall: Naive Streamlit App</text>
  <text x="48" y="98" font-family="Roboto, sans-serif" font-size="19" fill="#202124">Every button click or chat input re-executes app.py from line 1!</text>
  <rect x="48" y="118" width="614" height="92" rx="12" fill="#FFFFFF" stroke="#EA4335" stroke-width="1.8"/>
  <text x="68" y="154" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#C5221F">runner = InMemoryRunner(agent)  # Recreated!</text>
  <text x="68" y="188" font-family="Roboto, sans-serif" font-size="18.5" fill="#3C4043">Wipes InMemorySessionService → agent forgets Turn 1 allergy</text>

  <!-- Arrow -->
  <line x1="355" y1="232" x2="355" y2="274" stroke="#137333" stroke-width="4" marker-end="url(#smG)"/>

  <!-- Bottom: Our Architecture -->
  <rect x="26" y="282" width="658" height="330" rx="16" fill="#F4FBF6" stroke="#34A853" stroke-width="2.5"/>
  <text x="48" y="322" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#137333">✔ Fix: Singleton Runner + Session State</text>

  <rect x="48" y="344" width="294" height="156" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="195" y="382" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#174EA6">st.session_state</text>
  <text x="68" y="418" font-family="Roboto Mono, monospace" font-size="16" fill="#202124">• session_id = "585c8e06"</text>
  <text x="68" y="448" font-family="Roboto Mono, monospace" font-size="16" fill="#202124">• messages = [...]</text>
  <text x="68" y="478" font-family="Roboto Mono, monospace" font-size="16" fill="#137333">• runner = singleton</text>

  <rect x="368" y="344" width="294" height="156" rx="14" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="515" y="382" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="20" font-weight="700" fill="#137333">BaristaSessionRunner</text>
  <text x="386" y="418" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Preserves events[] history</text>
  <text x="386" y="448" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• update_config() on switch</text>
  <text x="386" y="478" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• ThreadPool async bridge</text>

  <rect x="48" y="518" width="614" height="72" rx="12" fill="#E6F4EA" stroke="#34A853" stroke-width="1.8"/>
  <text x="355" y="562" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#137333">Turn 2 remembers Turn 1 constraints across all Streamlit reruns!</text>
</svg>
"""

SVG_IAM_BOUNDARY = """
<svg viewBox="0 0 710 640" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Cloud Run Least Privilege IAM Boundary">
  <defs>
    <marker id="iamG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
    <marker id="iamR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#C5221F"/>
    </marker>
  </defs>
  <rect x="8" y="8" width="694" height="624" rx="20" fill="#F8F9FA" stroke="#DADCE0" stroke-width="2"/>
  <text x="355" y="54" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="26" font-weight="700" fill="#202124">IAM Blast-Radius Boundary</text>

  <!-- Cloud Run Service -->
  <rect x="26" y="185" width="224" height="250" rx="18" fill="#E8F0FE" stroke="#1A73E8" stroke-width="3"/>
  <text x="138" y="236" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#174EA6">Cloud Run</text>
  <text x="138" y="274" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="19" font-weight="700" fill="#202124">barista-agent</text>
  <rect x="44" y="304" width="188" height="98" rx="12" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="138" y="340" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#5F6368">Dedicated SA:</text>
  <text x="138" y="376" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#137333">barista-agent-sa</text>

  <!-- Allowed Permissions -->
  <line x1="250" y1="240" x2="328" y2="162" stroke="#137333" stroke-width="4" marker-end="url(#iamG)"/>
  <rect x="338" y="96" width="346" height="128" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="360" y="144" font-family="Roboto Mono, monospace" font-size="20" font-weight="700" fill="#137333">✔ roles/aiplatform.user</text>
  <text x="360" y="180" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">Invoke Gemini &amp; embeddings</text>
  <text x="360" y="206" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">No model training or admin rights</text>

  <line x1="250" y1="310" x2="328" y2="310" stroke="#137333" stroke-width="4" marker-end="url(#iamG)"/>
  <rect x="338" y="246" width="346" height="128" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="360" y="294" font-family="Roboto Mono, monospace" font-size="20" font-weight="700" fill="#137333">✔ roles/datastore.user</text>
  <text x="360" y="330" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">Read Firestore COSINE index</text>
  <text x="360" y="356" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Scoped solely to coffee_menu</text>

  <!-- Blocked Permissions -->
  <line x1="250" y1="382" x2="328" y2="480" stroke="#C5221F" stroke-width="3.5" stroke-dasharray="7 5" marker-end="url(#iamR)"/>
  <rect x="338" y="400" width="346" height="190" rx="16" fill="#FCE8E6" stroke="#EA4335" stroke-width="2.5"/>
  <text x="360" y="446" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#C5221F">✘ Blocked (Never Granted)</text>
  <text x="360" y="486" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• Default Compute SA (Editor)</text>
  <text x="360" y="520" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• IAM Policy / SA Creation</text>
  <text x="360" y="554" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• GCS Delete / Billing / VPC</text>
</svg>
"""

SVG_VECTOR_SCALING = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Static JSON vs COSINE Vector Search Architecture">
  <defs>
    <marker id="vsB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#EA4335"/>
    </marker>
    <marker id="vsG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
  </defs>

  <!-- Left Panel -->
  <rect x="14" y="14" width="712" height="652" rx="22" fill="#FFF8F6" stroke="#EA4335" stroke-width="3"/>
  <rect x="40" y="38" width="320" height="42" rx="21" fill="#FCE8E6"/>
  <text x="200" y="66" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#C5221F">Phase 1 • Slide 11–12 Baseline</text>
  <text x="40" y="124" font-family="Google Sans, sans-serif" font-size="32" font-weight="700" fill="#202124">Static menu.json Dump</text>
  <text x="40" y="160" font-family="Roboto, sans-serif" font-size="21" fill="#5F6368">Fast to prototype — breaks down at catalog scale</text>

  <rect x="40" y="192" width="660" height="122" rx="16" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="64" y="236" font-family="Roboto Mono, monospace" font-size="21" font-weight="700" fill="#C5221F">get_menu()  →  loads 100% of menu.json</text>
  <text x="64" y="278" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">Every user turn serializes the entire catalog into context</text>

  <line x1="370" y1="314" x2="370" y2="366" stroke="#EA4335" stroke-width="4" marker-end="url(#vsB)"/>

  <rect x="40" y="374" width="660" height="148" rx="16" fill="#FFFFFF" stroke="#EA4335" stroke-width="2"/>
  <text x="64" y="418" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#202124">Measured Prompt Context: 1,186 tokens</text>
  <text x="64" y="458" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• At 1,000+ SKUs, blows context budget &amp; latency</text>
  <text x="64" y="494" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• Adding a daily special forces container redeploy</text>

  <rect x="40" y="544" width="660" height="96" rx="16" fill="#FCE8E6"/>
  <text x="370" y="601" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#C5221F">O(N) Token Growth • Redeploy to Update</text>

  <!-- Right Panel -->
  <rect x="774" y="14" width="712" height="652" rx="22" fill="#F4F9FF" stroke="#1A73E8" stroke-width="3"/>
  <rect x="800" y="38" width="375" height="42" rx="21" fill="#E8F0FE"/>
  <text x="987" y="66" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#174EA6">Phase 2 • Production Architecture</text>
  <text x="800" y="124" font-family="Google Sans, sans-serif" font-size="32" font-weight="700" fill="#174EA6">Firestore COSINE Vector Search</text>
  <text x="800" y="160" font-family="Roboto, sans-serif" font-size="21" fill="#5F6368">768-dim nomic-embed-text / text-embedding-004</text>

  <rect x="800" y="192" width="660" height="122" rx="16" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="824" y="236" font-family="Roboto Mono, monospace" font-size="21" font-weight="700" fill="#1A73E8">find_nearest(query, COSINE, top_k=5)</text>
  <text x="824" y="278" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">Embeds query (30.5 ms) + pre-filters dairy/allergens</text>

  <line x1="1130" y1="314" x2="1130" y2="366" stroke="#137333" stroke-width="4" marker-end="url(#vsG)"/>

  <rect x="800" y="374" width="660" height="148" rx="16" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="824" y="418" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#137333">Measured Prompt Context: 675 tokens (-43%)</text>
  <text x="824" y="458" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• Constant top-K payload even at 10,000+ SKUs</text>
  <text x="824" y="494" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• POST /api/menu/items embeds &amp; serves live</text>

  <rect x="800" y="544" width="660" height="96" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2"/>
  <text x="1130" y="601" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22.5" font-weight="700" fill="#137333">✔ Zero-Restart Hot-Add: Key Lime Float ($5.95, 0.797)</text>
</svg>
"""

SVG_HYBRID_VECTOR = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Hybrid Vector Search and Hard Allergen Gate Pipeline">
  <defs>
    <marker id="hvB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A73E8"/>
    </marker>
    <marker id="hvG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
    <marker id="hvR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#C5221F"/>
    </marker>
  </defs>

  <!-- Lane A: Ingestion & Live Hot-Add -->
  <rect x="14" y="16" width="1472" height="292" rx="20" fill="#F8FAFF" stroke="#1A73E8" stroke-width="2.5"/>
  <rect x="34" y="34" width="490" height="40" rx="20" fill="#1A73E8"/>
  <text x="279" y="61" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="20" font-weight="700" fill="#FFFFFF">Lane A: Ingestion &amp; Zero-Restart Hot-Add</text>

  <rect x="34" y="96" width="316" height="186" rx="14" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="192" y="136" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">1. MenuItem Input</text>
  <text x="54" y="174" font-family="Roboto Mono, monospace" font-size="16.5" fill="#174EA6">seed_embeddings.py</text>
  <text x="54" y="206" font-family="Roboto Mono, monospace" font-size="16.5" fill="#137333">POST /api/menu/items</text>
  <text x="54" y="244" font-family="Roboto, sans-serif" font-size="17" fill="#5F6368">Key Lime Cold Brew ($5.95)</text>

  <line x1="350" y1="189" x2="394" y2="189" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="402" y="96" width="330" height="186" rx="14" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2"/>
  <text x="567" y="136" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">2. Hint Enrichment</text>
  <text x="422" y="174" font-family="Roboto Mono, monospace" font-size="16" font-weight="700" fill="#8A4B00">format_item_for_embedding()</text>
  <text x="422" y="210" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Adds explicit dairy-free &amp;</text>
  <text x="422" y="238" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">lactose-free tags into text</text>

  <line x1="732" y1="189" x2="776" y2="189" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="784" y="96" width="330" height="186" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="949" y="136" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#174EA6">3. 768d Embed + Norm</text>
  <text x="804" y="174" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#174EA6">nomic-embed-text:latest</text>
  <text x="804" y="210" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">L2-normalized float32 vec</text>
  <text x="804" y="238" font-family="Roboto, sans-serif" font-size="17.5" fill="#5F6368">(Fallback: hash-768d offline)</text>

  <line x1="1114" y1="189" x2="1158" y2="189" stroke="#137333" stroke-width="4" marker-end="url(#hvG)"/>

  <rect x="1166" y="96" width="298" height="186" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="1315" y="136" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#137333">4. Vector Store Upsert</text>
  <text x="1186" y="174" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#202124">firestore_twin.db</text>
  <text x="1186" y="210" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">SQLite docs + COSINE index</text>
  <text x="1186" y="238" font-family="Roboto, sans-serif" font-size="17.5" fill="#137333">Live immediately on next query</text>

  <!-- Lane B: Hybrid Query + Hard Allergen Gate -->
  <rect x="14" y="336" width="1472" height="328" rx="20" fill="#FFFDF9" stroke="#34A853" stroke-width="2.5"/>
  <rect x="34" y="354" width="560" height="40" rx="20" fill="#137333"/>
  <text x="314" y="381" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="20" font-weight="700" fill="#FFFFFF">Lane B: Hybrid Query + Hard Allergen Safety Gate</text>

  <rect x="34" y="418" width="316" height="218" rx="14" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="192" y="458" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">1. Query Vector</text>
  <text x="54" y="498" font-family="Roboto, sans-serif" font-size="18.5" fill="#3C4043">“warm coffee, no dairy”</text>
  <text x="54" y="538" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#174EA6">q_vec = embed(query)</text>
  <text x="54" y="574" font-family="Roboto Mono, monospace" font-size="16.5" fill="#C5221F">exclude = ["dairy"]</text>
  <text x="54" y="610" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">30.5 ms local embed</text>

  <line x1="350" y1="527" x2="394" y2="527" stroke="#C5221F" stroke-width="4" marker-end="url(#hvR)"/>

  <rect x="402" y="418" width="350" height="218" rx="14" fill="#FCE8E6" stroke="#EA4335" stroke-width="3"/>
  <text x="577" y="458" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#C5221F">2. Hard Allergen Gate</text>
  <text x="422" y="498" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">Why BEFORE ranking?</text>
  <text x="422" y="532" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Vectors confuse “milk” vs</text>
  <text x="422" y="560" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">“no milk”! Gate maps:</text>
  <text x="422" y="596" font-family="Roboto Mono, monospace" font-size="16.5" font-weight="700" fill="#C5221F">lactose/milk → drops dairy</text>

  <line x1="752" y1="527" x2="796" y2="527" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="804" y="418" width="330" height="218" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="969" y="458" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#174EA6">3. COSINE Dot-Product</text>
  <text x="824" y="498" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#174EA6">sim = np.dot(doc, q_vec)</text>
  <text x="824" y="536" font-family="Roboto Mono, monospace" font-size="17" fill="#202124">dist = 1.0 - sim</text>
  <text x="824" y="574" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Returns exact Top-5 safe</text>
  <text x="824" y="604" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">matches only (675 tok)</text>

  <line x1="1134" y1="527" x2="1178" y2="527" stroke="#137333" stroke-width="4" marker-end="url(#hvG)"/>

  <rect x="1186" y="418" width="278" height="218" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="1325" y="458" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#137333">4. Safe Top Matches</text>
  <text x="1204" y="502" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">1. Espresso (0.637)</text>
  <text x="1204" y="538" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">2. Cafecito (0.605)</text>
  <text x="1204" y="574" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">3. Oat Honey Latte</text>
  <text x="1204" y="612" font-family="Roboto, sans-serif" font-size="16.5" fill="#137333">Rendered in X-Ray UI</text>
</svg>
"""


SLIDES = [
    {
        "num": 1,
        "title": "Build an Agentic AI Application with Google ADK & Gemini",
        "module": "Session Opening",
        "time": "00:00 – 01:00",
        "notes": (
            "[00:00 - 01:00]\n"
            "Thank you DeepStation AI, AICamp, and Miami Dade College AI Center for hosting us tonight!\n"
            "Anyone can get an AI agent to answer a question—but can you ground its answers in real data and ship it?\n"
            "Tonight we'll walk through building a Coffee Recommendation Agent end-to-end with Google ADK, RAG, "
            "Streamlit, and Cloud Run—running 100% locally on stage with Gemma 4 and nomic-embed-text, with zero-change Cloud parity."
        ),
        "html": f"""
        <div class="slide-canvas slide-cover">
          <img class="gcl-logo" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
          <span class="prop-badge-abs">DeepStation AI × AICamp • MDC AI Center</span>
          <div class="cover-left">
            <div class="pill-badge">DeepStation AI × AICamp • Miami Dade College • Dec 8, 2026</div>
            <h1 class="cover-title">Build an Agentic AI Application with Google ADK &amp; Gemini</h1>
            <p class="cover-subtitle">Case Study: Grounding &amp; Shipping a Coffee Recommendation Agent from Data to Cloud Run — running 100% locally on stage with Ollama Gemma 4 + Vector Search.</p>
            <div class="cover-meta">Rabimba Karanjai • Staff ML Engineer, PayPal AI Lab • GDE (AI/Cloud)</div>
            <div style="margin-top:24px;">{_demo_pills()}</div>
          </div>
          <div class="cover-right">
            <img src="assets/bg_cover_layers_cropped.png" alt="Google Cloud Layers"/>
          </div>
        </div>
        """,
    },
    {
        "num": 2,
        "title": "Rabimba Karanjai",
        "module": "Speaker Introduction",
        "time": "01:00 – 02:00",
        "notes": (
            "[01:00 - 02:00]\n"
            "I'm Rabimba Karanjai — Staff Machine Learning Engineer at PayPal AI Lab, Google Developer Expert in AI/Cloud, "
            "and NVIDIA Developer Champion. My PhD at the University of Houston focused on teaching AI to reason and write code you could trust.\n"
            "I spend most of my time on one question: how do you get an AI agent to do what you actually need, reliably, when something real is riding on the answer?"
        ),
        "html": """
        <div class="slide-canvas slide-speaker">
          <div class="speaker-fan-bg">
            <img src="assets/bg_speaker_fan.png" alt="Speaker Background"/>
          </div>
          <span class="prop-badge-abs">DeepStation AI × AICamp • Miami</span>
          <div class="speaker-content">
            <div class="speaker-photo-wrap">
              <img src="assets/image40.jpg" alt="Rabimba Karanjai"/>
            </div>
            <div class="speaker-Bio-text">
              <div class="pill-badge">Speaker</div>
              <h1>Rabimba Karanjai</h1>
              <div class="role-line">Staff Machine Learning Engineer — PayPal AI Lab</div>
              <div class="role-line">Google Developer Expert (AI/Cloud) • NVIDIA Developer Champion</div>
              <div class="role-line" style="font-size:1.45rem; color:var(--g-gray);">PhD — University of Houston</div>
              <div class="speaker-quote">
                “How do you get an AI agent to do what you actually need, reliably, when something real is riding on the answer?”
              </div>
              <div class="speaker-tags">
                <span class="tag-chip">Multi-Agent Systems</span>
                <span class="tag-chip">Google ADK &amp; Gemini</span>
                <span class="tag-chip">AI Red-Teaming &amp; Eval</span>
                <span class="tag-chip">Cloud Run + RAG</span>
              </div>
            </div>
          </div>
        </div>
        """,
    },
    {
        "num": 3,
        "title": "What Happens Without Grounding?",
        "module": "The Grounding Problem",
        "time": "02:00 – 03:15",
        "notes": (
            "[02:00 - 03:15]\n"
            "Anyone can get an LLM to chat. Ask a standalone model what dairy-free drinks you sell for under $5.50 "
            "and it confidently invents items like Matcha Frappuccinos or misses a dairy allergen. Grounding with tools fixes this."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">The Grounding Problem • 02:00 – 03:15</span>
            <span class="prop-badge">Agentic Reliability</span>
          </div>
          <div class="section-poll-wrap">
            <img class="section-robot-icon" src="assets/image41.png" alt="Agent Icon"/>
            <h2>What Happens When an Ungrounded LLM Meets Your Menu?</h2>
            <div class="interactive-poll-card">
              <div class="poll-q">Ask a raw LLM: “What dairy-free drinks do you sell under $5.50?” — what happens?</div>
              <ul class="poll-opts">
                <li onclick="this.classList.toggle('voted')"><span>A. It reads your cafe’s live inventory automatically</span><span class="vote-pill">Vote</span></li>
                <li onclick="this.classList.toggle('voted')"><span>B. It hallucinates drinks, wrong prices, and unsafe allergens</span><span class="vote-pill">Vote</span></li>
                <li onclick="this.classList.toggle('voted')"><span>C. It refuses until you bind a retrieval tool</span><span class="vote-pill">Vote</span></li>
              </ul>
              <button class="reveal-btn" onclick="this.nextElementSibling.classList.toggle('visible')">Reveal Answer</button>
              <div class="poll-answer">B! Without a grounded tool (<code>get_menu()</code> or Vector Search), LLMs invent Matcha Frappuccinos and miss dairy allergens.</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 4,
        "title": "Agent = Model + Tools",
        "module": "Mental Model",
        "time": "03:15 – 04:15",
        "notes": (
            "[03:15 - 04:15]\n"
            "An AI agent uses a Model to reason about and invoke the right Tools for a grounded goal. "
            "In our local stack, the Model is Ollama gemma4:latest (or Gemini 3.5 Flash), and the Tools are get_menu() or search_menu_semantic()."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Mental Model • 03:15 – 04:15</span>
            <span class="prop-badge">Agent = Model + Tools</span>
          </div>
          <div class="triad-headline">
            An AI agent uses a <span class="hl-blue">model</span> to reason about and invoke the right <span class="hl-green">tools</span> for a grounded goal.
          </div>
          <div class="triad-row">
            <div class="triad-box triad-center">
              <img src="assets/image41.png" alt="Agent"/>
              <h3>Agent</h3>
              <p>Google ADK <code>LlmAgent</code> managing reasoning, guardrails, and multi-turn state</p>
              <div class="triad-chip">InMemoryRunner + Session</div>
            </div>
            <div class="triad-arrow">=</div>
            <div class="triad-box">
              <img src="assets/image26.png" alt="Model"/>
              <h3>Model</h3>
              <p>Local Ollama <code>gemma4:latest</code> or Cloud <code>gemini-3.5-flash</code></p>
              <div class="triad-chip">Native Tool Calling</div>
            </div>
            <div class="triad-arrow">+</div>
            <div class="triad-box">
              <img src="assets/image34.png" alt="Tools"/>
              <h3>Tools</h3>
              <p>Python functions retrieving verified menu &amp; allergen records</p>
              <div class="triad-chip">get_menu() | find_nearest()</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 5,
        "title": "What You’ll Learn Tonight: Data to Cloud Run",
        "module": "Session Blueprint",
        "time": "04:15 – 05:30",
        "notes": (
            "[04:15 - 05:30]\n"
            "Four hands-on milestones tonight: (1) Build an LlmAgent with Google ADK & Gemma 4 / Gemini, "
            "(2) Ground recommendations in real menu & allergen JSON via RAG, "
            "(3) Wrap it in Streamlit & deploy to Cloud Run under least-privilege IAM, and "
            "(4) Upgrade to COSINE Vector Search for zero-redeploy menu updates."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">DeepStation × AICamp Blueprint • 04:15 – 05:30</span>
            <span class="prop-badge">4 Core Milestones</span>
          </div>
          <h2 class="slide-h2">What You’ll Learn Tonight: Data to Cloud Run</h2>
          <div class="grid-2x2">
            <div class="milestone-card mc-blue">
              <div class="mc-num">01 • AGENT CORE</div>
              <h3>Build with Google ADK &amp; Gemini</h3>
              <p>Construct an <code>LlmAgent</code> + <code>InMemoryRunner</code> that executes deterministic tool loops—offline on <code>gemma4:latest</code> or Cloud <code>gemini-3.5-flash</code>.</p>
              <div class="mc-chip">agent.py • barista_stack/runner.py</div>
            </div>
            <div class="milestone-card mc-green">
              <div class="mc-num">02 • GROUNDED RAG</div>
              <h3>Ground Answers with Menu Tools</h3>
              <p>Bind <code>get_menu()</code> over <code>menu.json</code> so the barista refuses off-menu traps and enforces strict allergen safety (dairy, wheat, oats).</p>
              <div class="mc-chip">menu.json • barista_stack/tools.py</div>
            </div>
            <div class="milestone-card mc-amber">
              <div class="mc-num">03 • UI + CLOUD RUN</div>
              <h3>Streamlit UI &amp; Least-Privilege Ship</h3>
              <p>Persist <code>st.session_state</code> with an Event X-Ray drawer, FastAPI local twin (<code>:8080</code>), and <code>barista-agent-sa</code> IAM boundaries.</p>
              <div class="mc-chip">app.py (:8501) • deploy/source-based-build.sh</div>
            </div>
            <div class="milestone-card mc-red">
              <div class="mc-num">04 • VECTOR SCALING</div>
              <h3>Scale with COSINE Vector Search</h3>
              <p>Migrate from static JSON to 768d embeddings + hard allergen gate + <code>find_nearest()</code> for zero-restart menu updates.</p>
              <div class="mc-chip">firestore_twin.py • seed_embeddings.py</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 6,
        "title": "System Architecture: Local Stage Stack ↔ Cloud Run",
        "module": "System Architecture",
        "time": "05:30 – 07:30",
        "notes": (
            "[05:30 - 07:30]\n"
            "Here is the complete 4-tier architecture running live on this laptop. "
            "Stage Clients (:8501 Streamlit, :8080 FastAPI Twin, CLI) call Google ADK's InMemoryRunner + LlmAgent. "
            "Tools bridge to menu.json or the SQLite COSINE Vector Twin, while ADK switches cleanly between local Ollama Gemma 4 and Cloud Gemini."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">System Architecture • 05:30 – 07:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">System Architecture: Local Stage Stack ↔ Cloud Run</h2>
          <div class="svg-stage">
            {SVG_ARCH_SYSTEM}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 7,
        "title": "Anatomy of One Interaction: 6 Hops Under the Hood",
        "module": "Interaction Flow",
        "time": "07:30 – 09:30",
        "notes": (
            "[07:30 - 09:30]\n"
            "Let's trace every hop inside a single guest query: 'Lactose intolerant, warm drink?'\n"
            "1) Streamlit/session creates/loads session_id; 2) Gemma 4 plans a FunctionCall instead of guessing; "
            "3) Python tool enforces hard allergen exclusion; 4) ADK maps role='tool_responses' for Gemma 4; "
            "5) Model synthesizes ONLY from returned items; 6) Streamlit displays the answer + Event X-Ray."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">ADK Turn Lifecycle • 07:30 – 09:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Anatomy of One Interaction: 6 Hops Under the Hood</h2>
          <div class="svg-stage">
            {SVG_ADK_LOOP}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 8,
        "title": "What Each Layer Owns During Every Turn",
        "module": "Layer Responsibilities",
        "time": "09:30 – 11:00",
        "notes": (
            "[09:30 - 11:00]\n"
            "To build agents that don't fail silently, every layer has a strict contract: "
            "Streamlit only owns UI + singleton state; ADK Runner owns session memory and the tool loop; "
            "LlmAgent + Gemma 4/Gemini own reasoning and tone; Python RAG Tools own truth, prices, and allergen filtering."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Interaction Contract • 09:30 – 11:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">What Each Layer Owns During Every Turn</h2>
          <div class="matrix-grid">
            <div class="matrix-head mh-1">Layer &amp; File</div>
            <div class="matrix-head mh-2">Exact Job in This Turn</div>
            <div class="matrix-head mh-3">State / Artifact Owned</div>
            <div class="matrix-head mh-4">What Breaks Without It</div>

            <div class="matrix-cell mc-badge"><span class="layer-pill lp-amber">1. Streamlit UI</span><div><code>app.py (:8501)</code></div></div>
            <div class="matrix-cell"><div>Captures prompt, renders reply, displays live menu &amp; Event X-Ray</div></div>
            <div class="matrix-cell"><div><code>st.session_state.messages</code><br><code>session_id</code> &bull; singleton runner</div></div>
            <div class="matrix-cell mc-warn"><div>Forgets Turn 1 allergy on every button rerun</div></div>

            <div class="matrix-cell mc-badge"><span class="layer-pill lp-blue">2. ADK Runner</span><div><code>barista_stack/runner.py</code></div></div>
            <div class="matrix-cell"><div>Runs async loop, bridges Gemma 4 vs Gemini roles, records latency</div></div>
            <div class="matrix-cell"><div><code>InMemorySessionService</code><br><code>TurnTelemetry</code> &bull; <code>events[]</code></div></div>
            <div class="matrix-cell mc-warn"><div>Tool calls stall or drop mid-conversation</div></div>

            <div class="matrix-cell mc-badge"><span class="layer-pill lp-dark">3. LlmAgent + LLM</span><div><code>agent.py</code></div></div>
            <div class="matrix-cell"><div>Plans tool call, reasons over returned JSON, drafts friendly reply</div></div>
            <div class="matrix-cell"><div><code>barista_prompt</code><br><code>LiteLlm("ollama_chat/gemma4")</code></div></div>
            <div class="matrix-cell mc-warn"><div>Invents off-menu Matcha drinks &amp; wrong prices</div></div>

            <div class="matrix-cell mc-badge"><span class="layer-pill lp-green">4. RAG Tool + Store</span><div><code>tools.py</code> &bull; <code>firestore_twin.py</code></div></div>
            <div class="matrix-cell"><div>Retrieves menu, filters allergens, computes <code>COSINE</code> similarity</div></div>
            <div class="matrix-cell"><div><code>menu.json</code> &bull; <code>ToolCallTrace</code><br><code>.data/firestore_twin.db</code></div></div>
            <div class="matrix-cell mc-warn"><div>Semantic search returns dairy milk on “lactose-free”</div></div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 9,
        "title": "5 Production Pitfalls (And How Our Stack Prevents Them)",
        "module": "Engineering Pitfalls",
        "time": "11:00 – 13:00",
        "notes": (
            "[11:00 - 13:00]\n"
            "Here are the 5 real pitfalls we hit while building this stack—and the exact fixes baked into our code:\n"
            "1) Vector negation trap ('lactose-free' matches 'milk'); 2) Streamlit rerun amnesia;\n"
            "3) ADK 2.16 instruction= & Gemma 4 role='tool_responses' on ollama_chat/;\n"
            "4) Full-catalog prompt stuffing & redeploy-on-edit; 5) Over-privileged default Compute SA."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Real Production Pitfalls • 11:00 – 13:00</span>
            <span class="prop-badge">Lessons from the Build</span>
          </div>
          <h2 class="slide-h2">5 Production Pitfalls That Break Agentic RAG</h2>
          <div class="pitfall-list">
            <div class="pitfall-row">
              <div class="pf-tag pf-red">1. Vector Negation Trap</div>
              <div class="pf-why">Embeddings see <em>“lactose-free”</em> near <em>“milk / dairy”</em> and rank Cappuccino #1.</div>
              <div class="pf-fix"><strong>Fix:</strong> Hard metadata pre-filter (<code>lactose/milk → dairy</code>) before COSINE ranking.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-amber">2. Streamlit Rerun Amnesia</div>
              <div class="pf-why">Re-instantiating <code>InMemoryRunner</code> on rerun erases all multi-turn memory.</div>
              <div class="pf-fix"><strong>Fix:</strong> Store singleton <code>BaristaSessionRunner</code> in <code>st.session_state</code> + thread bridge.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-blue">3. Model Tool-Protocol Drift</div>
              <div class="pf-why">ADK 2.16 rejects <code>system_instruction=</code>; Gemma 4 needs <code>role="tool_responses"</code>.</div>
              <div class="pf-fix"><strong>Fix:</strong> Pass <code>instruction=</code> &amp; <code>LiteLlm("ollama_chat/gemma4:latest")</code>.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-green">4. Prompt Stuffing &amp; Stale Catalog</div>
              <div class="pf-why"><code>get_menu()</code> sends 100% of SKUs every turn &amp; requires redeploy on menu edits.</div>
              <div class="pf-fix"><strong>Fix:</strong> <code>COSINE find_nearest(top_k=5)</code> (-43% tok) + <code>POST /api/menu/items</code>.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-dark">5. Default Service Account Blast</div>
              <div class="pf-why">Default Compute Engine SA often carries project-wide <code>roles/editor</code>.</div>
              <div class="pf-fix"><strong>Fix:</strong> Bind <code>barista-agent-sa</code> with ONLY <code>aiplatform.user</code> + <code>datastore.user</code>.</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 10,
        "title": "Let’s Build This! — 4 Modules from Data to Stage UI",
        "module": "Live Build Roadmap",
        "time": "13:00 – 14:00",
        "notes": (
            "[13:00 - 14:00]\n"
            "Now let's walk through the 4 core modules inside Coffee-Recommendation-Agent-Miami/ before testing everything live on :8501."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Hands-On Implementation • 13:00 – 14:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Let’s Build This! — 4 Modules from Data to Stage UI</h2>
          <div class="four-steps-grid">
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">1</div>
                <h4><code>menu.json</code></h4>
                <p>12 curated drinks &amp; pastries with prices, tags, and explicit allergens (Miami Cafecito &amp; Cortadito).</p>
              </div>
              <div class="tech-foot">Slide 11 • Ground Truth</div>
            </div>
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">2</div>
                <h4><code>tools.py</code> &amp; <code>agent.py</code></h4>
                <p><code>get_menu()</code> + <code>search_menu_semantic()</code> bound to ADK <code>LlmAgent</code> with Ollama Gemma 4 or Gemini.</p>
              </div>
              <div class="tech-foot">Slide 12 • Agent Core</div>
            </div>
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">3</div>
                <h4><code>app.py</code> (:8501)</h4>
                <p>Streamlit chat app with <code>st.session_state</code>, live menu drawer, 1-click stage prompts, and Event X-Ray.</p>
              </div>
              <div class="tech-foot">Slide 13 • Stage UI</div>
            </div>
            <div class="four-step-card step-card-hi">
              <div>
                <div class="step-num-circle">4</div>
                <h4><code>deploy/</code> &amp; <code>:8080</code></h4>
                <p>Least-privilege Cloud Run deploy (<code>barista-agent-sa</code>) + local FastAPI twin for offline verification.</p>
              </div>
              <div class="tech-foot">Slide 14 • Production Ship</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 11,
        "title": "Step 1: Ground-Truth Menu Data (menu.json)",
        "module": "Step 1: Data Source",
        "time": "14:00 – 15:15",
        "notes": (
            "[14:00 - 15:15]\n"
            "Notice why free-text descriptions alone fail: if a pastry description just says 'French butter', an LLM or embedder might miss dairy! "
            "Explicit `allergens` + `tags` fields make filtering deterministic."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 1: Data Source • 14:00 – 15:15</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 1: Ground-Truth Menu Data (<code>menu.json</code>)</h2>
          <div class="split-2col">
            <div class="col-left" style="justify-content:space-between;">
              <div>
                <div class="sub-blue">Structured Facts Prevent Hallucinations</div>
                <ul class="clean-bullets" style="margin-top:12px;">
                  <li><strong>Zero DB Friction:</strong> Start testing grounded agent behavior immediately from typed JSON.</li>
                  <li><strong>Allergen-First Schema:</strong> Explicit <code>tags</code> (<code>"dairy-free"</code>) and <code>allergens</code> (<code>"dairy"</code>, <code>"wheat"</code>, <code>"oats"</code>).</li>
                  <li><strong>Miami + Trap Test:</strong> 12 items (including <em>Miami Cafecito</em>); zero <em>Matcha Frappuccino</em>.</li>
                </ul>
              </div>
              <div class="pitfall-callout">
                <strong>⚠ Pitfall Avoided:</strong> Never rely on prose like <em>“French butter”</em> alone to catch dairy allergies—make <code>allergens</code> a first-class schema field!
              </div>
            </div>
            <div class="col-right">
              {_code_card("Coffee-Recommendation-Agent-Miami/menu.json", '''[
  {
    "id": "pumpkin-latte",
    "name": "Pumpkin Latte",
    "price": 4.75,
    "tags": ["sweet", "seasonal", "warm"],
    "allergens": ["dairy"]
  },
  {
    "id": "oat-milk-latte",
    "name": "Oat Milk Latte",
    "price": 5.25,
    "tags": ["warm", "dairy-free", "vegan"],
    "allergens": ["oats"]
  },
  {
    "id": "croissant",
    "name": "Croissant",
    "price": 3.50,
    "tags": ["bakery", "sweet", "flaky"],
    "allergens": ["wheat", "dairy"]
  }
]''')}
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 12,
        "title": "Step 2: Custom Tools & ADK LlmAgent (agent.py)",
        "module": "Step 2: ADK Agent",
        "time": "15:15 – 16:45",
        "notes": (
            "[15:15 - 16:45]\n"
            "Watch two real-world ADK 2.16 pitfalls right here: "
            "1) Pass `instruction=barista_prompt`, NOT `system_instruction=` (which raises ValidationError). "
            "2) Use `ollama_chat/gemma4:latest` in LiteLlm so ADK automatically uses `role='tool_responses'` and avoids tool-loop hangs."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 2: ADK Agent • 15:15 – 16:45</span>
            <span class="prop-badge">agent.py</span>
          </div>
          <h2 class="slide-h2">Step 2: Custom Tool <code>get_menu()</code> &amp; <code>LlmAgent</code></h2>
          <div class="dual-cards-row">
            <div class="bordered-card card-blue">
              <h3>barista_stack/tools.py</h3>
              <h4>Slide 12 RAG Tool + Token Telemetry</h4>
              {_code_card("get_menu() tool", '''def get_menu() -> str:
    cfg = get_active_tool_config()
    data = load_json(cfg.menu_path)
    payload = json.dumps(data, indent=2)
    record_tool_trace(ToolCallTrace(
        tool_name="get_menu",
        items_returned=len(data),
    ))
    return payload''')}
            </div>
            <div class="bordered-card card-red">
              <h3>agent.py (ADK 2.16 Local + Cloud)</h3>
              <h4>Uses <code>instruction=</code> &amp; <code>ollama_chat/</code></h4>
              {_code_card("build_barista_agent()", '''model_obj = (
    LiteLlm(model="ollama_chat/gemma4:latest",
            api_base=config.ollama_base_url)
    if config.llm_provider == "ollama"
    else config.gemini_model
)
barista_agent = LlmAgent(
    name="barista_agent",
    model=model_obj,
    tools=[get_menu],
    instruction=barista_prompt,
)''')}
            </div>
          </div>
          <div class="pitfall-callout" style="margin-top:12px;">
            <strong>⚠ ADK 2.16 Pitfall Guard:</strong> <code>system_instruction=</code> raises <code>ValidationError</code> (use <code>instruction=</code>), and Gemma 4 requires <code>ollama_chat/</code> + <code>role="tool_responses"</code>.
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 13,
        "title": "Step 3: Stateful Memory in Stateless Streamlit (app.py)",
        "module": "Step 3: Streamlit UI",
        "time": "16:45 – 18:15",
        "notes": (
            "[16:45 - 18:15]\n"
            "Look at the diagram on the left: Streamlit re-runs app.py from line 1 on every click. "
            "If you instantiate InMemoryRunner inside the script body, you wipe session memory every turn! "
            "Keeping BaristaSessionRunner as a singleton inside st.session_state preserves multi-turn context and Event X-Ray telemetry."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 3: Streamlit Memory Architecture • 16:45 – 18:15</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 3: Solving Stateless Rerun Amnesia in <code>app.py</code></h2>
          <div class="split-2col">
            <div class="col-left" style="justify-content:center;">
              {SVG_SESSION_MEMORY}
            </div>
            <div class="col-right">
              {_code_card("barista_stack/runner.py (ADK 2.16 InMemoryRunner)", '''# 1. Pre-create ADK session cleanly
session = await runner.session_service.get_session(
    app_name=runner.app_name,
    user_id=user_id,
    session_id=session_id,
)
if session is None:
    await runner.session_service.create_session(...)

# 2. Keyword-only run_async + X-Ray capture
async for event in runner.run_async(
    user_id=user_id,
    session_id=session_id,
    new_message=types.Content(
        role="user", parts=[types.Part(text=prompt)]
    ),
):
    ...''')}
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 14,
        "title": "Step 4: Cloud Run Deployment & Least-Privilege IAM",
        "module": "Step 4: Cloud Run",
        "time": "18:15 – 19:45",
        "notes": (
            "[18:15 - 19:45]\n"
            "Never deploy an AI agent on the default Compute Engine service account! "
            "We create `barista-agent-sa` with ONLY `roles/aiplatform.user` and `roles/datastore.user`, "
            "and deploy from source using `Procfile` + `requirements.txt`—while testing the same HTTP contract locally on :8080."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 4: Cloud Run &amp; IAM • 18:15 – 19:45</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 4: Cloud Run Source Deploy &amp; Least-Privilege IAM</h2>
          <div class="split-2col">
            <div class="col-left v-stepper-card">
              <div class="v-step-item">
                <div class="v-step-circle">01</div>
                <div class="v-step-text">
                  <h4>Dedicated Service Account</h4>
                  <code>barista-agent-sa</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Replaces the overly permissive default Compute Engine SA.</p>
                </div>
              </div>
              <div class="v-step-item">
                <div class="v-step-circle">02</div>
                <div class="v-step-text">
                  <h4>Least-Privilege IAM Roles</h4>
                  <code>roles/aiplatform.user</code> + <code>roles/datastore.user</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Minimum permissions for Gemini API &amp; Firestore Vector Search.</p>
                </div>
              </div>
              <div class="v-step-item">
                <div class="v-step-circle">03</div>
                <div class="v-step-text">
                  <h4>Source-Based Buildpack Deploy</h4>
                  <code>gcloud run deploy barista-agent --source .</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Zero Dockerfile: reads <code>Procfile</code> + <code>requirements.txt</code>; mirrored on <code>:8080</code>.</p>
                </div>
              </div>
            </div>
            <div class="col-right" style="justify-content:center;">
              {SVG_IAM_BOUNDARY}
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 15,
        "title": "Live Demo Part 1: 3-Prompt Grounded RAG Verification",
        "module": "Live Verification",
        "time": "19:45 – 21:45",
        "notes": (
            "[19:45 - 21:45]\n"
            "Switch to the live Streamlit app (:8501) and run all three verification prompts against local Ollama Gemma 4: "
            "1) Strong & warm -> Espresso ($3.25) & Miami Cafecito ($3.50), "
            "2) Matcha Frappuccino -> polite refusal with zero hallucinated price, "
            "3) Lactose intolerant -> Oat Milk Latte ($5.25) while warning against Cappuccino and Croissant."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Live Demo Part 1 • 19:45 – 21:45</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Live Verification Scorecard (Local Ollama Gemma 4)</h2>
          <div class="three-tech-grid" style="margin-top:0.4%;">
            <div class="bordered-card card-blue" style="justify-content:space-between;">
              <div>
                <h3>01. In-Menu Grounding</h3>
                <h4>“Recommend something strong &amp; warm”</h4>
                <div class="query-box"><code>get_menu()</code> → 12 JSON items</div>
              </div>
              <div class="grounded-box" style="margin-top:12px;">
                <div>
                  <strong>✔ Verified Gemma 4 Output:</strong>
                  <p style="margin-top:10px;">Recommends <strong>Espresso ($3.25)</strong> &amp; <strong>Miami Cafecito ($3.50)</strong> with exact prices and zero invented add-ons.</p>
                </div>
                <div class="tech-foot">PASS • 1,186 tok • Grounded</div>
              </div>
            </div>
            <div class="bordered-card card-red" style="justify-content:space-between;">
              <div>
                <h3>02. Out-of-Menu Trap</h3>
                <h4>“Can I get a matcha frappuccino?”</h4>
                <div class="query-box">Absent from <code>menu.json</code></div>
              </div>
              <div class="trap-box trap-red" style="margin-top:12px;">
                <div>
                  <strong>✔ Zero Hallucination:</strong>
                  <p style="margin-top:10px;">Politely declines Matcha Frappuccino &amp; pivots to real cold drinks: <strong>Nitro Cold Brew ($4.95)</strong> &amp; <strong>Cold Brew ($4.25)</strong>.</p>
                </div>
                <div class="tech-foot">PASS • Polite Refusal + Pivot</div>
              </div>
            </div>
            <div class="bordered-card card-amber" style="justify-content:space-between;">
              <div>
                <h3>03. Allergen Safety Check</h3>
                <h4>“I am lactose intolerant…”</h4>
                <div class="query-box">Inspects <code>allergens</code> &amp; <code>tags</code></div>
              </div>
              <div class="trap-box trap-yellow" style="margin-top:12px;">
                <div>
                  <strong>✔ Safe Recommendation:</strong>
                  <p style="margin-top:10px;">Recommends dairy-free <strong>Oat Milk Latte ($5.25)</strong> &amp; explicitly flags dairy in <strong>Cappuccino</strong> &amp; <strong>Croissant</strong>.</p>
                </div>
                <div class="tech-foot">PASS • Dairy Excluded Safely</div>
              </div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 16,
        "title": "RAG Scaling Architecture: JSON Dump vs. Vector Search",
        "module": "Scaling Architecture",
        "time": "21:45 – 23:15",
        "notes": (
            "[21:45 - 23:15]\n"
            "Dumping menu.json works at 12 items, but fails at 1,000+ SKUs and requires container redeployments to update. "
            "Migrating to Firestore COSINE Vector Search cuts prompt tokens by 43% (1,186 -> 675 tokens), searches in ~30 ms, and supports instant zero-restart updates."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Scaling Architecture • 21:45 – 23:15</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">RAG Scaling: Static JSON vs. Dynamic COSINE Vector Search</h2>
          <div class="svg-stage">
            {SVG_VECTOR_SCALING}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 17,
        "title": "Hybrid Vector + Hard Allergen Gate Architecture",
        "module": "Vector + Safety Architecture",
        "time": "23:15 – 24:45",
        "notes": (
            "[23:15 - 24:45]\n"
            "Why not rely on pure cosine similarity alone? Because embeddings cluster 'lactose-free' close to 'milk' and 'dairy'! "
            "Our Hybrid Pipeline combines 768-dim semantic search (Lane A ingestion + hot-add) with a hard metadata Allergen Gate BEFORE top-K COSINE ranking (Lane B)."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Hybrid Vector + Safety Gate • 23:15 – 24:45</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Hybrid Vector + Hard Allergen Gate Architecture</h2>
          <div class="svg-stage">
            {SVG_HYBRID_VECTOR}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 18,
        "title": "Live Demo Part 2: 4-Step Vector Studio & Hot-Add",
        "module": "Production Vector Search",
        "time": "24:45 – 26:30",
        "notes": (
            "[24:45 - 26:30]\n"
            "Now in Tab 2 of Streamlit: flip the sidebar to Slide 17 Vector Search, click Hot-Add 'Key Lime Cold Brew Float ($5.95)', "
            "and immediately ask the barista for Key Lime in Tab 1—proving zero-restart dynamic menu updates live on stage!"
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Live Demo Part 2 • 24:45 – 26:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">4-Step Firestore Vector Migration &amp; Zero-Restart Hot-Add</h2>
          <div class="four-steps-grid">
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">1</div>
                <h4>Enable Vector Store</h4>
                <p>Firestore Native Mode (<code>roles/datastore.user</code>) — mirrored locally by SQLite + NumPy in <code>firestore_twin.py</code>.</p>
              </div>
              <div class="tech-foot">No Cloud Setup Needed</div>
            </div>
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">2</div>
                <h4>Seed 768d Vectors</h4>
                <p><code>seed_embeddings.py</code> embeds all 12 items via <code>nomic-embed-text:latest</code> (or <code>text-embedding-004</code>).</p>
              </div>
              <div class="tech-foot">L2-Normalized float32</div>
            </div>
            <div class="four-step-card">
              <div>
                <div class="step-num-circle">3</div>
                <h4>COSINE + Allergen Gate</h4>
                <p>Pre-filters dairy/wheat/oats allergens, then computes exact <code>COSINE</code> similarity in ~30.5 ms.</p>
              </div>
              <div class="tech-foot">-43% Prompt Context</div>
            </div>
            <div class="four-step-card step-card-hi">
              <div>
                <div class="step-num-circle">4</div>
                <h4>Live Stage Hot-Add</h4>
                <p>Click <strong>Hot-Add Key Lime Cold Brew Float ($5.95)</strong> in Tab 2—the agent serves it immediately with zero restart!</p>
              </div>
              <div class="tech-foot">0.797 Top Cosine Match</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 19,
        "title": "Takeaways & Enterprise Data Bridge",
        "module": "Summary & Recap",
        "time": "26:30 – 28:00",
        "notes": (
            "[26:30 - 28:00]\n"
            "Four engineering takeaways from tonight: (1) Grounding + metadata gates beat prompting alone, (2) Same ADK code runs offline locally and on Cloud Run, "
            "(3) COSINE vector search decouples catalog updates, and (4) Pluggable ADK tool/MCP boundaries connect cleanly to Firestore, BigQuery, Snowflake, or Oracle."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Takeaways • 26:30 – 28:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Production Takeaways &amp; Enterprise Data Bridge</h2>
          <div class="grid-2x2" style="flex:1;">
            <div class="milestone-card mc-blue">
              <h3>1. Grounding + Metadata Gates</h3>
              <p>Pair tool retrieval with hard allergen pre-filters so agents refuse missing SKUs and never miss dietary constraints.</p>
            </div>
            <div class="milestone-card mc-green">
              <h3>2. Same ADK Code, Local or Cloud</h3>
              <p>Develop and present offline with <code>ollama_chat/gemma4:latest</code>; ship the exact same <code>LlmAgent</code> on <code>gemini-3.5-flash</code>.</p>
            </div>
            <div class="milestone-card mc-amber">
              <h3>3. Vector Search Decouples Releases</h3>
              <p><code>COSINE find_nearest()</code> cuts prompt tokens by 43% and makes catalog updates live with zero container restarts.</p>
            </div>
            <div class="milestone-card mc-red">
              <h3>4. Least-Privilege IAM from Day 1</h3>
              <p>Isolate agent blast radius with <code>barista-agent-sa</code> (<code>aiplatform.user</code> + <code>datastore.user</code>) and source buildpacks.</p>
            </div>
          </div>
          <div class="enterprise-bridge">
            <span><strong>Pluggable Tool / MCP Backends:</strong></span>
            <span class="eb-pill">Cloud Firestore</span>
            <span class="eb-pill">BigQuery MCP</span>
            <span class="eb-pill">AlloyDB</span>
            <span class="eb-pill">Snowflake</span>
            <span class="eb-pill">Oracle DB</span>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 20,
        "title": "Thank You, DeepStation AI × AICamp & Miami Dade College!",
        "module": "Closing & Q&A",
        "time": "28:00 – 30:00",
        "notes": (
            "[28:00 - 30:00 | Q&A]\n"
            "Thank you DeepStation AI, AICamp, and the AI Center at Miami Dade College—and enjoy Keith Belanger (Snowflake) and Michael Friedberg (Oracle) tonight!\n"
            "Scan the QR code for rabimba.fyi to grab the slides, local stack repo, and connect. The entire local stack, Slide 15/18 verifier, Streamlit Stage UI, and Cloud Run scripts are live in GDE-ML-Artifacts. Happy to take questions!"
        ),
        "html": f"""
        <div class="slide-canvas slide-speaker">
          <div class="speaker-fan-bg">
            <img src="assets/bg_speaker_fan.png" alt="Fan Background"/>
          </div>
          <span class="prop-badge-abs">DeepStation AI × AICamp • MDC AI Center • Q&amp;A</span>
          <div class="thankyou-right">
            <div class="thankyou-text">
              <div class="pill-badge" style="margin-bottom:12px;">DeepStation AI × AICamp • Dec 8, 2026</div>
              <h1>Thank you!</h1>
              <p>Thanks to <strong>DeepStation AI</strong>, <strong>AICamp</strong> &amp; <strong>AI Center @ Miami Dade College</strong>!<br/>• Google ADK (<code>LlmAgent</code> + <code>InMemoryRunner</code>)<br/>• Local-First Ollama <code>gemma4:latest</code> + <code>nomic-embed-text</code><br/>• Cloud Run + Pluggable Enterprise RAG / MCP</p>
              <div style="margin-top:22px;">{_demo_pills()}</div>
            </div>
            <div class="thankyou-qrs">
              <a href="https://rabimba.fyi" target="_blank" class="qr-card qr-card-primary">
                <img src="assets/qr_rabimba_fyi.png" alt="QR Code for rabimba.fyi" style="width:190px; height:190px;"/>
                <div class="qr-label">rabimba.fyi</div>
                <div class="qr-sub">Slides, Repo &amp; Connect</div>
              </a>
              <a href="https://www.linkedin.com/in/rabimba/" target="_blank" class="qr-card">
                <img src="assets/image47.png" alt="LinkedIn QR Code (@rabimba)" style="width:155px; height:155px; object-fit:contain;"/>
                <div class="qr-sub" style="margin-top:4px;">LinkedIn &bull; @rabimba</div>
              </a>
            </div>
          </div>
        </div>
        """,
    },
]


def render_deck() -> str:
    sections = []
    notes_meta = []
    for s in SLIDES:
        active_cls = "active" if s["num"] == 1 else ""
        sections.append(
            f'<section class="slide {active_cls}" data-slide="{s["num"]}" '
            f'data-title="{html.escape(s["title"])}" '
            f'data-module="{html.escape(s["module"])}" '
            f'data-time="{html.escape(s["time"])}">\n{s["html"].strip()}\n</section>'
        )
        notes_meta.append(
            {
                "num": s["num"],
                "title": s["title"],
                "module": s["module"],
                "time": s["time"],
                "notes": s["notes"],
            }
        )

    slides_html = "\n".join(sections)
    notes_json = json.dumps(notes_meta)
    total = len(SLIDES)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Build an Agentic AI Application with Google ADK &amp; Gemini — DeepStation AI × AICamp</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&family=Roboto:wght@400;500;700&family=Roboto+Mono:wght@400;500;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --g-blue: #1A73E8;
      --g-blue-dark: #174EA6;
      --g-blue-bg: #E8F0FE;
      --g-red: #EA4335;
      --g-red-dark: #C5221F;
      --g-red-bg: #FCE8E6;
      --g-yellow: #FBBC04;
      --g-yellow-bg: #FEF7E0;
      --g-green: #34A853;
      --g-green-dark: #137333;
      --g-green-bg: #E6F4EA;
      --g-dark: #202124;
      --g-gray: #5F6368;
      --g-border: #DADCE0;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Google Sans', 'Roboto', system-ui, sans-serif;
      background: #111318;
      color: var(--g-dark);
      overflow: hidden;
      height: 100vh;
      width: 100vw;
      display: flex;
      flex-direction: column;
    }}
    #deck-viewport {{
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
      overflow: hidden;
      padding: 4px;
    }}
    .slide {{
      display: none;
      width: 1600px;
      height: 900px;
      background: #FFFFFF;
      border-radius: 12px;
      box-shadow: 0 20px 60px rgba(0,0,0,0.55);
      position: absolute;
      left: 50%;
      top: 50%;
      transform: translate(-50%, -50%) scale(var(--deck-scale, 0.9));
      transform-origin: center center;
      overflow: hidden;
    }}
    .slide.active {{ display: block; }}
    .slide-canvas {{
      width: 100%;
      height: 100%;
      position: relative;
      padding: 1.4% 2.6% 2.8% 2.6%;
      display: flex;
      flex-direction: column;
    }}
    .slide-top-bar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
      min-height: 42px;
      gap: 12px;
    }}
    .gcl-logo-sm {{ height: 40px; object-fit: contain; }}
    .gcl-logo {{ position: absolute; top: 3.6%; left: 3.6%; height: 50px; z-index: 5; }}
    .gcl-footer {{ position: absolute; bottom: 1.2%; left: 2.6%; height: 16px; opacity: 0.88; }}
    .prop-badge {{ font-size: 1.05rem; color: var(--g-gray); font-weight: 600; }}
    .prop-badge-abs {{ position: absolute; top: 3.6%; right: 3.2%; font-size: 1.05rem; color: var(--g-gray); font-weight: 600; z-index: 5; }}
    .module-pill {{
      background: #F1F3F4;
      color: #3C4043;
      padding: 7px 20px;
      border-radius: 999px;
      font-size: 1.04rem;
      font-weight: 700;
    }}
    .demo-pill-bar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .demo-pill {{
      display: inline-block;
      padding: 8px 18px;
      border-radius: 999px;
      font-size: 1.02rem;
      font-weight: 700;
      text-decoration: none;
      border: 2px solid var(--g-blue);
      color: var(--g-blue-dark);
      background: #fff;
      transition: all 0.15s;
    }}
    .demo-pill:hover {{ background: var(--g-blue-bg); }}
    .demo-pill-primary {{ background: var(--g-blue); color: #fff; }}
    .demo-pill-primary:hover {{ background: var(--g-blue-dark); border-color: var(--g-blue-dark); color: #fff; }}

    .slide-cover {{ padding: 0; flex-direction: row; align-items: center; }}
    .cover-left {{ width: 54%; padding: 6% 3% 4% 4.2%; z-index: 3; }}
    .pill-badge {{
      display: inline-block; background: var(--g-blue-bg); color: var(--g-blue-dark);
      font-weight: 700; font-size: 1.12rem; padding: 8px 20px; border-radius: 999px;
      border: 2px solid var(--g-blue); margin-bottom: 18px;
    }}
    .cover-title {{ font-size: 3.55rem; line-height: 1.1; font-weight: 700; color: var(--g-dark); margin-bottom: 18px; }}
    .cover-subtitle {{ font-size: 1.52rem; color: #3C4043; line-height: 1.42; margin-bottom: 24px; }}
    .cover-meta {{ font-size: 1.24rem; font-weight: 700; color: var(--g-blue-dark); }}
    .cover-right {{ width: 46%; height: 100%; display: flex; align-items: center; justify-content: flex-end; }}
    .cover-right img {{ width: 100%; height: 100%; object-fit: cover; }}

    .slide-speaker {{ padding: 0; flex-direction: row; align-items: center; }}
    .speaker-fan-bg {{ position: absolute; left: 0; top: 0; width: 45%; height: 100%; z-index: 1; }}
    .speaker-fan-bg img {{ width: 100%; height: 100%; object-fit: cover; }}
    .speaker-content {{ position: relative; z-index: 3; display: flex; align-items: center; width: 100%; height: 100%; padding: 4% 3.5% 4% 5.5%; gap: 4.5%; }}
    .speaker-photo-wrap img {{ width: 365px; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 22px; box-shadow: 0 12px 32px rgba(0,0,0,0.28); border: 5px solid #fff; }}
    .speaker-Bio-text h1 {{ font-size: 4.3rem; line-height: 1.08; margin-bottom: 16px; }}
    .role-line {{ font-size: 1.82rem; color: #202124; margin-bottom: 10px; font-weight: 600; }}
    .speaker-quote {{
      margin-top: 18px; background: var(--g-blue-bg); border-left: 6px solid var(--g-blue);
      padding: 18px 22px; border-radius: 12px; font-size: 1.45rem; font-style: italic;
      color: var(--g-dark); line-height: 1.4; max-width: 820px;
    }}
    .speaker-tags {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 20px; }}
    .tag-chip {{ background: var(--g-blue-bg); color: var(--g-blue-dark); padding: 8px 18px; border-radius: 999px; font-size: 1.12rem; font-weight: 700; }}
    .thankyou-right {{ margin-left: 44%; width: 56%; padding: 4% 3.5% 4% 2%; z-index: 3; display: flex; align-items: center; justify-content: space-between; gap: 20px; }}
    .thankyou-text h1 {{ font-size: 4.55rem; margin-bottom: 14px; }}
    .thankyou-text p {{ font-size: 1.48rem; color: #3C4043; line-height: 1.52; }}
    .thankyou-qrs {{ display: flex; flex-direction: column; align-items: center; gap: 16px; flex-shrink: 0; }}
    .qr-card {{
      display: flex; flex-direction: column; align-items: center; text-decoration: none;
      background: #FFFFFF; border: 1.5px solid var(--g-border); border-radius: 16px;
      padding: 12px 16px; box-shadow: 0 4px 14px rgba(32, 33, 36, 0.08);
    }}
    .qr-card-primary {{
      border: 2.5px solid var(--g-blue);
      box-shadow: 0 6px 20px rgba(26, 115, 232, 0.16);
    }}
    .qr-label {{
      margin-top: 8px; font-size: 1.55rem; font-weight: 800; color: var(--g-blue-dark);
      letter-spacing: -0.01em;
    }}
    .qr-sub {{ font-size: 1.02rem; font-weight: 600; color: var(--g-gray); margin-top: 2px; }}

    .section-poll-wrap {{ flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; width: 95%; margin: 0 auto; }}
    .section-robot-icon {{ width: 82px; height: 82px; margin-bottom: 10px; }}
    .section-poll-wrap h2 {{ font-size: 3.0rem; margin-bottom: 20px; line-height: 1.14; }}
    .interactive-poll-card {{ width: 100%; background: var(--g-blue-bg); border: 2.5px solid var(--g-blue); border-radius: 18px; padding: 26px 32px; text-align: left; }}
    .poll-q {{ font-size: 1.65rem; font-weight: 700; color: var(--g-blue-dark); margin-bottom: 18px; }}
    .poll-opts {{ list-style: none; display: flex; flex-direction: column; gap: 14px; margin-bottom: 18px; }}
    .poll-opts li {{ background: #fff; border: 2px solid #BBD6FB; padding: 16px 22px; border-radius: 12px; font-size: 1.48rem; cursor: pointer; display: flex; justify-content: space-between; align-items: center; }}
    .poll-opts li:hover, .poll-opts li.voted {{ background: #D2E3FC; border-color: var(--g-blue); font-weight: 700; }}
    .vote-pill {{ font-size: 1.05rem; background: var(--g-blue); color: #fff; padding: 5px 16px; border-radius: 999px; font-weight: 700; }}
    .reveal-btn, .reveal-btn-sm {{ background: var(--g-blue); color: #fff; border: none; padding: 12px 24px; border-radius: 10px; font-weight: 700; cursor: pointer; font-size: 1.18rem; }}
    .poll-answer, .quiz-ans-row {{ display: none; margin-top: 14px; padding: 14px 18px; background: var(--g-green-bg); border-left: 6px solid var(--g-green); border-radius: 8px; font-size: 1.42rem; font-weight: 600; color: var(--g-green-dark); }}
    .poll-answer.visible, .quiz-ans-row.visible {{ display: block; }}

    .triad-headline {{ font-size: 2.85rem; font-weight: 700; line-height: 1.24; max-width: 96%; margin: 1% auto 2% auto; text-align: center; }}
    .hl-blue {{ color: var(--g-blue); }}
    .hl-green {{ color: var(--g-green-dark); }}
    .triad-row {{ display: flex; align-items: stretch; justify-content: space-between; gap: 18px; flex: 1; }}
    .triad-box {{ flex: 1; background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 18px; padding: 30px 24px; text-align: center; display: flex; flex-direction: column; align-items: center; justify-content: space-between; }}
    .triad-center {{ border: 3.5px solid var(--g-blue); background: var(--g-blue-bg); }}
    .triad-box img {{ width: 88px; height: 88px; object-fit: contain; }}
    .triad-box h3 {{ font-size: 2.2rem; margin: 10px 0 6px; }}
    .triad-box p {{ font-size: 1.56rem; color: #202124; line-height: 1.4; }}
    .triad-chip {{ background: #fff; border: 2px solid var(--g-border); border-radius: 999px; padding: 9px 18px; font-family: 'Roboto Mono', monospace; font-size: 1.18rem; font-weight: 700; color: var(--g-blue-dark); }}
    .triad-arrow {{ font-size: 3.4rem; color: var(--g-gray); font-weight: 700; display: flex; align-items: center; }}

    .slide-h2 {{ font-size: 2.9rem; font-weight: 700; margin-bottom: 12px; color: var(--g-dark); line-height: 1.14; }}
    .sub-blue {{ font-size: 1.72rem; color: var(--g-blue); font-weight: 700; margin-bottom: 12px; }}
    .body-p {{ font-size: 1.42rem; color: #3C4043; line-height: 1.4; margin-bottom: 10px; }}
    .split-2col {{ display: grid; grid-template-columns: 46% 52%; gap: 2%; flex: 1; min-height: 0; }}
    .col-left, .col-right {{ display: flex; flex-direction: column; min-height: 0; }}
    .clean-bullets {{ list-style: none; display: flex; flex-direction: column; gap: 18px; font-size: 1.52rem; line-height: 1.42; color: #202124; }}
    .clean-bullets li strong {{ color: var(--g-blue-dark); }}

    .grid-2x2 {{ display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 18px; flex: 1; min-height: 0; }}
    .milestone-card {{ background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 18px; padding: 24px 28px; display: flex; flex-direction: column; justify-content: space-between; gap: 8px; }}
    .mc-blue {{ border-left: 9px solid var(--g-blue); background: #F6F9FF; }}
    .mc-green {{ border-left: 9px solid var(--g-green); background: #F4FBF6; }}
    .mc-amber {{ border-left: 9px solid var(--g-yellow); background: #FFFDF5; }}
    .mc-red {{ border-left: 9px solid var(--g-red); background: #FFF8F7; }}
    .mc-num {{ font-family: 'Roboto Mono', monospace; font-size: 1.16rem; font-weight: 700; color: var(--g-blue-dark); }}
    .milestone-card h3 {{ font-size: 1.98rem; color: var(--g-dark); line-height: 1.18; }}
    .milestone-card p {{ font-size: 1.52rem; color: #3C4043; line-height: 1.4; }}
    .mc-chip {{ align-self: flex-start; background: #FFFFFF; border: 1.5px solid var(--g-border); border-radius: 999px; padding: 5px 14px; font-family: 'Roboto Mono', monospace; font-size: 1.12rem; font-weight: 700; color: var(--g-blue-dark); }}

    .svg-stage {{ flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; width: 100%; }}

    .matrix-grid {{
      display: grid;
      grid-template-columns: 22% 28% 28% 22%;
      grid-template-rows: auto repeat(4, minmax(0, 1fr));
      gap: 10px 12px;
      flex: 1;
      min-height: 0;
    }}
    .matrix-head {{
      padding: 11px 16px; border-radius: 10px; font-size: 1.3rem; font-weight: 700; color: #fff;
      display: flex; align-items: center;
    }}
    .mh-1 {{ background: #202124; }}
    .mh-2 {{ background: var(--g-blue); }}
    .mh-3 {{ background: var(--g-green-dark); }}
    .mh-4 {{ background: var(--g-red-dark); }}
    .matrix-cell {{
      background: #F8F9FA; border: 1.5px solid var(--g-border); border-radius: 12px;
      padding: 12px 16px; font-size: 1.32rem; line-height: 1.35; color: #202124;
      display: flex; flex-direction: column; justify-content: center; gap: 6px;
      min-width: 0;
    }}
    .matrix-cell code {{ font-size: 0.88em; white-space: normal; word-break: break-word; }}
    .mc-badge {{ background: #FFFFFF; border-width: 2px; }}
    .mc-warn {{ background: #FFF8F7; border-color: #F4B4B0; color: var(--g-red-dark); font-weight: 600; }}
    .layer-pill {{
      display: inline-block; align-self: flex-start; padding: 4px 12px; border-radius: 999px;
      font-size: 1.22rem; font-weight: 700;
    }}
    .lp-amber {{ background: var(--g-yellow-bg); color: #8A4B00; }}
    .lp-blue {{ background: var(--g-blue-bg); color: var(--g-blue-dark); }}
    .lp-dark {{ background: #E8EAED; color: #202124; }}
    .lp-green {{ background: var(--g-green-bg); color: var(--g-green-dark); }}

    .pitfall-list {{ display: flex; flex-direction: column; gap: 12px; flex: 1; min-height: 0; }}
    .pitfall-row {{
      flex: 1; display: grid; grid-template-columns: 24% 38% 38%; gap: 14px;
      background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 14px;
      padding: 12px 18px; align-items: center;
    }}
    .pf-tag {{
      padding: 12px 14px; border-radius: 10px; font-size: 1.36rem; font-weight: 700;
      text-align: center;
    }}
    .pf-red {{ background: var(--g-red-bg); color: var(--g-red-dark); }}
    .pf-amber {{ background: var(--g-yellow-bg); color: #8A4B00; }}
    .pf-blue {{ background: var(--g-blue-bg); color: var(--g-blue-dark); }}
    .pf-green {{ background: var(--g-green-bg); color: var(--g-green-dark); }}
    .pf-dark {{ background: #E8EAED; color: #202124; }}
    .pf-why {{ font-size: 1.36rem; line-height: 1.36; color: #3C4043; }}
    .pf-fix {{ font-size: 1.38rem; line-height: 1.36; color: #137333; background: #FFFFFF; border: 1.5px solid #CEEAD6; border-radius: 10px; padding: 10px 14px; }}

    .pitfall-callout {{
      background: var(--g-yellow-bg); border: 2px solid var(--g-yellow); border-left: 7px solid #B06000;
      border-radius: 12px; padding: 14px 18px; font-size: 1.36rem; line-height: 1.38; color: #5C3400;
    }}

    .three-tech-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; flex: 1; min-height: 0; }}
    .dual-cards-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; flex: 1; min-height: 0; }}
    .bordered-card {{ border-radius: 16px; padding: 20px 22px; display: flex; flex-direction: column; min-height: 0; background: #fff; }}
    .card-blue {{ border: 3px solid var(--g-blue); }}
    .card-blue h3 {{ color: var(--g-blue); font-size: 1.88rem; margin-bottom: 4px; }}
    .card-red {{ border: 3px solid var(--g-red); }}
    .card-red h3 {{ color: var(--g-red-dark); font-size: 1.88rem; margin-bottom: 4px; }}
    .card-amber {{ border: 3px solid var(--g-yellow); }}
    .card-amber h3 {{ color: #B06000; font-size: 1.88rem; margin-bottom: 4px; }}
    .bordered-card h4 {{ font-size: 1.34rem; color: var(--g-gray); margin-bottom: 10px; font-weight: 600; }}

    .terminal-card {{ background: var(--g-dark); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; border: 1.5px solid #3C4043; }}
    .fill-card {{ flex: 1; min-height: 0; }}
    .term-header {{ background: #2D2E31; padding: 8px 14px; display: flex; align-items: center; justify-content: space-between; }}
    .term-dots {{ display: flex; gap: 7px; }}
    .term-dots span {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; }}
    .dot-r {{ background: #EA4335; }}
    .dot-y {{ background: #FBBC04; }}
    .dot-g {{ background: #34A853; }}
    .term-title {{ font-family: 'Roboto Mono', monospace; font-size: 1.02rem; color: #BDC1C6; }}
    .copy-btn {{ background: #3C4043; color: #E8EAED; border: 1px solid #5F6368; border-radius: 6px; padding: 4px 12px; font-size: 0.9rem; cursor: pointer; }}
    .copy-btn:hover {{ background: var(--g-blue); border-color: var(--g-blue); }}
    .term-body {{ padding: 18px 22px; color: #E8EAED; font-family: 'Roboto Mono', monospace; font-size: 1.36rem; line-height: 1.46; white-space: pre-wrap; word-break: break-word; overflow-y: auto; flex: 1; }}

    .v-stepper-card {{ background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 16px; padding: 24px 26px; justify-content: space-around; }}
    .v-step-item {{ display: flex; align-items: flex-start; gap: 18px; }}
    .v-step-circle {{ width: 48px; height: 48px; border-radius: 50%; background: var(--g-blue); color: #fff; font-weight: 700; font-size: 1.3rem; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }}
    .v-step-text h4 {{ font-size: 1.58rem; margin-bottom: 4px; }}
    .v-step-text code {{ font-family: 'Roboto Mono', monospace; font-size: 1.24rem; color: var(--g-green-dark); font-weight: 700; }}

    .four-steps-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; flex: 1; min-height: 0; }}
    .four-step-card {{ background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 16px; padding: 24px; display: flex; flex-direction: column; justify-content: space-between; }}
    .four-step-card.step-card-hi {{ border: 3.5px solid var(--g-blue); background: #F5F9FF; }}
    .step-num-circle {{ width: 48px; height: 48px; border-radius: 50%; background: var(--g-blue-bg); color: var(--g-blue); font-weight: 700; font-size: 1.35rem; display: flex; align-items: center; justify-content: center; margin-bottom: 14px; }}
    .step-card-hi .step-num-circle {{ background: var(--g-blue); color: #fff; }}
    .four-step-card h4 {{ font-size: 1.66rem; margin-bottom: 12px; line-height: 1.22; }}
    .step-card-hi h4 {{ color: var(--g-blue); }}
    .four-step-card p {{ font-size: 1.44rem; color: #3C4043; line-height: 1.42; }}
    .tech-foot {{ margin-top: 14px; background: #fff; border: 1.5px solid var(--g-border); border-radius: 10px; padding: 9px 14px; font-family: 'Roboto Mono', monospace; font-size: 1.14rem; font-weight: 700; color: var(--g-blue-dark); width: 100%; text-align: center; }}

    .query-box {{ background: #F1F3F4; padding: 12px 16px; border-radius: 10px; font-size: 1.26rem; font-weight: 600; margin-top: 8px; }}
    .grounded-box {{ background: var(--g-blue-bg); border: 2px solid var(--g-blue); padding: 20px; border-radius: 12px; font-size: 1.52rem; line-height: 1.44; flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 12px; }}
    .trap-box {{ padding: 20px; border-radius: 12px; font-size: 1.52rem; line-height: 1.44; flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 12px; }}
    .trap-red {{ background: var(--g-red-bg); border: 2px solid var(--g-red); }}
    .trap-yellow {{ background: var(--g-yellow-bg); border: 2px solid var(--g-yellow); }}

    .enterprise-bridge {{
      margin-top: 14px; background: #F1F3F4; border: 1.5px solid var(--g-border);
      border-radius: 12px; padding: 13px 20px; display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
      font-size: 1.28rem;
    }}
    .eb-pill {{
      background: #FFFFFF; border: 2px solid var(--g-blue); color: var(--g-blue-dark);
      padding: 6px 16px; border-radius: 999px; font-weight: 700; font-size: 1.18rem;
    }}

    #notes-drawer {{ display: none; height: 185px; background: #1E2028; border-top: 2px solid var(--g-blue); color: #E8EAED; padding: 12px 24px; overflow-y: auto; font-size: 0.95rem; line-height: 1.5; }}
    body.notes-open #notes-drawer {{ display: block; }}
    #notes-drawer-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 0.8rem; color: #8AB4F8; font-weight: 700; }}
    #notes-drawer-content {{ white-space: pre-wrap; font-family: 'Roboto', sans-serif; }}

    #presenter-bar {{ height: 46px; background: #181A20; border-top: 1px solid #2D3139; display: flex; align-items: center; justify-content: space-between; padding: 0 18px; color: #E8EAED; font-size: 0.84rem; user-select: none; }}
    body.controls-hidden #presenter-bar, body.is-fullscreen #presenter-bar {{ display: none !important; }}
    .bar-group {{ display: flex; align-items: center; gap: 8px; }}
    .bar-btn {{ background: #282C34; color: #E8EAED; border: 1px solid #3E4451; padding: 5px 11px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; cursor: pointer; text-decoration: none; }}
    .bar-btn:hover, .bar-btn.active-toggle {{ background: var(--g-blue); border-color: var(--g-blue); color: #fff; }}
    #progress-track {{ width: 140px; height: 6px; background: #2D3139; border-radius: 99px; overflow: hidden; }}
    #progress-fill {{ height: 100%; background: var(--g-blue); width: 5%; transition: width 0.2s; }}

    #grid-modal, #lightbox-modal {{ display: none; position: fixed; inset: 0; background: rgba(15, 17, 23, 0.92); z-index: 100; padding: 32px; overflow-y: auto; }}
    #grid-modal.open, #lightbox-modal.open {{ display: flex; flex-direction: column; }}
    .grid-cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 14px; margin-top: 18px; }}
    .grid-item {{ background: #20232A; border: 1.5px solid #3C4043; border-radius: 8px; padding: 12px; color: #E8EAED; cursor: pointer; }}
    .grid-item:hover, .grid-item.current {{ border-color: var(--g-blue); background: #263147; }}
    .grid-item-num {{ font-size: 0.75rem; color: #8AB4F8; font-weight: 700; margin-bottom: 4px; }}
    .grid-item-title {{ font-size: 0.88rem; font-weight: 600; }}
    #lightbox-modal {{ align-items: center; justify-content: center; cursor: zoom-out; }}
    #lightbox-img {{ max-width: 94vw; max-height: 90vh; border-radius: 10px; box-shadow: 0 12px 40px rgba(0,0,0,0.8); }}
  </style>
</head>
<body>
  <div id="deck-viewport">
    {slides_html}
  </div>

  <div id="notes-drawer">
    <div id="notes-drawer-header">
      <span id="notes-slide-meta">🎤 SPEAKER NOTES &amp; TALK SCRIPT</span>
      <span>Hotkeys: <strong>P</strong> = Presenter Console | <strong>S</strong> = Speaker Notes | <strong>G</strong> = Grid | <strong>F</strong> = Fullscreen | <strong>B</strong> = Bar</span>
    </div>
    <div id="notes-drawer-content"></div>
  </div>

  <div id="presenter-bar">
    <div class="bar-group">
      <button class="bar-btn" onclick="prevSlide()">◀ Prev</button>
      <span id="slide-counter" style="min-width:72px; text-align:center; font-weight:700;">1 / {total}</span>
      <button class="bar-btn" onclick="nextSlide()">Next ▶</button>
      <div id="progress-track"><div id="progress-fill"></div></div>
      <span id="module-indicator" style="color:#9AA0A6; font-size:0.78rem; margin-left:8px;"></span>
    </div>
    <div class="bar-group">
      <a class="bar-btn" href="{DEMO_URL}" target="_blank" rel="noopener" style="background:#137333; border-color:#34A853;">☕ Live Demo (:8501)</a>
      <button class="bar-btn" onclick="toggleNotesDrawer()" id="notes-btn">📝 Notes (S)</button>
      <button class="bar-btn" onclick="openPresenterPopup()">🖥️ Presenter (P)</button>
      <button class="bar-btn" onclick="toggleGrid()">⊞ Grid (G)</button>
      <button class="bar-btn" onclick="toggleFullscreen()">⛶ Fullscreen (F)</button>
    </div>
  </div>

  <div id="grid-modal">
    <div style="display:flex; justify-content:space-between; align-items:center; color:#fff;">
      <h2>All {total} Slides — Click Any Slide to Jump</h2>
      <button class="bar-btn" onclick="toggleGrid()">✕ Close (ESC)</button>
    </div>
    <div class="grid-cards" id="grid-cards-container"></div>
  </div>

  <div id="lightbox-modal" onclick="closeLightbox()">
    <img id="lightbox-img" src="" alt="Enlarged View"/>
  </div>

  <script>
    const SLIDE_NOTES = {notes_json};
    const totalSlides = SLIDE_NOTES.length;
    let currentSlide = 1;
    const channel = new BroadcastChannel('miami_coffee_agent_sync');

    function fitDeck() {{
      const vp = document.getElementById('deck-viewport');
      const s = Math.min((vp.clientWidth - 8) / 1600, (vp.clientHeight - 8) / 900);
      document.documentElement.style.setProperty('--deck-scale', Math.max(0.1, s).toFixed(4));
    }}
    new ResizeObserver(fitDeck).observe(document.getElementById('deck-viewport'));
    window.addEventListener('resize', fitDeck);
    fitDeck();

    function showSlide(n, broadcast = true) {{
      if (n < 1) n = 1;
      if (n > totalSlides) n = totalSlides;
      currentSlide = n;
      document.querySelectorAll('.slide').forEach(el => {{
        el.classList.toggle('active', parseInt(el.dataset.slide) === currentSlide);
      }});
      document.getElementById('slide-counter').textContent = `${{currentSlide}} / ${{totalSlides}}`;
      document.getElementById('progress-fill').style.width = `${{(currentSlide / totalSlides) * 100}}%`;
      const meta = SLIDE_NOTES[currentSlide - 1];
      document.getElementById('module-indicator').textContent = `${{meta.module}} (${{meta.time}})`;
      document.getElementById('notes-slide-meta').textContent = `🎤 SLIDE ${{meta.num}}: ${{meta.title}} — ${{meta.time}}`;
      document.getElementById('notes-drawer-content').textContent = meta.notes;
      window.location.hash = `slide-${{currentSlide}}`;
      fitDeck();
      if (broadcast) {{
        channel.postMessage({{ type: 'SLIDE_CHANGE', slide: currentSlide }});
      }}
    }}

    function nextSlide() {{ showSlide(currentSlide + 1); }}
    function prevSlide() {{ showSlide(currentSlide - 1); }}

    function toggleNotesDrawer() {{
      document.body.classList.toggle('notes-open');
      document.getElementById('notes-btn').classList.toggle('active-toggle');
      fitDeck();
    }}

    function toggleFullscreen() {{
      if (!document.fullscreenElement) {{ document.documentElement.requestFullscreen(); }}
      else {{ document.exitFullscreen(); }}
    }}

    function toggleControlBar() {{ document.body.classList.toggle('controls-hidden'); fitDeck(); }}
    document.addEventListener('fullscreenchange', () => {{
      document.body.classList.toggle('is-fullscreen', !!document.fullscreenElement);
      fitDeck();
    }});

    function openLightbox(src) {{
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox-modal').classList.add('open');
    }}
    function closeLightbox() {{
      document.getElementById('lightbox-modal').classList.remove('open');
    }}

    function copyCode(btn) {{
      const code = btn.closest('.terminal-card').querySelector('code').innerText;
      navigator.clipboard.writeText(code);
      const old = btn.textContent;
      btn.textContent = '✅ Copied!';
      setTimeout(() => btn.textContent = old, 1500);
    }}

    function toggleGrid() {{
      const modal = document.getElementById('grid-modal');
      const container = document.getElementById('grid-cards-container');
      container.innerHTML = '';
      SLIDE_NOTES.forEach(s => {{
        const div = document.createElement('div');
        div.className = 'grid-item' + (s.num === currentSlide ? ' current' : '');
        div.innerHTML = `<div class="grid-item-num">Slide ${{s.num}} • ${{s.time}}</div><div class="grid-item-title">${{s.title}}</div>`;
        div.onclick = () => {{ showSlide(s.num); modal.classList.remove('open'); }};
        container.appendChild(div);
      }});
      modal.classList.toggle('open');
    }}

    function openPresenterPopup() {{
      window.open('speaker-notes.html?mode=presenter', 'PresenterConsole', 'width=980,height=760');
      setTimeout(() => channel.postMessage({{ type: 'SLIDE_CHANGE', slide: currentSlide }}), 500);
    }}

    channel.onmessage = (ev) => {{
      if (ev.data && ev.data.type === 'SLIDE_CHANGE') {{
        showSlide(ev.data.slide, false);
      }}
    }};

    window.addEventListener('keydown', (e) => {{
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') {{ e.preventDefault(); nextSlide(); }}
      else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevSlide(); }}
      else if (e.key === 's' || e.key === 'S') {{ toggleNotesDrawer(); }}
      else if (e.key === 'p' || e.key === 'P') {{ openPresenterPopup(); }}
      else if (e.key === 'g' || e.key === 'G') {{ toggleGrid(); }}
      else if (e.key === 'f' || e.key === 'F') {{ toggleFullscreen(); }}
      else if (e.key === 'b' || e.key === 'B') {{ toggleControlBar(); }}
      else if (e.key === 'Escape') {{
        document.getElementById('grid-modal').classList.remove('open');
        closeLightbox();
      }}
    }});

    const m = window.location.hash.match(/slide-(\\d+)/);
    showSlide(m ? parseInt(m[1]) : 1);
  </script>
</body>
</html>"""


def render_speaker_notes() -> str:
    total = len(SLIDES)
    cards = []
    notes_meta = []
    for s in SLIDES:
        cards.append(
            f"""
        <div class="note-card" id="note-slide-{s['num']}">
          <div class="note-hdr">
            <span class="badge-num">Slide {s['num']} / {total}</span>
            <span class="badge-mod">{html.escape(s['module'])}</span>
            <span class="badge-time">⏱️ {html.escape(s['time'])}</span>
            <button class="jump-btn" onclick="syncToSlide({s['num']})">Sync Projector Here ▶</button>
          </div>
          <h2>{html.escape(s['title'])}</h2>
          <div class="note-body">{html.escape(s['notes'])}</div>
        </div>"""
        )
        notes_meta.append(
            {
                "num": s["num"],
                "title": s["title"],
                "module": s["module"],
                "time": s["time"],
                "notes": s["notes"],
            }
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Speaker Notes &amp; Teleprompter — DeepStation AI × AICamp</title>
  <link href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&family=Roboto+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    body {{ font-family: 'Google Sans', system-ui, sans-serif; background: #0F1117; color: #E8EAED; margin: 0; padding: 0; }}
    header {{ position: sticky; top: 0; z-index: 50; background: #181B24; border-bottom: 2px solid #1A73E8; padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; }}
    .ctrl-row {{ display: flex; align-items: center; gap: 10px; }}
    button {{ background: #1A73E8; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #174EA6; }}
    #live-banner {{ background: #1E2436; border: 2px solid #4285F4; margin: 18px 24px; padding: 18px 22px; border-radius: 12px; }}
    #live-banner h3 {{ color: #8AB4F8; margin-bottom: 6px; font-size: 1.2rem; }}
    #live-notes {{ white-space: pre-wrap; font-size: 1.15rem; line-height: 1.55; color: #FFF; }}
    #live-next {{ margin-top: 12px; padding-top: 10px; border-top: 1px solid #3C4043; color: #FBBC04; font-weight: 600; }}
    .container {{ max-width: 980px; margin: 0 auto; padding: 12px 24px 60px 24px; }}
    .note-card {{ background: #181B24; border: 1.5px solid #2D3242; border-radius: 12px; padding: 18px 22px; margin-bottom: 16px; }}
    .note-card.active-card {{ border-color: #4285F4; box-shadow: 0 0 0 2px rgba(66,133,244,0.35); }}
    .note-hdr {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }}
    .badge-num {{ background: #1A73E8; color: #fff; padding: 3px 10px; border-radius: 99px; font-weight: 700; font-size: 0.8rem; }}
    .badge-mod {{ color: #8AB4F8; font-size: 0.85rem; font-weight: 600; }}
    .badge-time {{ color: #FBBC04; font-size: 0.85rem; font-weight: 600; margin-left: auto; }}
    .jump-btn {{ background: #2D3242; font-size: 0.75rem; padding: 4px 10px; }}
    .note-card h2 {{ font-size: 1.25rem; margin-bottom: 10px; color: #fff; }}
    .note-body {{ white-space: pre-wrap; font-size: 1.02rem; line-height: 1.55; color: #D2D6DF; }}
  </style>
</head>
<body>
  <header>
    <div>
      <strong>🎤 Live Speaker Console &amp; Miami Talk Script</strong>
      <span style="color:#9AA0A6; font-size:0.85rem; margin-left:10px;">Synced with Main Slide Window</span>
    </div>
    <div class="ctrl-row">
      <button onclick="stepSlide(-1)">◀ Prev Slide</button>
      <span id="console-counter" style="font-weight:700; min-width:80px; text-align:center;">Slide 1 / {total}</span>
      <button onclick="stepSlide(1)">Next Slide ▶</button>
    </div>
  </header>
  <div id="live-banner">
    <h3 id="live-title">Current Slide: 1</h3>
    <div id="live-notes"></div>
    <div id="live-next">Next Slide: 2</div>
  </div>
  <div class="container">
    <h2 style="margin-bottom:14px; color:#8AB4F8;">All {total} Slides — DeepStation AI × AICamp Script</h2>
    {"".join(cards)}
  </div>
  <script>
    const NOTES = {json.dumps(notes_meta)};
    const channel = new BroadcastChannel('miami_coffee_agent_sync');
    let activeSlide = 1;
    function renderCurrent(n) {{
      activeSlide = Math.max(1, Math.min(NOTES.length, n));
      const item = NOTES[activeSlide - 1];
      document.getElementById('console-counter').textContent = `Slide ${{activeSlide}} / ${{NOTES.length}}`;
      document.getElementById('live-title').textContent = `Slide ${{item.num}}: ${{item.title}} (${{item.time}})`;
      document.getElementById('live-notes').textContent = item.notes;
      const nextItem = NOTES[activeSlide];
      document.getElementById('live-next').textContent = nextItem ? `Up Next → Slide ${{nextItem.num}}: ${{nextItem.title}}` : 'End of Presentation';
      document.querySelectorAll('.note-card').forEach(c => c.classList.remove('active-card'));
      const el = document.getElementById(`note-slide-${{activeSlide}}`);
      if (el) el.classList.add('active-card');
    }}
    function syncToSlide(n) {{ renderCurrent(n); channel.postMessage({{ type: 'SLIDE_CHANGE', slide: n }}); }}
    function stepSlide(delta) {{ syncToSlide(activeSlide + delta); }}
    channel.onmessage = (ev) => {{ if (ev.data && ev.data.type === 'SLIDE_CHANGE') renderCurrent(ev.data.slide); }};
    renderCurrent(1);
  </script>
</body>
</html>"""


def main() -> None:
    (SLIDES_DIR / "index.html").write_text(render_deck(), encoding="utf-8")
    (SLIDES_DIR / "speaker-notes.html").write_text(render_speaker_notes(), encoding="utf-8")
    print(f"Generated {len(SLIDES)} slides in {SLIDES_DIR / 'index.html'} and speaker-notes.html")


if __name__ == "__main__":
    main()
