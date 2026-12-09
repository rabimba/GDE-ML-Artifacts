#!/usr/bin/env python3
"""Generate the auditorium-scale 18-slide web presentation & synchronized speaker console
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
        f'<a class="demo-pill" href="{API_DOCS_URL}" target="_blank" rel="noopener">⚡ Local API Docs (:8080/docs)</a>'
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
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="One Agent Design from Laptop Stage to Google Cloud">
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

  <!-- Outer Parity Boundary -->
  <rect x="334" y="10" width="760" height="660" rx="22" fill="#F8FAFF" stroke="#1A73E8" stroke-width="3.5" stroke-dasharray="12 7"/>
  <rect x="356" y="24" width="600" height="44" rx="22" fill="#1A73E8"/>
  <text x="656" y="53" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#FFFFFF">Same Agent Code: Laptop Stage  ↔  Google Cloud Run</text>

  <!-- Col 1: Customer Interfaces -->
  <rect x="10" y="24" width="268" height="632" rx="20" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2.5"/>
  <rect x="10" y="24" width="268" height="64" rx="20" fill="#202124"/>
  <rect x="10" y="68" width="268" height="20" fill="#202124"/>
  <text x="144" y="64" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#FFFFFF">1. Customer Apps</text>

  <rect x="28" y="112" width="232" height="162" rx="14" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2.5"/>
  <text x="144" y="148" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">Live Web Chat</text>
  <text x="144" y="180" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#8A4B00">Port :8501</text>
  <text x="144" y="216" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Chat + Full Menu View</text>
  <text x="144" y="244" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Live Behind-the-Scenes</text>

  <rect x="28" y="294" width="232" height="156" rx="14" fill="#F1F3F4" stroke="#DADCE0" stroke-width="2"/>
  <text x="144" y="334" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">Web Service API</text>
  <text x="144" y="366" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="18" font-weight="700" fill="#174EA6">Port :8080</text>
  <text x="144" y="400" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Chat &amp; Health Endpoints</text>
  <text x="144" y="426" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Live Menu Updates</text>

  <rect x="28" y="470" width="232" height="160" rx="14" fill="#F1F3F4" stroke="#DADCE0" stroke-width="2"/>
  <text x="144" y="510" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">Stage Pre-Check</text>
  <text x="144" y="542" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#137333">Automated Checks</text>
  <text x="144" y="576" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Runs All 5 Demo Cases</text>
  <text x="144" y="602" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Before Going on Stage</text>

  <!-- Arrows Col 1 <-> Col 2 -->
  <line x1="278" y1="255" x2="346" y2="255" stroke="#1A73E8" stroke-width="4" marker-end="url(#arrB)"/>
  <text x="312" y="242" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="15.5" font-weight="700" fill="#174EA6">Ask</text>
  <line x1="346" y1="305" x2="278" y2="305" stroke="#137333" stroke-width="4" marker-end="url(#arrG)"/>
  <text x="312" y="330" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="15.5" font-weight="700" fill="#137333">Logs</text>

  <!-- Col 2: Agent Brain (Google ADK) -->
  <rect x="356" y="88" width="352" height="564" rx="18" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <text x="532" y="130" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#174EA6">2. Agent Brain (ADK)</text>

  <rect x="376" y="152" width="312" height="146" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="532" y="192" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">Conversation Memory</text>
  <text x="532" y="226" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Keeps each guest’s chat</text>
  <text x="532" y="252" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">history alive across clicks</text>
  <text x="532" y="282" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="16.5" font-weight="700" fill="#1A73E8">Streams Live Telemetry</text>

  <rect x="376" y="316" width="312" height="164" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="532" y="356" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">Barista Agent &amp; Rules</text>
  <text x="532" y="392" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">“Quote real menu items</text>
  <text x="532" y="418" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">and never invent prices”</text>
  <text x="532" y="454" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="16.5" font-weight="700" fill="#137333">Records Every Tool Call</text>

  <rect x="376" y="498" width="312" height="136" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="532" y="534" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#137333">Menu Lookup Tools</text>
  <text x="532" y="568" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" font-weight="700" fill="#202124">1. Full Menu Read</text>
  <text x="532" y="596" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" font-weight="700" fill="#202124">2. Meaning Vector Search</text>
  <text x="532" y="622" text-anchor="middle" font-family="Roboto, sans-serif" font-size="16" fill="#3C4043">Hard Allergen Check Built In</text>

  <!-- Col 3: Trusted Menu Data -->
  <rect x="740" y="316" width="336" height="336" rx="18" fill="#FFFFFF" stroke="#34A853" stroke-width="2.5"/>
  <text x="908" y="358" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#137333">3. Trusted Menu Data</text>

  <rect x="760" y="382" width="296" height="114" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2"/>
  <text x="908" y="420" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">Part 1: Simple Catalog</text>
  <text x="908" y="452" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">12 drinks &amp; pastries</text>
  <text x="908" y="478" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#137333">Prices + dairy/wheat/oats</text>

  <rect x="760" y="514" width="296" height="118" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="908" y="552" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#174EA6">Part 2: Vector Index</text>
  <text x="908" y="584" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Local Twin on Stage</text>
  <text x="908" y="610" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#174EA6">↔ Cloud Firestore in Prod</text>

  <!-- Arrow Tools <-> Data Layer -->
  <line x1="688" y1="566" x2="734" y2="566" stroke="#137333" stroke-width="4" marker-end="url(#arrG)" marker-start="url(#arrG)"/>

  <!-- Col 4: AI Model (One Switch) -->
  <rect x="1140" y="24" width="350" height="632" rx="20" fill="#FFFFFF" stroke="#EA4335" stroke-width="2.5"/>
  <rect x="1140" y="24" width="350" height="64" rx="20" fill="#FCE8E6"/>
  <rect x="1140" y="68" width="350" height="20" fill="#FCE8E6"/>
  <text x="1315" y="64" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#C5221F">4. AI Model Switch</text>

  <rect x="1160" y="108" width="310" height="222" rx="16" fill="#F8F9FA" stroke="#202124" stroke-width="2.5"/>
  <text x="1315" y="148" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#202124">On Stage: 100% Local</text>
  <text x="1315" y="188" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#1A73E8">Gemma 4 via Ollama</text>
  <text x="1315" y="220" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Works offline on laptop</text>
  <text x="1315" y="260" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#137333">Local Search Embeddings</text>
  <text x="1315" y="290" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#3C4043">Fast semantic matching</text>

  <rect x="1160" y="350" width="310" height="202" rx="16" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <text x="1315" y="390" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#174EA6">In Cloud: 1-Setting Flip</text>
  <text x="1315" y="432" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#1A73E8">Gemini Flash</text>
  <text x="1315" y="470" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#137333">Cloud Text Embeddings</text>
  <text x="1315" y="508" text-anchor="middle" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Managed Google Cloud</text>
  <text x="1315" y="534" text-anchor="middle" font-family="Roboto, sans-serif" font-size="16" fill="#5F6368">Authorized via Service Account</text>

  <rect x="1160" y="574" width="310" height="60" rx="12" fill="#202124"/>
  <text x="1315" y="611" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="17.5" font-weight="700" fill="#FFFFFF">Zero Code Rewrite on Switch</text>

  <!-- Arrows Agent <-> Models & Data <-> Embedder -->
  <line x1="688" y1="220" x2="1132" y2="220" stroke="#1A73E8" stroke-width="4" marker-end="url(#arrB)" marker-start="url(#arrB)"/>
  <text x="910" y="204" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#174EA6">One Model Interface</text>
  <line x1="1076" y1="570" x2="1134" y2="446" stroke="#5F6368" stroke-width="3" stroke-dasharray="7 5" marker-end="url(#arrD)"/>
</svg>
"""

SVG_ADK_LOOP = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="6 Steps Inside One Customer Question">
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
  <text x="108" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#202124">Customer Asks</text>
  <text x="38" y="124" font-family="Roboto, sans-serif" font-size="19.5" fill="#3C4043">Guest: “Lactose intolerant, warm drink?”</text>
  <rect x="38" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="56" y="188" font-family="Google Sans, sans-serif" font-size="18.5" font-weight="700" fill="#174EA6">UI Layer: Captures question</text>
  <text x="56" y="222" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Sends question under the guest’s</text>
  <text x="56" y="252" font-family="Roboto, sans-serif" font-size="18" fill="#5F6368">existing conversation session ID.</text>

  <line x1="470" y1="158" x2="514" y2="158" stroke="#1A73E8" stroke-width="4.5" marker-end="url(#loopB)"/>

  <!-- Step 2 -->
  <rect x="522" y="18" width="456" height="280" rx="20" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2.5"/>
  <circle cx="572" cy="68" r="26" fill="#1A73E8"/>
  <text x="572" y="77" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">2</text>
  <text x="616" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#174EA6">Agent Pauses to Check</text>
  <text x="546" y="124" font-family="Roboto, sans-serif" font-size="19.5" fill="#202124">Model requests a menu search tool call</text>
  <rect x="546" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="564" y="188" font-family="Google Sans, sans-serif" font-size="18.5" font-weight="700" fill="#202124">Agent Rule: Never guess ingredients</text>
  <text x="564" y="222" font-family="Roboto, sans-serif" font-size="18" fill="#137333">Asks the menu tool for warm drinks</text>
  <text x="564" y="252" font-family="Roboto, sans-serif" font-size="18" fill="#5F6368">while excluding anything with dairy.</text>

  <line x1="978" y1="158" x2="1022" y2="158" stroke="#137333" stroke-width="4.5" marker-end="url(#loopG)"/>

  <!-- Step 3 -->
  <rect x="1030" y="18" width="456" height="280" rx="20" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <circle cx="1080" cy="68" r="26" fill="#137333"/>
  <text x="1080" y="77" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">3</text>
  <text x="1124" y="77" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#137333">Allergen Gate Runs</text>
  <text x="1054" y="124" font-family="Roboto, sans-serif" font-size="19.5" fill="#202124">Tool filters data before ranking matches</text>
  <rect x="1054" y="150" width="408" height="122" rx="12" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="1072" y="188" font-family="Google Sans, sans-serif" font-size="18.5" font-weight="700" fill="#C5221F">Step A: Drops dairy (Cappuccino)</text>
  <text x="1072" y="222" font-family="Roboto, sans-serif" font-size="18" font-weight="700" fill="#137333">Step B: Ranks Oat Milk Latte ($5.25)</text>
  <text x="1072" y="252" font-family="Roboto, sans-serif" font-size="18" fill="#5F6368">Fast lookup (~30 ms, ~675 tokens).</text>

  <!-- Connector 3 -> 4 -->
  <path d="M 1258 298 L 1258 358" stroke="#137333" stroke-width="4.5" fill="none" marker-end="url(#loopG)"/>

  <!-- Step 4 -->
  <rect x="1030" y="368" width="456" height="292" rx="20" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2.5"/>
  <circle cx="1080" cy="418" r="26" fill="#B06000"/>
  <text x="1080" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">4</text>
  <text x="1124" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#202124">Facts Return to Model</text>
  <text x="1054" y="474" font-family="Roboto, sans-serif" font-size="19.5" fill="#3C4043">ADK hands verified items back cleanly</text>
  <rect x="1054" y="500" width="408" height="134" rx="12" fill="#FFFFFF" stroke="#FBBC04" stroke-width="2"/>
  <text x="1072" y="540" font-family="Google Sans, sans-serif" font-size="18.5" font-weight="700" fill="#8A4B00">Same tool bridge, either model</text>
  <text x="1072" y="574" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Works identically for local Gemma 4</text>
  <text x="1072" y="606" font-family="Roboto, sans-serif" font-size="18" fill="#5F6368">and Cloud Gemini without stalling.</text>

  <line x1="1030" y1="514" x2="986" y2="514" stroke="#1A73E8" stroke-width="4.5" marker-end="url(#loopB)"/>

  <!-- Step 5 -->
  <rect x="522" y="368" width="456" height="292" rx="20" fill="#FCE8E6" stroke="#EA4335" stroke-width="2.5"/>
  <circle cx="572" cy="418" r="26" fill="#C5221F"/>
  <text x="572" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">5</text>
  <text x="616" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#C5221F">Grounded Answer</text>
  <text x="546" y="474" font-family="Roboto, sans-serif" font-size="19.5" fill="#202124">Reply stays strictly inside tool facts</text>
  <rect x="546" y="500" width="408" height="134" rx="12" fill="#FFFFFF" stroke="#EA4335" stroke-width="2"/>
  <text x="564" y="542" font-family="Roboto, sans-serif" font-size="19.5" font-weight="700" fill="#137333">✔ Suggests: Oat Milk Latte ($5.25)</text>
  <text x="564" y="580" font-family="Roboto, sans-serif" font-size="19.5" font-weight="700" fill="#C5221F">✘ Warns: Avoid Cappuccino &amp; Croissant</text>
  <text x="564" y="614" font-family="Roboto, sans-serif" font-size="17" fill="#5F6368">Zero invented prices or ingredients.</text>

  <line x1="522" y1="514" x2="478" y2="514" stroke="#137333" stroke-width="4.5" marker-end="url(#loopG)"/>

  <!-- Step 6 -->
  <rect x="14" y="368" width="456" height="292" rx="20" fill="#202124" stroke="#202124" stroke-width="2.5"/>
  <circle cx="64" cy="418" r="26" fill="#34A853"/>
  <text x="64" y="427" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#FFFFFF">6</text>
  <text x="108" y="427" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#FFFFFF">Answer + Live Console</text>
  <text x="38" y="474" font-family="Roboto, sans-serif" font-size="19.5" fill="#E8EAED">Audience sees the proof beside chat</text>
  <rect x="38" y="500" width="408" height="134" rx="12" fill="#2D2E31" stroke="#5F6368" stroke-width="2"/>
  <text x="56" y="540" font-family="Google Sans, sans-serif" font-size="18.5" font-weight="700" fill="#81C995">Live Behind-the-Scenes Console</text>
  <text x="56" y="574" font-family="Roboto, sans-serif" font-size="18" fill="#8AB4F8">Shows model thoughts, tool payload,</text>
  <text x="56" y="608" font-family="Roboto, sans-serif" font-size="18" fill="#BDC1C6">match scores &amp; timing on screen.</text>
</svg>
"""

SVG_SESSION_MEMORY = """
<svg viewBox="0 0 710 640" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Web Rerun Amnesia vs Persistent Guest Session">
  <defs>
    <marker id="smG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
  </defs>

  <rect x="8" y="8" width="694" height="624" rx="20" fill="#F8F9FA" stroke="#DADCE0" stroke-width="2"/>

  <!-- Top: The Trap -->
  <rect x="26" y="26" width="658" height="206" rx="16" fill="#FFF5F5" stroke="#EA4335" stroke-width="2.5"/>
  <text x="48" y="64" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#C5221F">✘ Trap: Fresh Runner on Every Page Click</text>
  <text x="48" y="98" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">Python web UIs re-run from top to bottom on every click.</text>
  <rect x="48" y="118" width="614" height="92" rx="12" fill="#FFFFFF" stroke="#EA4335" stroke-width="1.8"/>
  <text x="68" y="156" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#C5221F">Rebuilding the agent runner wipes short-term memory</text>
  <text x="68" y="188" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">So Turn 2 forgets the dairy allergy from Turn 1!</text>

  <!-- Arrow -->
  <line x1="355" y1="232" x2="355" y2="274" stroke="#137333" stroke-width="4" marker-end="url(#smG)"/>

  <!-- Bottom: Our Fix -->
  <rect x="26" y="282" width="658" height="330" rx="16" fill="#F4FBF6" stroke="#34A853" stroke-width="2.5"/>
  <text x="48" y="322" font-family="Google Sans, sans-serif" font-size="23" font-weight="700" fill="#137333">✔ Fix: One Persistent Session Per Guest</text>

  <rect x="48" y="344" width="294" height="156" rx="14" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="195" y="382" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="20" font-weight="700" fill="#174EA6">Browser Session State</text>
  <text x="68" y="418" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Keeps one session ID</text>
  <text x="68" y="448" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Saves chat transcript</text>
  <text x="68" y="478" font-family="Roboto, sans-serif" font-size="17" fill="#137333">• Reuses one agent runner</text>

  <rect x="368" y="344" width="294" height="156" rx="14" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="515" y="382" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="20" font-weight="700" fill="#137333">ADK Session Service</text>
  <text x="386" y="418" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Stores full event log</text>
  <text x="386" y="448" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Applies live mode toggles</text>
  <text x="386" y="478" font-family="Roboto, sans-serif" font-size="17" fill="#202124">• Runs async cleanly in UI</text>

  <rect x="48" y="518" width="614" height="72" rx="12" fill="#E6F4EA" stroke="#34A853" stroke-width="1.8"/>
  <text x="355" y="562" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#137333">Follow-up questions (“What about the second one?”) just work.</text>
</svg>
"""

SVG_IAM_BOUNDARY = """
<svg viewBox="0 0 710 640" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Cloud Run Least-Privilege Permissions Boundary">
  <defs>
    <marker id="iamG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#137333"/>
    </marker>
    <marker id="iamR" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#C5221F"/>
    </marker>
  </defs>
  <rect x="8" y="8" width="694" height="624" rx="20" fill="#F8F9FA" stroke="#DADCE0" stroke-width="2"/>
  <text x="355" y="54" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="25" font-weight="700" fill="#202124">Least-Privilege Cloud Run Boundary</text>

  <!-- Cloud Run Service -->
  <rect x="26" y="185" width="224" height="250" rx="18" fill="#E8F0FE" stroke="#1A73E8" stroke-width="3"/>
  <text x="138" y="236" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#174EA6">Cloud Run</text>
  <text x="138" y="274" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="19" font-weight="700" fill="#202124">barista-agent</text>
  <rect x="44" y="304" width="188" height="98" rx="12" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="138" y="340" text-anchor="middle" font-family="Roboto, sans-serif" font-size="17" fill="#5F6368">Dedicated Identity:</text>
  <text x="138" y="376" text-anchor="middle" font-family="Roboto Mono, monospace" font-size="17" font-weight="700" fill="#137333">barista-agent-sa</text>

  <!-- Allowed Permissions -->
  <line x1="250" y1="240" x2="328" y2="162" stroke="#137333" stroke-width="4" marker-end="url(#iamG)"/>
  <rect x="338" y="96" width="346" height="128" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="360" y="144" font-family="Roboto Mono, monospace" font-size="20" font-weight="700" fill="#137333">✔ Vertex AI User</text>
  <text x="360" y="180" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">Call Gemini &amp; text embeddings</text>
  <text x="360" y="206" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">No model training or admin rights</text>

  <line x1="250" y1="310" x2="328" y2="310" stroke="#137333" stroke-width="4" marker-end="url(#iamG)"/>
  <rect x="338" y="246" width="346" height="128" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="360" y="294" font-family="Roboto Mono, monospace" font-size="20" font-weight="700" fill="#137333">✔ Datastore User</text>
  <text x="360" y="330" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">Query the coffee menu index</text>
  <text x="360" y="356" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">No unrelated cloud databases</text>

  <!-- Blocked Permissions -->
  <line x1="250" y1="382" x2="328" y2="480" stroke="#C5221F" stroke-width="3.5" stroke-dasharray="7 5" marker-end="url(#iamR)"/>
  <rect x="338" y="400" width="346" height="190" rx="16" fill="#FCE8E6" stroke="#EA4335" stroke-width="2.5"/>
  <text x="360" y="446" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#C5221F">✘ Blocked (Never Granted)</text>
  <text x="360" y="486" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• Project-wide Editor rights</text>
  <text x="360" y="520" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• Creating keys or IAM policies</text>
  <text x="360" y="554" font-family="Roboto, sans-serif" font-size="18.5" fill="#202124">• Deleting storage or billing config</text>
</svg>
"""

SVG_VECTOR_SCALING = """
<svg viewBox="0 0 1500 680" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Full Menu Lookup vs Semantic Vector Search">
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
  <rect x="40" y="38" width="300" height="42" rx="21" fill="#FCE8E6"/>
  <text x="190" y="66" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#C5221F">Option A • Small Menus</text>
  <text x="40" y="124" font-family="Google Sans, sans-serif" font-size="31" font-weight="700" fill="#202124">Send Every Item Every Turn</text>
  <text x="40" y="160" font-family="Roboto, sans-serif" font-size="21" fill="#5F6368">Easy to start — slows down as catalogs grow</text>

  <rect x="40" y="192" width="660" height="122" rx="16" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="64" y="236" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#C5221F">Full Menu Lookup → returns 100% of items</text>
  <text x="64" y="278" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">Every customer question sends the entire menu to the model</text>

  <line x1="370" y1="314" x2="370" y2="366" stroke="#EA4335" stroke-width="4" marker-end="url(#vsB)"/>

  <rect x="40" y="374" width="660" height="148" rx="16" fill="#FFFFFF" stroke="#EA4335" stroke-width="2"/>
  <text x="64" y="418" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#202124">Measured Prompt Size: 1,186 tokens</text>
  <text x="64" y="458" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• At 1,000+ products, prompts become slow &amp; expensive</text>
  <text x="64" y="494" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• Adding a daily special forces an app redeploy</text>

  <rect x="40" y="544" width="660" height="96" rx="16" fill="#FCE8E6"/>
  <text x="370" y="601" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22.5" font-weight="700" fill="#C5221F">Cost Grows With Catalog Size • Redeploy to Edit</text>

  <!-- Right Panel -->
  <rect x="774" y="14" width="712" height="652" rx="22" fill="#F4F9FF" stroke="#1A73E8" stroke-width="3"/>
  <rect x="800" y="38" width="330" height="42" rx="21" fill="#E8F0FE"/>
  <text x="965" y="66" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#174EA6">Option B • Growing Catalogs</text>
  <text x="800" y="124" font-family="Google Sans, sans-serif" font-size="31" font-weight="700" fill="#174EA6">Semantic Vector Search</text>
  <text x="800" y="160" font-family="Roboto, sans-serif" font-size="21" fill="#5F6368">Matches meaning fast — locally or in Cloud Firestore</text>

  <rect x="800" y="192" width="660" height="122" rx="16" fill="#FFFFFF" stroke="#1A73E8" stroke-width="2"/>
  <text x="824" y="236" font-family="Google Sans, sans-serif" font-size="22" font-weight="700" fill="#1A73E8">Find Nearest Top 5 + Pre-Filter Allergens</text>
  <text x="824" y="278" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">Turns the question into a vector (~30.5 ms) &amp; filters dairy</text>

  <line x1="1130" y1="314" x2="1130" y2="366" stroke="#137333" stroke-width="4" marker-end="url(#vsG)"/>

  <rect x="800" y="374" width="660" height="148" rx="16" fill="#FFFFFF" stroke="#34A853" stroke-width="2"/>
  <text x="824" y="418" font-family="Google Sans, sans-serif" font-size="24" font-weight="700" fill="#137333">Measured Prompt Size: 675 tokens (-43%)</text>
  <text x="824" y="458" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• Sends only the 5 closest matches, even at 10,000+ items</text>
  <text x="824" y="494" font-family="Roboto, sans-serif" font-size="20.5" fill="#3C4043">• New menu items go live instantly without a restart</text>

  <rect x="800" y="544" width="660" height="96" rx="16" fill="#E6F4EA" stroke="#34A853" stroke-width="2"/>
  <text x="1130" y="601" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="22.5" font-weight="700" fill="#137333">✔ Live Demo Ready: Key Lime Float ($5.95, 0.797 match)</text>
</svg>
"""

SVG_HYBRID_VECTOR = """
<svg viewBox="0 0 1500 620" width="100%" height="100%" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="How Safe Vector Search and Live Menu Updates Work">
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

  <!-- Lane A: Indexing & Live Specials -->
  <rect x="14" y="14" width="1472" height="270" rx="20" fill="#F8FAFF" stroke="#1A73E8" stroke-width="2.5"/>
  <rect x="34" y="30" width="520" height="38" rx="19" fill="#1A73E8"/>
  <text x="294" y="55" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#FFFFFF">Part A: Adding Items Live (No Restart Needed)</text>

  <rect x="34" y="88" width="316" height="176" rx="14" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="192" y="126" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">1. Menu Item Added</text>
  <text x="54" y="164" font-family="Roboto, sans-serif" font-size="18" font-weight="700" fill="#174EA6">Startup load or live API</text>
  <text x="54" y="198" font-family="Roboto, sans-serif" font-size="17.5" fill="#137333">e.g. Key Lime Cold Brew Float</text>
  <text x="54" y="232" font-family="Roboto, sans-serif" font-size="17.5" fill="#5F6368">$5.95 • iced • citrus • vegan</text>

  <line x1="350" y1="176" x2="394" y2="176" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="402" y="88" width="330" height="176" rx="14" fill="#FEF7E0" stroke="#FBBC04" stroke-width="2"/>
  <text x="567" y="126" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">2. Clear Diet Labels</text>
  <text x="422" y="164" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#8A4B00">Adds searchable context</text>
  <text x="422" y="198" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Combines name, flavor notes,</text>
  <text x="422" y="228" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">“dairy-free” &amp; allergen flags</text>

  <line x1="732" y1="176" x2="776" y2="176" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="784" y="88" width="330" height="176" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="949" y="126" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#174EA6">3. Meaning Vector (768d)</text>
  <text x="804" y="164" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#174EA6">Local or Cloud Embeddings</text>
  <text x="804" y="198" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Turns flavor &amp; style into numbers</text>
  <text x="804" y="228" font-family="Roboto, sans-serif" font-size="17.5" fill="#5F6368">Works even fully offline</text>

  <line x1="1114" y1="176" x2="1158" y2="176" stroke="#137333" stroke-width="4" marker-end="url(#hvG)"/>

  <rect x="1166" y="88" width="298" height="176" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="1315" y="126" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#137333">4. Saved &amp; Live Instantly</text>
  <text x="1186" y="164" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#202124">Firestore / Local Index</text>
  <text x="1186" y="198" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Ready on the very next question</text>
  <text x="1186" y="228" font-family="Roboto, sans-serif" font-size="17.5" fill="#137333">with zero server restart</text>

  <!-- Lane B: Hybrid Query + Hard Allergen Gate -->
  <rect x="14" y="304" width="1472" height="302" rx="20" fill="#FFFDF9" stroke="#34A853" stroke-width="2.5"/>
  <rect x="34" y="320" width="580" height="38" rx="19" fill="#137333"/>
  <text x="324" y="345" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="19" font-weight="700" fill="#FFFFFF">Part B: Keeping Search Allergy-Safe at Query Time</text>

  <rect x="34" y="378" width="316" height="206" rx="14" fill="#FFFFFF" stroke="#DADCE0" stroke-width="2"/>
  <text x="192" y="416" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#202124">1. Guest Question</text>
  <text x="54" y="456" font-family="Roboto, sans-serif" font-size="18.5" fill="#3C4043">“Warm coffee, no dairy”</text>
  <text x="54" y="494" font-family="Google Sans, sans-serif" font-size="17.5" font-weight="700" fill="#174EA6">Embeds question (~30 ms)</text>
  <text x="54" y="528" font-family="Google Sans, sans-serif" font-size="17.5" font-weight="700" fill="#C5221F">Detects dairy exclusion</text>
  <text x="54" y="560" font-family="Roboto, sans-serif" font-size="16.5" fill="#5F6368">Passes both to the database</text>

  <line x1="350" y1="481" x2="394" y2="481" stroke="#C5221F" stroke-width="4" marker-end="url(#hvR)"/>

  <rect x="402" y="378" width="350" height="206" rx="14" fill="#FCE8E6" stroke="#EA4335" stroke-width="3"/>
  <text x="577" y="416" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#C5221F">2. Hard Allergen Gate</text>
  <text x="422" y="456" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">Why filter BEFORE ranking?</text>
  <text x="422" y="490" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">Vector search sees “milk” inside</text>
  <text x="422" y="518" font-family="Roboto, sans-serif" font-size="17.5" fill="#3C4043">“milk-free” and scores dairy high!</text>
  <text x="422" y="556" font-family="Google Sans, sans-serif" font-size="17" font-weight="700" fill="#C5221F">Gate drops all dairy items first.</text>

  <line x1="752" y1="481" x2="796" y2="481" stroke="#1A73E8" stroke-width="4" marker-end="url(#hvB)"/>

  <rect x="804" y="378" width="330" height="206" rx="14" fill="#E8F0FE" stroke="#1A73E8" stroke-width="2"/>
  <text x="969" y="416" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#174EA6">3. Similarity Ranking</text>
  <text x="824" y="456" font-family="Google Sans, sans-serif" font-size="18" font-weight="700" fill="#174EA6">Cosine similarity score</text>
  <text x="824" y="494" font-family="Roboto, sans-serif" font-size="18" fill="#202124">Compares remaining safe items</text>
  <text x="824" y="528" font-family="Roboto, sans-serif" font-size="18" fill="#3C4043">Returns only the Top 5 matches</text>
  <text x="824" y="560" font-family="Roboto, sans-serif" font-size="17.5" fill="#137333">(675 tokens — 43% smaller)</text>

  <line x1="1134" y1="481" x2="1178" y2="481" stroke="#137333" stroke-width="4" marker-end="url(#hvG)"/>

  <rect x="1186" y="378" width="278" height="206" rx="14" fill="#E6F4EA" stroke="#34A853" stroke-width="2.5"/>
  <text x="1325" y="416" text-anchor="middle" font-family="Google Sans, sans-serif" font-size="21" font-weight="700" fill="#137333">4. Safe Top Picks</text>
  <text x="1204" y="458" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">1. Espresso (0.637)</text>
  <text x="1204" y="494" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">2. Cafecito (0.605)</text>
  <text x="1204" y="530" font-family="Roboto, sans-serif" font-size="18.5" font-weight="700" fill="#202124">3. Oat Honey Latte</text>
  <text x="1204" y="564" font-family="Roboto, sans-serif" font-size="16.5" fill="#137333">Shown live in Telemetry Console</text>
</svg>
"""


SLIDES = [
    {
        "num": 1,
        "title": "Build an Agentic AI Application with Google ADK & Gemini",
        "module": "Opening",
        "time": "00:00 – 01:00",
        "notes": (
            "[00:00 - 01:00]\n"
            "Thank you DeepStation AI, AICamp, and the AI Center at Miami Dade College for hosting us tonight!\n"
            "Anyone can get an AI chatbot to sound confident. The hard question is: how do you make it check real facts, respect customer allergies, and run reliably in production?\n"
            "Tonight we'll build a grounded Coffee Recommendation Agent step by step with Google ADK and Gemini — running 100% locally on stage with Gemma 4 and live behind-the-scenes telemetry."
        ),
        "html": f"""
        <div class="slide-canvas slide-cover">
          <img class="gcl-logo" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
          <span class="prop-badge-abs">DeepStation AI × AICamp • MDC AI Center</span>
          <div class="cover-left">
            <div class="pill-badge">DeepStation AI × AICamp • Miami Dade College • Dec 8, 2026</div>
            <h1 class="cover-title">Build an Agentic AI Application with Google ADK &amp; Gemini</h1>
            <p class="cover-subtitle">How to connect an AI agent to real business data, watch its decisions live on stage, and deploy it safely to Google Cloud.</p>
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
            "I'm Rabimba Karanjai — Staff Machine Learning Engineer at PayPal AI Lab, Google Developer Expert in AI and Cloud, "
            "and NVIDIA Developer Champion. My PhD at the University of Houston focused on helping AI reason and write code people can trust.\n"
            "In my day-to-day work I focus on one practical question: how do you get an AI agent to do what you actually need, reliably, when something real depends on the answer?"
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
                “How do you get an AI agent to do what you actually need, reliably, when something real depends on the answer?”
              </div>
              <div class="speaker-tags">
                <span class="tag-chip">Multi-Agent Systems</span>
                <span class="tag-chip">Google ADK &amp; Gemini</span>
                <span class="tag-chip">AI Reliability &amp; Safety</span>
                <span class="tag-chip">Cloud Run + Search</span>
              </div>
            </div>
          </div>
        </div>
        """,
    },
    {
        "num": 3,
        "title": "Follow Along: Official Google Codelab",
        "module": "Follow Along",
        "time": "02:00 – 02:45",
        "notes": (
            "[02:00 - 02:45 | Follow Along]\n"
            "Grab your phone and scan this QR code if you want to follow the hands-on tutorial step by step or bookmark it for tomorrow.\n"
            "It opens the official Google Codelab: 'Deploy a RAG AI Agent in Streamlit using Google ADK and Cloud Run'.\n"
            "Everything you see live on stage today mirrors this exact Codelab, upgraded to run offline on Ollama Gemma 4 with a live behind-the-scenes console."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Hands-On Codelab • 02:00 – 02:45</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Follow Along: Official Google Codelab</h2>
          <div class="codelab-follow-grid">
            <div class="codelab-left-card">
              <span class="codelab-eyebrow">GOOGLE CLOUD CODELABS • STEP-BY-STEP GUIDE</span>
              <h3 class="codelab-title">Deploy a RAG AI Agent in Streamlit using Google ADK and Cloud Run</h3>
              <a class="codelab-url-pill" href="https://codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run" target="_blank" rel="noopener">
                codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run
              </a>
              <ul class="clean-bullets" style="gap:14px; margin-top:6px;">
                <li><strong>1. Grounded Barista Core:</strong> Connect a Google ADK agent to real menu items, prices, and allergy labels.</li>
                <li><strong>2. Live Chat &amp; Safe Deploy:</strong> Build the interactive web chat app and deploy it to Cloud Run with least-privilege access.</li>
                <li><strong>3. Scale Up with Search:</strong> Upgrade from a fixed list to Cloud Firestore vector search — plus grab this talk’s code via <strong>rabimba.fyi</strong>.</li>
              </ul>
            </div>
            <a class="codelab-qr-card" href="https://codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run" target="_blank" rel="noopener">
              <img src="assets/qr_codelab.png" alt="QR Code for Official Google Codelab"/>
              <div class="codelab-qr-cta">📱 Scan to Open Codelab</div>
              <div class="codelab-qr-sub">Follow step-by-step on your laptop</div>
            </a>
          </div>
        </div>
        """,
    },
    {
        "num": 4,
        "title": "What Happens When an AI Guesses Your Menu?",
        "module": "The Problem",
        "time": "02:45 – 04:00",
        "notes": (
            "[02:45 - 04:00]\n"
            "Quick show of hands: if you ask a plain AI chatbot what dairy-free drinks your coffee shop sells under $5.50, what does it actually do?\n"
            "Yes — B! Because a language model has never seen your cash register, it guesses based on averages across the internet. It invents Matcha Frappuccinos you don't sell and can give unsafe allergy advice."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Why Grounding Matters • 02:45 – 04:00</span>
            <span class="prop-badge">Quick Room Poll</span>
          </div>
          <div class="section-poll-wrap">
            <img class="section-robot-icon" src="assets/image41.png" alt="Agent Icon"/>
            <h2>What Happens When an AI Guesses Your Menu?</h2>
            <div class="interactive-poll-card">
              <div class="poll-q">You ask a plain chatbot: “What dairy-free drinks do you sell under $5.50?” — what happens?</div>
              <ul class="poll-opts">
                <li onclick="this.classList.toggle('voted')"><span>A. It somehow knows your cafe’s live inventory automatically</span><span class="vote-pill">Vote</span></li>
                <li onclick="this.classList.toggle('voted')"><span>B. It makes up drinks, guesses wrong prices, and misses allergens</span><span class="vote-pill">Vote</span></li>
                <li onclick="this.classList.toggle('voted')"><span>C. It politely refuses because it doesn’t have your menu</span><span class="vote-pill">Vote</span></li>
              </ul>
              <button class="reveal-btn" onclick="this.nextElementSibling.classList.toggle('visible')">Reveal Answer</button>
              <div class="poll-answer">B! Without a live lookup tool, language models guess from training memory — inventing drinks like Matcha Frappuccino and missing real allergens.</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 5,
        "title": "An AI Agent = A Language Model + Real Tools",
        "module": "Core Mental Model",
        "time": "04:00 – 05:15",
        "notes": (
            "[04:00 - 05:15]\n"
            "This one formula explains almost everything we're building tonight: an AI Agent equals a Language Model plus Real Tools.\n"
            "The model handles language and reasoning — here either Gemma 4 running locally on my laptop or Gemini in the cloud. "
            "The tools give it live access to trusted business data, like prices and allergy tags, before it replies."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Core Mental Model • 04:00 – 05:15</span>
            <span class="prop-badge">Agent = Model + Tools</span>
          </div>
          <div class="triad-headline">
            An AI agent pairs a <span class="hl-blue">language model</span> with <span class="hl-green">real tools</span> so it checks live facts before answering.
          </div>
          <div class="triad-row">
            <div class="triad-box triad-center">
              <img src="assets/image41.png" alt="Agent"/>
              <h3>Agent</h3>
              <p>Orchestrated by <strong>Google ADK</strong>: follows safety rules, remembers the chat, and calls tools first.</p>
              <div class="triad-chip">Memory + Safety Rules</div>
            </div>
            <div class="triad-arrow">=</div>
            <div class="triad-box">
              <img src="assets/image26.png" alt="Model"/>
              <h3>Model</h3>
              <p><strong>Gemma 4</strong> locally via Ollama on stage, or <strong>Gemini Flash</strong> in Google Cloud.</p>
              <div class="triad-chip">Understands &amp; Reasons</div>
            </div>
            <div class="triad-arrow">+</div>
            <div class="triad-box">
              <img src="assets/image34.png" alt="Tools"/>
              <h3>Tools</h3>
              <p>Trusted functions that fetch verified menu items, prices, and allergy labels on demand.</p>
              <div class="triad-chip">Full Menu or Vector Search</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 6,
        "title": "Tonight’s 4-Step Game Plan",
        "module": "Roadmap",
        "time": "05:15 – 06:30",
        "notes": (
            "[05:15 - 06:30]\n"
            "Here is our four-step plan for the next 20 minutes.\n"
            "First, structure clean menu facts with explicit allergens. Second, give the Google ADK agent a menu lookup tool. "
            "Third, preserve conversation memory across clicks and watch telemetry live. Fourth, lock down cloud permissions and scale up with semantic vector search."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Tonight’s Roadmap • 05:15 – 06:30</span>
            <span class="prop-badge">From Menu Data to Cloud Run</span>
          </div>
          <h2 class="slide-h2">Tonight’s 4-Step Game Plan</h2>
          <div class="grid-2x2">
            <div class="milestone-card mc-blue">
              <div class="mc-num">STEP 1 • GROUND TRUTH</div>
              <h3>Start with Explicit Menu Facts</h3>
              <p>Give every drink a clear price, temperature, flavor tags, and an explicit list of allergens like dairy, wheat, or oats.</p>
              <div class="mc-chip">No Hidden Ingredients</div>
            </div>
            <div class="milestone-card mc-green">
              <div class="mc-num">STEP 2 • TRUSTED TOOLS</div>
              <h3>Connect Google ADK to a Menu Tool</h3>
              <p>Require the model to look up the menu before answering, so it refuses off-menu requests instead of guessing prices.</p>
              <div class="mc-chip">Gemma 4 Local ↔ Gemini Cloud</div>
            </div>
            <div class="milestone-card mc-amber">
              <div class="mc-num">STEP 3 • MEMORY &amp; VISIBILITY</div>
              <h3>Keep Chat Memory Alive + Show Live Logs</h3>
              <p>Hold onto each guest’s conversation across button clicks and display every tool call live in a split-screen console.</p>
              <div class="mc-chip">Follow-Ups + Live Telemetry</div>
            </div>
            <div class="milestone-card mc-red">
              <div class="mc-num">STEP 4 • CLOUD SAFETY &amp; SCALE</div>
              <h3>Ship Safely &amp; Scale with Vector Search</h3>
              <p>Deploy with minimum Cloud Run permissions, cut prompt size by 43%, and add live menu specials without restarting.</p>
              <div class="mc-chip">Least Privilege + Fast Search</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 7,
        "title": "One Agent Design: Laptop Stage to Google Cloud",
        "module": "System Overview",
        "time": "06:30 – 08:30",
        "notes": (
            "[06:30 - 08:30]\n"
            "Look at the big picture running on my laptop right now.\n"
            "On the left, guests talk through the live chat app or REST API. In the middle, Google ADK manages conversation memory, honesty rules, and menu lookup tools.\n"
            "On the right, we can flip one setting to run completely offline with Gemma 4 on stage, or use Gemini in Google Cloud — without rewriting the agent."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Architecture Overview • 06:30 – 08:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">One Agent Design: Laptop Stage to Google Cloud</h2>
          <div class="svg-stage">
            {SVG_ARCH_SYSTEM}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 8,
        "title": "Inside One Question: 6 Steps to a Verified Answer",
        "module": "How a Turn Works",
        "time": "08:30 – 10:30",
        "notes": (
            "[08:30 - 10:30]\n"
            "So what actually happens when a customer asks, 'I am lactose intolerant — what warm drink do you recommend?'\n"
            "First, the UI sends the question with that guest's session ID. Second, the model pauses and calls the menu lookup tool rather than guessing.\n"
            "Third, our safety filter drops any dairy items before ranking warm matches. Fourth, verified names and prices come back. Fifth, the model writes an honest answer. Sixth, our Live Console shows every step on screen."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step-by-Step Turn Flow • 08:30 – 10:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Inside One Question: 6 Steps to a Verified Answer</h2>
          <div class="svg-stage">
            {SVG_ADK_LOOP}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 9,
        "title": "5 Real-World Traps We Fixed Before Going Live",
        "module": "Lessons Learned",
        "time": "10:30 – 12:30",
        "notes": (
            "[10:30 - 12:30]\n"
            "Building a demo is easy; making it dependable for real users surfaces five traps we hit while building this exact barista agent.\n"
            "First, meaning-based search matches 'lactose-free' with 'milk', so we must filter out dairy before ranking. Second, web UIs reload on every click and wipe chat memory unless you save the session runner.\n"
            "Third, chatbots guess missing drinks unless tools and instructions lock them down. Fourth, full-menu prompts slow down as menus grow. Fifth, default cloud accounts carry overly broad permissions."
        ),
        "html": """
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Lessons from the Build • 10:30 – 12:30</span>
            <span class="prop-badge">5 Real-World Traps &amp; Fixes</span>
          </div>
          <h2 class="slide-h2">5 Real-World Traps We Fixed Before Going Live</h2>
          <div class="pitfall-list">
            <div class="pitfall-row">
              <div class="pf-tag pf-red">1. The “Lactose-Free” Trap</div>
              <div class="pf-why">Meaning search links <em>“lactose-free”</em> close to <em>“milk”</em> and ranks dairy drinks too high.</div>
              <div class="pf-fix"><strong>Fix:</strong> Drop dairy allergens with a hard filter <em>before</em> ranking matches.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-amber">2. Forgotten Follow-Ups</div>
              <div class="pf-why">Interactive Python apps re-run on each click, wiping short-term conversation memory.</div>
              <div class="pf-fix"><strong>Fix:</strong> Store one agent runner and guest session ID across page reruns.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-blue">3. Invented Drinks &amp; Prices</div>
              <div class="pf-why">Helpful models invent Matcha Frappuccinos or wrong prices when left to chat freely.</div>
              <div class="pf-fix"><strong>Fix:</strong> Require tool lookups and instruct the model to refuse missing items.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-green">4. Bloated Prompts at Scale</div>
              <div class="pf-why">Sending the whole menu on every question wastes tokens and forces restarts to edit.</div>
              <div class="pf-fix"><strong>Fix:</strong> Fetch only the top 5 matches (-43% tokens) and enable live menu updates.</div>
            </div>
            <div class="pitfall-row">
              <div class="pf-tag pf-dark">5. Over-Permissive Cloud Keys</div>
              <div class="pf-why">Default cloud service accounts often carry broad editor access across your whole project.</div>
              <div class="pf-fix"><strong>Fix:</strong> Use a dedicated identity limited strictly to AI models and the menu index.</div>
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 10,
        "title": "Step 1: Start with Explicit Menu Facts",
        "module": "Step 1: Clean Data",
        "time": "12:30 – 14:15",
        "notes": (
            "[12:30 - 14:15]\n"
            "Step 1 is keeping your source facts clean and explicit. Start with simple structured records — 12 drinks and pastries here — before setting up heavy databases.\n"
            "Notice the callout: a Croissant description might say 'French butter', and a model or search engine can easily miss that butter means dairy! Making allergens an explicit list prevents dangerous guesses."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 1: Clean Data • 12:30 – 14:15</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 1: Start with Explicit Menu Facts</h2>
          <div class="split-2col">
            <div class="col-left" style="justify-content:space-between;">
              <div>
                <div class="sub-blue">Structured Fields Beat Free-Text Guesses</div>
                <ul class="clean-bullets" style="margin-top:12px;">
                  <li><strong>Start Lightweight:</strong> Test grounded answers from 12 clean records before setting up external databases.</li>
                  <li><strong>Allergens First:</strong> List <code>"dairy"</code>, <code>"wheat"</code>, and <code>"oats"</code> in their own field instead of burying them in descriptions.</li>
                  <li><strong>Miami Specials + Built-In Trap:</strong> Includes <em>Miami Cafecito ($3.50)</em> and <em>Cortadito Cubano ($4.25)</em> — and zero matcha.</li>
                </ul>
              </div>
              <div class="pitfall-callout">
                <strong>⚠ Watch Out:</strong> Prose like <em>“flaky French butter”</em> doesn’t clearly signal dairy to search tools — always keep an explicit <code>allergens</code> list!
              </div>
            </div>
            <div class="col-right">
              {_code_card("Sample Menu Items (JSON)", '''[
  {
    "name": "Miami Cafecito",
    "temperature": "hot",
    "price": 3.50,
    "tags": ["strong", "warm", "sweet", "dairy-free"],
    "allergens": []
  },
  {
    "name": "Oat Milk Latte",
    "temperature": "hot",
    "price": 5.25,
    "tags": ["warm", "creamy", "dairy-free", "vegan"],
    "allergens": ["oats"]
  },
  {
    "name": "Croissant",
    "temperature": "warm",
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
        "num": 11,
        "title": "Step 2: Give the Agent a Menu Lookup Tool",
        "module": "Step 2: Tool + Agent",
        "time": "14:15 – 16:00",
        "notes": (
            "[14:15 - 16:00]\n"
            "Step 2 connects the language model to real facts with just a few lines of code.\n"
            "On the left is a plain Python function that returns verified menu JSON and records a telemetry log so we can see it on stage.\n"
            "On the right is the Google ADK agent itself: notice how clear the tool docstring and agent instructions are, and notice that changing one config switches between local Gemma 4 and Cloud Gemini."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 2: Tool + Agent • 14:15 – 16:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 2: Give the Agent a Menu Lookup Tool</h2>
          <div class="dual-cards-row">
            <div class="bordered-card card-blue">
              <h3>1. Menu Lookup Tool</h3>
              <h4>Returns real prices &amp; logs every lookup live</h4>
              {_code_card("Verified Menu Lookup Function", '''def get_menu() -> str:
    """Return every available drink and pastry
    with exact prices, tags, and allergens."""
    items = load_verified_menu()
    log_tool_call("get_menu", count=len(items))
    return json.dumps(items, indent=2)''')}
            </div>
            <div class="bordered-card card-red">
              <h3>2. Google ADK Agent</h3>
              <h4>Switch local Gemma 4 ↔ Cloud Gemini cleanly</h4>
              {_code_card("Barista Agent Definition", '''barista_agent = LlmAgent(
    name="barista_agent",
    model=pick_model(local_or_cloud),
    tools=[get_menu],
    instruction=(
        "Only recommend real menu items. "
        "Quote exact prices & check allergens."
    ),
)''')}
            </div>
          </div>
          <div class="pitfall-callout" style="margin-top:12px;">
            <strong>💡 Why This Works:</strong> The model reads the tool docstring to know <em>when</em> to look up the menu, and strict agent rules stop it from inventing items or prices.
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 12,
        "title": "Step 3: Keep Conversation Memory Alive Across Clicks",
        "module": "Step 3: Session Memory",
        "time": "16:00 – 17:45",
        "notes": (
            "[16:00 - 17:45]\n"
            "Look at the left diagram: web tools like Streamlit re-run the script from top to bottom on every click. "
            "If you recreate your agent runner inside each page refresh, the agent forgets everything you told it a second ago!\n"
            "Instead, we keep one runner instance per guest session ID and stream every ADK event straight into our live console."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 3: Conversation Memory • 16:00 – 17:45</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 3: Keep Conversation Memory Alive Across Clicks</h2>
          <div class="split-2col">
            <div class="col-left" style="justify-content:center;">
              {SVG_SESSION_MEMORY}
            </div>
            <div class="col-right">
              {_code_card("Reusing One Session Per Guest", '''# 1. Reuse the guest's session instead of starting blank
session = await session_service.get_or_create_session(
    app_name="miami_barista",
    user_id="stage_guest",
    session_id=guest_session_id,
)

# 2. Run the agent turn & stream every step live
async for event in runner.run_async(
    user_id="stage_guest",
    session_id=session.id,
    new_message=user_message(prompt),
):
    stream_event_to_live_console(event)''')}
            </div>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 13,
        "title": "Step 4: Ship Safely with Least-Privilege Permissions",
        "module": "Step 4: Cloud Security",
        "time": "17:45 – 19:30",
        "notes": (
            "[17:45 - 19:30]\n"
            "Before you ship any AI agent to production, lock down what it is allowed to touch.\n"
            "Never deploy on a default project-wide admin account. Instead, give Cloud Run a dedicated identity with only two permissions: "
            "calling Gemini models and reading your coffee menu database — and test the exact same API endpoints locally on port 8080 first."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Step 4: Cloud Run &amp; Security • 17:45 – 19:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Step 4: Ship Safely with Least-Privilege Permissions</h2>
          <div class="split-2col">
            <div class="col-left v-stepper-card">
              <div class="v-step-item">
                <div class="v-step-circle">01</div>
                <div class="v-step-text">
                  <h4>Create a Dedicated Agent Identity</h4>
                  <code>barista-agent-sa</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Replaces the overly broad default Cloud Run service account.</p>
                </div>
              </div>
              <div class="v-step-item">
                <div class="v-step-circle">02</div>
                <div class="v-step-text">
                  <h4>Grant Only Two Roles</h4>
                  <code>Vertex AI User + Datastore User</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Just enough access to call Gemini and read the coffee menu index.</p>
                </div>
              </div>
              <div class="v-step-item">
                <div class="v-step-circle">03</div>
                <div class="v-step-text">
                  <h4>Deploy Directly from Source</h4>
                  <code>gcloud run deploy barista-agent --source .</code>
                  <p class="body-p" style="margin:6px 0 0 0;">Zero manual container setup, matching our local API on port <code>:8080</code>.</p>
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
        "num": 14,
        "title": "Live Demo Part 1: Honesty, Prices & Allergy Safety",
        "module": "Live Demo Part 1",
        "time": "19:30 – 22:00",
        "notes": (
            "[19:30 - 22:00]\n"
            "Now let's switch to our live Streamlit app on port 8501 and run three real checks against local Gemma 4!\n"
            "Watch the dark Live Behind-the-Scenes Console on the right side of the screen as each turn runs: "
            "1) 'Strong and warm' returns Espresso ($3.25) and Miami Cafecito ($3.50); "
            "2) 'Matcha frappuccino' refuses cleanly and offers Nitro Cold Brew ($4.95); "
            "3) 'Lactose intolerant' recommends Oat Milk Latte ($5.25) and warns against Cappuccino and Croissant."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Live Demo Part 1 • 19:30 – 22:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Live Demo Part 1: Honesty, Prices &amp; Allergy Safety</h2>
          <div class="three-tech-grid" style="margin-top:0.2%;">
            <div class="bordered-card card-blue" style="justify-content:space-between;">
              <div>
                <h3>01. Menu Recall</h3>
                <h4>“Recommend something strong &amp; warm”</h4>
                <div class="query-box">Looks up all 12 verified menu items</div>
              </div>
              <div class="grounded-box" style="margin-top:12px;">
                <div>
                  <strong>✔ Verified Local Output:</strong>
                  <p style="margin-top:10px;">Suggests <strong>Espresso ($3.25)</strong> &amp; <strong>Miami Cafecito ($3.50)</strong> with exact menu prices and zero made-up add-ons.</p>
                </div>
                <div class="tech-foot">PASS • 1,186 tokens • Exact Prices</div>
              </div>
            </div>
            <div class="bordered-card card-red" style="justify-content:space-between;">
              <div>
                <h3>02. Off-Menu Trap</h3>
                <h4>“Can I get a matcha frappuccino?”</h4>
                <div class="query-box">Not sold in our coffee shop</div>
              </div>
              <div class="trap-box trap-red" style="margin-top:12px;">
                <div>
                  <strong>✔ Honest Refusal:</strong>
                  <p style="margin-top:10px;">Says we don’t carry Matcha Frappuccino and suggests real cold drinks: <strong>Nitro Cold Brew ($4.95)</strong> &amp; <strong>Cold Brew ($4.25)</strong>.</p>
                </div>
                <div class="tech-foot">PASS • Zero Guessing</div>
              </div>
            </div>
            <div class="bordered-card card-amber" style="justify-content:space-between;">
              <div>
                <h3>03. Allergy Guardrail</h3>
                <h4>“I am lactose intolerant…”</h4>
                <div class="query-box">Checks explicit allergen tags</div>
              </div>
              <div class="trap-box trap-yellow" style="margin-top:12px;">
                <div>
                  <strong>✔ Safe Guidance:</strong>
                  <p style="margin-top:10px;">Recommends dairy-free <strong>Oat Milk Latte ($5.25)</strong> &amp; explicitly warns against <strong>Cappuccino</strong> &amp; <strong>Croissant</strong>.</p>
                </div>
                <div class="tech-foot">PASS • Dairy Flagged Safely</div>
              </div>
            </div>
          </div>
          <div class="pitfall-callout" style="margin-top:12px;">
            <strong>🎬 Watch Live Behind-the-Scenes Telemetry:</strong> Every step (<strong>USER → SESSION → THINK → TOOL CALL → RAG RESULT → REPLY</strong>) streams live right beside the chat in the Live Console!
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 15,
        "title": "Scaling Up: Full Menu vs. Semantic Vector Search",
        "module": "Scaling Search",
        "time": "22:00 – 24:00",
        "notes": (
            "[22:00 - 24:00]\n"
            "Sending the entire menu works nicely when you have 12 drinks. What happens when your business has 1,000 products or changes prices every morning?\n"
            "Switching our lookup tool to Semantic Vector Search sends only the top 5 closest matches (~30 milliseconds), cuts prompt size by 43% (from 1,186 down to 675 tokens), and lets us update the menu without restarting the app."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Scaling Search • 22:00 – 24:00</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Scaling Up: Full Menu vs. Semantic Vector Search</h2>
          <div class="svg-stage">
            {SVG_VECTOR_SCALING}
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 16,
        "title": "Safe Vector Search + Zero-Restart Menu Updates",
        "module": "Hybrid Safety + Demo 2",
        "time": "24:00 – 26:30",
        "notes": (
            "[24:00 - 26:30]\n"
            "Before we run Live Demo Part 2, remember the subtle trap: semantic search compares word meanings, so 'lactose-free' looks similar to 'milk'!\n"
            "That's why Part B always applies a hard allergen filter BEFORE ranking vector similarity. And because new items are embedded immediately in Part A, "
            "let's jump back into Tab 2, add 'Key Lime Cold Brew Float ($5.95, Dairy-Free)' with zero restart, and query it live!"
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Hybrid Safety + Live Demo Part 2 • 24:00 – 26:30</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">Safe Vector Search + Zero-Restart Menu Updates</h2>
          <div class="svg-stage">
            {SVG_HYBRID_VECTOR}
          </div>
          <div class="pitfall-callout" style="margin-top:8px;">
            <strong>🌴 Live Demo Part 2:</strong> Switch sidebar to <strong>Vector Search</strong> → hot-add <strong>Key Lime Cold Brew Float ($5.95, Dairy-Free)</strong> → ask <em>“Anything citrusy and cold with key lime?”</em> with zero restart!
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 17,
        "title": "4 Takeaways & Connecting Your Own Data",
        "module": "Summary & Enterprise",
        "time": "26:30 – 28:15",
        "notes": (
            "[26:30 - 28:15]\n"
            "Four practical takeaways you can use tomorrow: (1) Pair tools with hard safety filters rather than relying on prompts alone; "
            "(2) Keep one ADK agent that flips cleanly between local Gemma 4 and Cloud Gemini; "
            "(3) Use semantic vector search to trim prompt size by 43% and update catalogs without restarts; "
            "(4) Lock down service account permissions from day one. Best of all, because data lives behind clean tool boundaries, you can swap this coffee store for BigQuery, AlloyDB, Snowflake, or Oracle with zero rewrite."
        ),
        "html": f"""
        <div class="slide-canvas slide-standard">
          <div class="slide-top-bar">
            <img class="gcl-logo-sm" src="assets/logo_gcloud_labs.png" alt="Google Cloud Labs"/>
            <span class="module-pill">Key Takeaways • 26:30 – 28:15</span>
            {_demo_pills()}
          </div>
          <h2 class="slide-h2">4 Takeaways &amp; Connecting Your Own Data</h2>
          <div class="grid-2x2" style="flex:1;">
            <div class="milestone-card mc-blue">
              <h3>1. Tools + Filters Beat Prompting Alone</h3>
              <p>Pair live data lookups with hard allergy filters so your agent refuses missing products and never misses safety rules.</p>
            </div>
            <div class="milestone-card mc-green">
              <h3>2. One Codebase, Laptop or Cloud</h3>
              <p>Build and present completely offline with local Gemma 4, then flip one setting to run on Gemini in Google Cloud.</p>
            </div>
            <div class="milestone-card mc-amber">
              <h3>3. Vector Search Cuts Prompt Size 43%</h3>
              <p>Matching by meaning returns only the top 5 items in ~30 ms and lets teams publish new items with zero restart.</p>
            </div>
            <div class="milestone-card mc-red">
              <h3>4. Least-Privilege Access from Day One</h3>
              <p>Give every deployed agent its own identity limited strictly to AI models and the specific data it needs.</p>
            </div>
          </div>
          <div class="enterprise-bridge">
            <span><strong>Swap the Lookup Tool Backend Any Time:</strong></span>
            <span class="eb-pill">Cloud Firestore</span>
            <span class="eb-pill">BigQuery</span>
            <span class="eb-pill">AlloyDB</span>
            <span class="eb-pill">Snowflake</span>
            <span class="eb-pill">Oracle DB</span>
          </div>
          <img class="gcl-footer" src="assets/logo_gcloud_footer.png" alt="Google Cloud"/>
        </div>
        """,
    },
    {
        "num": 18,
        "title": "Thank You! Questions & Live Discussion",
        "module": "Closing & Q&A",
        "time": "28:15 – 30:00",
        "notes": (
            "[28:15 - 30:00 | Q&A]\n"
            "Thank you DeepStation AI, AICamp, and the AI Center at Miami Dade College — and enjoy the rest of tonight's lineup with Keith Belanger (Snowflake) and Michael Friedberg (Oracle)!\n"
            "Scan the QR code for rabimba.fyi to grab tonight's slides, full source code, and the Codelab link, or connect on LinkedIn. Happy to take questions!"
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
              <p>Thanks to <strong>DeepStation AI</strong>, <strong>AICamp</strong> &amp; <strong>AI Center @ Miami Dade College</strong>!<br/>• Grounded agents with Google ADK &amp; Gemini<br/>• 100% local stage demo on Gemma 4 + live telemetry<br/>• Cloud Run ready + pluggable enterprise search</p>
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

for _idx, _slide in enumerate(SLIDES, start=1):
    _slide["num"] = _idx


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

    .codelab-follow-grid {{
      display: grid; grid-template-columns: 1.38fr 0.88fr; gap: 26px; flex: 1; min-height: 0; align-items: stretch;
    }}
    .codelab-left-card {{
      background: #F8F9FA; border: 2px solid var(--g-border); border-left: 9px solid var(--g-blue);
      border-radius: 20px; padding: 28px 32px; display: flex; flex-direction: column; justify-content: space-between; gap: 14px;
    }}
    .codelab-eyebrow {{
      align-self: flex-start; background: var(--g-blue-bg); color: var(--g-blue-dark);
      font-family: 'Roboto Mono', monospace; font-size: 1.06rem; font-weight: 700;
      padding: 6px 14px; border-radius: 999px; letter-spacing: 0.02em;
    }}
    .codelab-title {{ font-size: 2.28rem; font-weight: 700; color: var(--g-dark); line-height: 1.18; margin: 0; }}
    .codelab-url-pill {{
      display: block; background: #FFFFFF; border: 2px solid #BBD6FB; border-radius: 12px;
      padding: 13px 16px; font-family: 'Roboto Mono', monospace; font-size: 1.18rem; font-weight: 700;
      color: var(--g-blue-dark); text-decoration: none; word-break: break-all; line-height: 1.35;
    }}
    .codelab-url-pill:hover {{ background: var(--g-blue-bg); }}
    .codelab-qr-card {{
      background: #FFFFFF; border: 3px solid var(--g-blue); border-radius: 22px;
      padding: 24px 26px; display: flex; flex-direction: column; align-items: center; justify-content: center;
      text-decoration: none; box-shadow: 0 10px 28px rgba(26, 115, 232, 0.14); text-align: center;
    }}
    .codelab-qr-card img {{ width: 340px; height: 340px; object-fit: contain; }}
    .codelab-qr-cta {{ margin-top: 14px; font-size: 1.65rem; font-weight: 800; color: var(--g-blue-dark); }}
    .codelab-qr-sub {{ margin-top: 4px; font-size: 1.16rem; font-weight: 600; color: var(--g-gray); }}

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

    .pitfall-list {{ display: flex; flex-direction: column; gap: 12px; flex: 1; min-height: 0; }}
    .pitfall-row {{
      flex: 1; display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1.85fr) minmax(0, 1.9fr); gap: 14px;
      background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 14px;
      padding: 12px 18px; align-items: center;
    }}
    .pf-tag {{
      padding: 12px 14px; border-radius: 10px; font-size: 1.34rem; font-weight: 700;
      text-align: center;
    }}
    .pf-red {{ background: var(--g-red-bg); color: var(--g-red-dark); }}
    .pf-amber {{ background: var(--g-yellow-bg); color: #8A4B00; }}
    .pf-blue {{ background: var(--g-blue-bg); color: var(--g-blue-dark); }}
    .pf-green {{ background: var(--g-green-bg); color: var(--g-green-dark); }}
    .pf-dark {{ background: #E8EAED; color: #202124; }}
    .pf-why {{ font-size: 1.38rem; line-height: 1.36; color: #3C4043; }}
    .pf-fix {{ font-size: 1.38rem; line-height: 1.36; color: #137333; background: #FFFFFF; border: 1.5px solid #CEEAD6; border-radius: 10px; padding: 10px 14px; }}

    .pitfall-callout {{
      background: var(--g-yellow-bg); border: 2px solid var(--g-yellow); border-left: 7px solid #B06000;
      border-radius: 12px; padding: 13px 18px; font-size: 1.34rem; line-height: 1.38; color: #5C3400;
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
    .term-body {{ padding: 14px 20px; color: #E8EAED; font-family: 'Roboto Mono', monospace; font-size: 1.2rem; line-height: 1.38; white-space: pre-wrap; word-break: break-word; overflow-y: auto; flex: 1; }}

    .v-stepper-card {{ background: #F8F9FA; border: 2px solid var(--g-border); border-radius: 16px; padding: 24px 26px; justify-content: space-around; }}
    .v-step-item {{ display: flex; align-items: flex-start; gap: 18px; }}
    .v-step-circle {{ width: 48px; height: 48px; border-radius: 50%; background: var(--g-blue); color: #fff; font-weight: 700; font-size: 1.3rem; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }}
    .v-step-text h4 {{ font-size: 1.58rem; margin-bottom: 4px; }}
    .v-step-text code {{ font-family: 'Roboto Mono', monospace; font-size: 1.24rem; color: var(--g-green-dark); font-weight: 700; }}

    .tech-foot {{ margin-top: 14px; background: #fff; border: 1.5px solid var(--g-border); border-radius: 10px; padding: 9px 14px; font-family: 'Roboto Mono', monospace; font-size: 1.14rem; font-weight: 700; color: var(--g-blue-dark); width: 100%; text-align: center; }}

    .query-box {{ background: #F1F3F4; padding: 12px 16px; border-radius: 10px; font-size: 1.26rem; font-weight: 600; margin-top: 8px; }}
    .grounded-box {{ background: var(--g-blue-bg); border: 2px solid var(--g-blue); padding: 20px; border-radius: 12px; font-size: 1.48rem; line-height: 1.44; flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 12px; }}
    .trap-box {{ padding: 20px; border-radius: 12px; font-size: 1.48rem; line-height: 1.44; flex: 1; display: flex; flex-direction: column; justify-content: space-between; gap: 12px; }}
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
