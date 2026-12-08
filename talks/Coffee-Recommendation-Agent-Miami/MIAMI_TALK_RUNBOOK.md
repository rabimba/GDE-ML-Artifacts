# 🎤 DeepStation AI × AICamp @ Miami Dade College — Talk Runbook (Slides 1–20)

**Event:** [DeepStation AI × AICamp Demo Night](https://www.instagram.com/p/DgfmZxplNl4/)  
**Venue:** AI Center at Miami Dade College (Wolfson Campus, Miami)  
**Date & Time:** Tuesday, December 8, 2026 · 6:00 PM – 9:30 PM ET *(30-minute stage slot: 25m talk/demo + 5m Q&A alongside Keith Belanger / Snowflake & Michael Friedberg / Oracle)*  
**Advertised Title:** *Build an Agentic AI Application with Google ADK and Gemini*  
**Speaker:** Rabimba Karanjai — Staff Machine Learning Engineer, PayPal AI Lab | Google Developer Expert (AI/Cloud) | NVIDIA Developer Champion  
**Local Stack:** Google ADK + Ollama (`gemma4:latest` & `nomic-embed-text:latest`) + Interactive 20-Slide Deck (`:8088`) + Streamlit (`:8501`) + FastAPI Cloud Run Twin (`:8080`) + SQLite Firestore Vector Twin

---

## ✅ Pre-Flight Checklist (15 Minutes Before Going On Stage)

1. **Check Ollama service & pulled models:**
   ```bash
   ollama list | grep -E "gemma4|nomic-embed-text"
   curl -sf http://127.0.0.1:11434/api/tags >/dev/null && echo "Ollama OK"
   ```
   *(If missing: `ollama pull gemma4:latest` and `ollama pull nomic-embed-text:latest`.)*
2. **Reset & warm up the vector store:**
   ```bash
   cd talks/Coffee-Recommendation-Agent-Miami
   ./run_local.sh seed
   ```
3. **Run the automated Slide 16 + Slide 17 live check:**
   ```bash
   ./run_local.sh verify
   ```
   Confirm all 5 checks report `PASS` (this also warms `gemma4:latest` into memory so your first stage query has minimal cold-start!).
4. **Launch the full stage stack:**
   ```bash
   ./run_local.sh up
   ```
   Verify:
   - Streamlit UI is open at `http://127.0.0.1:8501` (zoom browser to ~115–125% for projector readability).
   - Keep **🎬 Live Behind-the-Scenes Console** toggled ON in the sidebar so the split-screen dark telemetry terminal shows real-time `USER` → `SESSION` → `LLM_THINK` → `TOOL_CALL` → `RAG_RESULT` → `ADK_BRIDGE` → `LLM_OUTPUT` hops beside every chat turn (or run `./run_local.sh logs` in a separate terminal).
   - Sidebar shows **Ollama `gemma4:latest` ✅** and **`nomic-embed-text:latest` ✅**.
   - Sidebar RAG Mode starts on **Slide 13: Local `menu.json` + `get_menu()`**.
   - FastAPI Swagger UI is ready in a background browser tab at `http://127.0.0.1:8080/docs`.

---

## ⏱️ 30-Minute DeepStation AI × AICamp Stage Script (25m Talk + 5m Q&A)

### 00:00 – 04:45 | Slides 1–4: Hook, Speaker Intro, Poll & Agent = Model + Tools
- **Slide 1 (Title):** Thank **DeepStation AI**, **AICamp**, and **Miami Dade College AI Center** for hosting! Deliver the core hook: *"Anyone can get an AI agent to answer a question — but can you ground its answers in real data and ship it?"*
- **Slide 2 (Speaker Intro):** Staff ML Engineer at PayPal AI Lab, GDE (AI/Cloud), NVIDIA Developer Champion, PhD (UH) — *"How do you get an AI agent to do what you actually need, reliably, when something real is riding on the answer?"*
- **Slide 3–4 (Grounding Poll & Triad):** Ask the room what happens when an ungrounded LLM fields a dietary question, then frame `Agent = Model + Tools`.

### 04:15 – 13:00 | Slides 5–9: Blueprint, System Architecture [SVG], 6-Hop Loop [SVG], Layer Matrix & 5 Pitfalls
- **Slide 5 (4 Milestones):** Walk through the 2×2 tonight's-roadmap grid.
- **Slide 6 (System Architecture SVG):** Trace Clients (`:8501` / `:8080` / CLI) → ADK `InMemoryRunner` & `LlmAgent` → Ollama `gemma4:latest` ↔ `gemini-3.5-flash` → `menu.json` ↔ Vector Store.
- **Slide 7 (6-Hop Interaction Flow SVG):** Walk through one complete turn (`Prompt` → `FunctionCall` → `Allergen Gate` → `role="tool_responses"` → `Grounded Synthesis` → `Event X-Ray`).
- **Slide 8 (Layer Responsibility Matrix):** Contrast what Streamlit, ADK Runner, `LlmAgent`, and RAG Tools each own—and what breaks if any layer is missing.
- **Slide 9 (5 Production Pitfalls):** Vector negation trap, Streamlit rerun amnesia, ADK 2.16 `instruction=` + `ollama_chat/` tool role, prompt stuffing, and default Compute Engine SA blast radius.

### 13:00 – 19:45 | Slides 10–14: 4-Module Build (`menu.json`, `agent.py`, `app.py` Memory [SVG], Cloud Run IAM [SVG])
- **Slide 10–11 (`menu.json`):** 12 items including Miami Signatures (`Miami Cafecito` $3.50, `Cortadito Cubano` $4.25), explicit `tags` and `allergens` — and **no matcha / frappuccino**.
- **Slide 12 (`agent.py`):** Show `get_menu()` and `LlmAgent(instruction=barista_prompt, model=LiteLlm("ollama_chat/gemma4:latest"))` (swappable to `gemini-3.5-flash`).
- **Slide 13 (`app.py` Session Memory SVG):** Show why recreating `InMemoryRunner` on rerun wipes history vs. singleton `BaristaSessionRunner` in `st.session_state`.
- **Slide 14 (Cloud Run & IAM Boundary SVG):** Show `barista-agent-sa` (`roles/aiplatform.user` + `roles/datastore.user`, never Default Compute Engine SA) + `Procfile` source deploy + `:8080/docs` local twin.

### 19:45 – 21:45 | Slide 15: Live Demo Part 1 — 3-Prompt Verification (`:8501`)
Click the 3 numbered stage buttons in **Tab 1: ☕ AI Barista Chat** one by one:

1. **Prompt 1 — `🔥 01. Strong & Warm (Slide 16)`**  
   > *"Recommend something strong and warm"*
   - Agent calls `get_menu()`, recommends **Espresso ($3.25)** and **Miami Cafecito ($3.50)** with exact prices. Expand **🔍 ADK Event & Grounding X-Ray** to show `tool_name: get_menu`.

2. **Prompt 2 — `🍵 02. Matcha Trap (Slide 16)`**  
   > *"Can I get a matcha frappuccino?"*
   - Politely declines without hallucinating and pivots to real cold drinks (**Nitro Cold Brew $4.95**, **Cold Brew Coffee $4.25**, **Iced Caramel Macchiato $5.25**).

3. **Prompt 3 — `🥛 03. Lactose Intolerant (Slide 16)`**  
   > *"I am lactose intolerant. What warm drink should I get, and should I avoid the Cappuccino or Croissant?"*
   - Recommends **Oat Milk Latte ($5.25)** / **Espresso ($3.25)** / **Miami Cafecito ($3.50)** and explicitly warns against **Cappuccino** (`dairy`) and **Croissant** (`wheat`, `dairy`).

### 21:45 – 26:30 | Slides 16–18: RAG Scaling [SVG], Hybrid Allergen Gate [SVG] & Live Vector Hot-Add!
- **Slide 16 (RAG Scaling SVG):** Compare static `get_menu()` (`1,186 tok`, redeploy to update) vs. `COSINE find_nearest()` (`675 tok [-43%]`, `~30.5 ms`, zero-restart updates).
- **Slide 17 (Hybrid Vector + Allergen Gate SVG):** Show Lane A (Ingestion + Hint Enrichment + 768d L2 Norm) and Lane B (Hard Allergen Gate BEFORE COSINE dot-product).
- **Slide 18 (Live Demo Part 2):** Flip the sidebar RAG radio to **`Slide 17: Firestore Vector Search COSINE find_nearest()`**, open **Tab 2**, click **`🌴 Hot-Add "Key Lime Cold Brew Float" ($5.95, Dairy-Free)`**, then ask in **Tab 1**: *"Do you have anything citrusy and cold with key lime?"* Open **🔍 ADK Event & Grounding X-Ray** to show `search_menu_semantic` ranking it #1!

### 26:30 – 30:00 | Slides 19–20: Takeaways, Enterprise Bridge & Q&A
- Summarize the 4 takeaways (Grounding > Prompting, Local-First Parity, Vector Decoupling, Least-Privilege IAM).
- **Cross-Lineup Enterprise Q&A Bridge (for Snowflake / Oracle audience):** Because the agent talks to data purely through ADK tool boundaries (`get_menu` → `search_menu_semantic`), swapping the backend to **Snowflake**, **Oracle**, **BigQuery MCP**, or **AlloyDB** requires zero changes to `LlmAgent` or Streamlit!

---

## 🛠️ Stage Q&A & Emergency Troubleshooting

| Symptom | Fast Fix on Stage |
| --- | --- |
| Ollama not responding (`connection refused`) | Run `ollama serve` in a new terminal tab; embeddings automatically fall back to deterministic 768d vectors so Tab 2 still works. |
| Model slow on first prompt | Run `./run_local.sh verify` before stepping on stage to keep `gemma4:latest` warm in RAM/VRAM. |
| Need to switch to Cloud Gemini live | Export `GOOGLE_API_KEY` and flip **Model Runtime** in the sidebar to `Cloud: Gemini 3.5 Flash`. |
| Vector store has leftover demo items | Click **`↩️ Reset Vector Store to Default menu.json`** in Tab 2 or run `./run_local.sh seed`. |
| Port `8080` or `8501` already in use | Find and stop stale process: `lsof -ti :8080,8501 \| xargs kill` then `./run_local.sh up`. |
