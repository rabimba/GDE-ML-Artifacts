# 🎤 DeepStation AI × AICamp @ Miami Dade College — Talk Runbook (Slides 1–18)

**Event:** [DeepStation AI × AICamp Demo Night](https://www.instagram.com/p/DgfmZxplNl4/)  
**Official Google Codelab:** [Deploy a RAG AI Agent in Streamlit using Google ADK and Cloud Run](https://codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run)  
**Venue:** AI Center at Miami Dade College (Wolfson Campus, Miami)  
**Date & Time:** Tuesday, December 8, 2026 · 6:00 PM – 9:30 PM ET *(30-minute stage slot: 25m talk/demo + 5m Q&A alongside Keith Belanger / Snowflake & Michael Friedberg / Oracle)*  
**Advertised Title:** *Build an Agentic AI Application with Google ADK and Gemini*  
**Speaker:** Rabimba Karanjai — Staff Machine Learning Engineer, PayPal AI Lab | Google Developer Expert (AI/Cloud) | NVIDIA Developer Champion  
**Local Stack:** Google ADK + Ollama (`gemma4:latest` & `nomic-embed-text:latest`) + Interactive 18-Slide Deck (`:8088`) + Streamlit (`:8501`) + FastAPI Cloud Run Twin (`:8080`) + SQLite Firestore Vector Twin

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
3. **Run the automated verification checks:**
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
   - Sidebar shows **Ollama `gemma4:latest` ✅** and **`nomic-embed-text:latest` ✅**.
   - Sidebar RAG Mode starts on **Slide 13: Local `menu.json` + `get_menu()`**.
   - FastAPI Swagger UI is ready in a background browser tab at `http://127.0.0.1:8080/docs`.

---

## 📡 How to View & Show Live Behind-the-Scenes Telemetry

Use any of these three live views to let the audience watch every model decision, tool call, menu payload, and timing metric in real time:

1. **Split-Screen Live Console inside Streamlit (`http://127.0.0.1:8501`)** *(Best on projector)*
   - Open **Tab 1: ☕ AI Barista Chat**.
   - Keep **`🎬 Live Behind-the-Scenes Console`** checked **ON** in the left sidebar (it is enabled by default).
   - The right half of the screen displays a live dark terminal showing each hop as it runs: `USER` → `SESSION` → `LLM_THINK` → `TOOL_CALL` → `RAG_RESULT` (cosine similarity scores + token savings) → `ADK_BRIDGE` → `LLM_OUTPUT`.
   - Expand **`🔍 ADK Event & Grounding X-Ray`** directly beneath any assistant message or **`📦 Latest Turn Raw Tool Payload & ADK Events`** below the console to show raw returned items and latency.
2. **Colorized Terminal Tailer (Side-by-Side Window)**
   ```bash
   cd talks/Coffee-Recommendation-Agent-Miami
   ./run_local.sh logs   # or: make logs
   ```
   - Streams `.data/live_behind_the_scenes.jsonl` with color-coded timestamps across Streamlit, CLI, and FastAPI queries.
3. **REST Telemetry Feed (`http://127.0.0.1:8080`)**
   - `GET http://127.0.0.1:8080/api/logs/recent` returns the latest structured telemetry events as JSON (also inspectable interactively at `http://127.0.0.1:8080/docs`).

---

## ⏱️ 30-Minute DeepStation AI × AICamp Stage Script (25m Talk + 5m Q&A)

### 00:00 – 06:30 | Slides 1–6: Hook, Speaker Intro, Codelab QR, Poll & Game Plan
- **Slide 1 (Title):** Thank **DeepStation AI**, **AICamp**, and **Miami Dade College AI Center** for hosting! Deliver the hook: *"Anyone can get an AI chatbot to sound confident — how do you connect it to real facts and ship it?"*
- **Slide 2 (Speaker Intro):** Staff ML Engineer at PayPal AI Lab, GDE (AI/Cloud), NVIDIA Developer Champion, PhD (UH).
- **Slide 3 (Follow Along QR — Official Google Codelab):** Pause briefly so attendees can scan the QR code to open *Deploy a RAG AI Agent in Streamlit using Google ADK and Cloud Run*.
- **Slide 4 (Audience Poll):** Ask the room what happens when an ungrounded chatbot guesses your menu and allergies.
- **Slide 5 (Core Mental Model):** Frame **Agent = Model + Tools**.
- **Slide 6 (4-Step Game Plan):** Walk through Clean Menu Facts → Trusted Menu Tool → Conversation Memory + Live Telemetry → Safe Cloud & Scale.

### 06:30 – 12:30 | Slides 7–9: System Overview, 6-Step Turn Flow & 5 Real-World Traps
- **Slide 7 (System Overview SVG):** Trace Customer Apps (`:8501` / `:8080` / Automated Checks) → Agent Brain (Google ADK) → Trusted Menu Data → AI Model Switch (Local Gemma 4 ↔ Cloud Gemini).
- **Slide 8 (6 Steps to a Verified Answer SVG):** Follow *"Lactose intolerant, warm drink?"* from Customer Asks → Model Tool Request → Allergen Gate → Verified Facts → Grounded Answer → Live Console.
- **Slide 9 (5 Real-World Traps):** Lactose-free negation trap, web rerun amnesia, invented menu items, bloated prompts at scale, and over-permissive cloud keys.

### 12:30 – 19:30 | Slides 10–13: 4-Step Implementation
- **Slide 10 (Step 1 — Explicit Menu Facts):** 12 items including Miami Signatures (`Miami Cafecito` $3.50, `Cortadito Cubano` $4.25), explicit allergens, and zero matcha.
- **Slide 11 (Step 2 — Menu Lookup Tool & ADK Agent):** Show how a clear docstring guides the model and agent instructions lock in real prices and allergy warnings.
- **Slide 12 (Step 3 — Conversation Memory SVG):** Explain why keeping one runner & session per guest preserves multi-turn context across web reruns.
- **Slide 13 (Step 4 — Cloud Security & IAM SVG):** Dedicated `barista-agent-sa` (`Vertex AI User` + `Datastore User`, blocking project-wide Editor rights) + local API parity on `:8080`.

### 19:30 – 22:00 | Slide 14: Live Demo Part 1 — 3-Prompt Verification (`:8501`)
Click the 3 numbered stage buttons in **Tab 1: ☕ AI Barista Chat** while watching the **Live Behind-the-Scenes Console**:

1. **Prompt 1 — `🔥 01. Strong & Warm`**  
   > *"Recommend something strong and warm"*
   - Recommends **Espresso ($3.25)** and **Miami Cafecito ($3.50)** with exact prices. Expand **🔍 ADK Event & Grounding X-Ray** to show the menu lookup.

2. **Prompt 2 — `🍵 02. Matcha Trap`**  
   > *"Can I get a matcha frappuccino?"*
   - Politely refuses without guessing and pivots to real cold drinks (**Nitro Cold Brew $4.95**, **Cold Brew Coffee $4.25**, **Iced Caramel Macchiato $5.25**).

3. **Prompt 3 — `🥛 03. Lactose Intolerant`**  
   > *"I am lactose intolerant. What warm drink should I get, and should I avoid the Cappuccino or Croissant?"*
   - Recommends **Oat Milk Latte ($5.25)** / **Espresso ($3.25)** / **Miami Cafecito ($3.50)** and explicitly warns against **Cappuccino** (`dairy`) and **Croissant** (`wheat`, `dairy`).

### 22:00 – 26:30 | Slides 15–16: Scaling Vector Search + Safe Live Hot-Add
- **Slide 15 (Scaling Up SVG):** Full-menu lookup (`1,186 tok`, redeploy on edit) vs. Semantic Vector Search (`675 tok [-43%]`, `~30.5 ms`, instant menu updates).
- **Slide 16 (Safe Vector Search + Live Demo Part 2 SVG):** Explain the hard allergen filter BEFORE similarity ranking, flip the sidebar RAG toggle to **Vector Search**, hot-add **`Key Lime Cold Brew Float ($5.95, Dairy-Free)`** in **Tab 2**, and ask in **Tab 1**: *"Do you have anything citrusy and cold with key lime?"* Watch the Live Console rank it #1 with zero restart!

### 26:30 – 30:00 | Slides 17–18: Takeaways, Enterprise Data Bridge & Q&A
- **Slide 17:** Summarize the 4 takeaways and note that swapping the lookup tool backend connects the exact same ADK agent to **Cloud Firestore**, **BigQuery**, **AlloyDB**, **Snowflake**, or **Oracle DB**.
- **Slide 18 (Thank You & Q&A):** Display `rabimba.fyi` and LinkedIn QRs for slides, source code, and Q&A.

---

## 🛠️ Stage Q&A & Emergency Troubleshooting

| Symptom | Fast Fix on Stage |
| --- | --- |
| Ollama not responding (`connection refused`) | Run `ollama serve` in a new terminal tab; embeddings automatically fall back to deterministic 768d vectors so Tab 2 still works. |
| Model slow on first prompt | Run `./run_local.sh verify` before stepping on stage to keep `gemma4:latest` warm in RAM/VRAM. |
| Need to switch to Cloud Gemini live | Export `GOOGLE_API_KEY` and flip **Model Runtime** in the sidebar to `Cloud: Gemini 3.5 Flash`. |
| Vector store has leftover demo items | Click **`↩️ Reset Vector Store to Default menu.json`** in Tab 2 or run `./run_local.sh seed`. |
| Port `8080` or `8501` already in use | Find and stop stale process: `lsof -ti :8080,8501 \| xargs kill` then `./run_local.sh up`. |
