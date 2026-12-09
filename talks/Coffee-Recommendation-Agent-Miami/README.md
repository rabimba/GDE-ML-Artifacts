# ☕ Coffee Recommendation Agent — Miami Edition

A complete **local-first + Cloud Run ready** AI Barista agent built with **Google ADK**, **Ollama (`gemma4:latest` + `nomic-embed-text:latest`)**, **Streamlit**, **FastAPI**, and a **local SQLite Firestore Vector Search twin** — with seamless override to **Gemini (`gemini-3.5-flash`)** and **Google Cloud Run**.

Built for Rabimba Karanjai's **DeepStation AI × AICamp** talk at the **AI Center at Miami Dade College** (Tuesday, Dec 8, 2026 · 6:00–9:30 PM ET — [event announcement](https://www.instagram.com/p/DgfmZxplNl4/)): **"Build an Agentic AI Application with Google ADK and Gemini"** (18-slide deck, based on the official Google Codelab [*Deploy a RAG AI Agent in Streamlit using Google ADK and Cloud Run*](https://codelabs.developers.google.com/codelabs/cloud-run/build-streamlit-rag-agent-google-adk-cloud-run)).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    User["👤 Guest / Stage Presenter"] --> UI["☕ Streamlit Stage UI\napp.py (:8501)"]
    User --> CLI["⌨️ CLI & Slide Verifier\ncli.py"]
    User --> API["⚡ FastAPI Cloud Run Twin\ncloud_run_local_api.py (:8080)"]

    UI --> Runner["🧠 BaristaSessionRunner\nGoogle ADK InMemoryRunner"]
    CLI --> Runner
    API --> Runner

    Runner -->|"BARISTA_LLM_PROVIDER=ollama"| Gemma["🦙 Ollama gemma4:latest\n(via LiteLlm)"]
    Runner -->|"BARISTA_LLM_PROVIDER=gemini"| Gemini["✨ Gemini 3.5 Flash\n(Vertex / Google AI)"]

    Runner -->|"Slide 13: json_tool"| GetMenu["📄 get_menu()\nmenu.json (12 items)"]
    Runner -->|"Slide 17: vector_search"| SearchVec["🧭 search_menu_semantic()\nCOSINE find_nearest()"]

    SearchVec --> Embed["🔢 EmbeddingService\nnomic-embed-text:latest (768d)"]
    SearchVec --> Twin[("🗄️ LocalFirestoreVectorStore\n.data/firestore_twin.db")]
    API -->|"POST /api/menu/items\nZero-Restart Hot-Add"| Twin
```

---

## ⚡ Quickstart (One Command)

```bash
cd talks/Coffee-Recommendation-Agent-Miami

# 1. Create virtualenv & install dependencies (if .venv not already present)
make setup

# 2. Pull local Ollama models (for offline/stage reliability)
ollama pull gemma4:latest
ollama pull nomic-embed-text:latest

# 3. Launch everything: checks Ollama, seeds embeddings, starts FastAPI (:8080) + Streamlit (:8501)
./run_local.sh up
```

Open:
- **Streamlit Stage UI**: http://127.0.0.1:8501
- **FastAPI Cloud Run Twin Docs**: http://127.0.0.1:8080/docs

### Useful Subcommands & Make Targets

| Command | Description |
| --- | --- |
| `./run_local.sh up` | Check Ollama, seed `.data/firestore_twin.db` if missing, run FastAPI (`:8080`) + Streamlit (`:8501`) |
| `./run_local.sh ui` / `make run` | Run Streamlit UI only on `:8501` |
| `./run_local.sh api` / `make api` | Run FastAPI Cloud Run twin only on `:8080` |
| `./run_local.sh cli --query "..."` | Run a single prompt through ADK from the CLI |
| `./run_local.sh verify` / `make verify` | Run all 5 live Slide 16 & Slide 17 verification checks (`cli.py --verify-slides`) |
| `./run_local.sh seed` / `make seed` | Force re-seed `menu.json` embeddings into `.data/firestore_twin.db` |
| `make test` | Run `pytest tests -v` |
| `make deploy-dry-run` | Preview Slide 15 IAM & Cloud Run source-based deployment commands |

---

## 🗺️ Slide-to-Code Mapping (Slides 1–18)

| Slides | Topic | Implementation File(s) |
| --- | --- | --- |
| **Slides 1–3** | Cover, speaker intro & official Google Codelab QR | [`slides/generate_slides.py`](slides/generate_slides.py), [`index.html`](index.html) |
| **Slides 4–6** | Grounding poll, `Agent = Model + Tools`, and 4-step game plan | [`README.md`](README.md), [`slides/generate_slides.py`](slides/generate_slides.py) |
| **Slides 7–9** | System overview, 6-step turn flow & 5 real-world traps | [`agent.py`](agent.py), [`barista_stack/runner.py`](barista_stack/runner.py), [`cloud_run_local_api.py`](cloud_run_local_api.py) |
| **Slide 10** | Step 1: Structured menu schema & explicit allergen facts | [`menu.json`](menu.json), [`barista_stack/menu_loader.py`](barista_stack/menu_loader.py) |
| **Slide 11** | Step 2: Menu lookup tool & ADK `LlmAgent` (Gemma 4 ↔ Gemini) | [`barista_stack/tools.py`](barista_stack/tools.py), [`agent.py`](agent.py) |
| **Slide 12** | Step 3: Persistent guest sessions & live telemetry console | [`app.py`](app.py), [`barista_stack/runner.py`](barista_stack/runner.py), [`barista_stack/live_logs.py`](barista_stack/live_logs.py) |
| **Slide 13** | Step 4: Cloud Run source build (`Procfile`) & least-privilege IAM | [`Procfile`](Procfile), [`requirements.txt`](requirements.txt), [`deploy/source-based-build.sh`](deploy/source-based-build.sh) |
| **Slide 14** | Live Demo Part 1: Honesty, exact prices & allergy safety | [`cli.py`](cli.py), [`app.py`](app.py) |
| **Slides 15–16** | Vector search scaling (`-43%` tokens), hard allergen gate & zero-restart hot-add | [`barista_stack/embeddings.py`](barista_stack/embeddings.py), [`barista_stack/firestore_twin.py`](barista_stack/firestore_twin.py), [`barista_stack/seed_embeddings.py`](barista_stack/seed_embeddings.py) |
| **Slides 17–18** | Takeaways, enterprise data bridge, `rabimba.fyi` QR & Q&A | [`tests/`](tests/), [`MIAMI_TALK_RUNBOOK.md`](MIAMI_TALK_RUNBOOK.md) |

---

## 🌐 FastAPI Cloud Run Twin Endpoints (`:8080`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Runtime health, Ollama model availability, and vector store item count |
| `GET` | `/api/menu` | Return canonical items from `menu.json` |
| `POST` | `/api/menu/items` | Hot-add/upsert a `MenuItem` into `.data/firestore_twin.db` with zero restart (Slide 17) |
| `POST` | `/api/menu/reset` | Reset the vector store back to the 12 default items in `menu.json` |
| `POST` | `/api/vector-search` | Run `LocalFirestoreVectorStore.find_nearest()` with cosine scores & allergen filters |
| `POST` | `/api/chat` | Execute a turn via `BaristaSessionRunner` and return `TurnTelemetry` |
| `GET` | `/api/cloud-run-manifest` | Inspect the Slide 15 Cloud Run + IAM deployment specification |

Example Slide 17 hot-add via `curl` (no container restart required):

```bash
curl -X POST http://127.0.0.1:8080/api/menu/items \
  -H "Content-Type: application/json" \
  -d '{
    "id": "key-lime-cold-brew-float",
    "name": "Key Lime Cold Brew Float",
    "category": "Miami Signatures",
    "temperature": "iced",
    "description": "Slow-steeped cold brew topped with key lime coconut sorbet—tangy, refreshing, and 100% dairy-free.",
    "price": 5.95,
    "tags": ["cold", "refreshing", "miami", "citrus", "dairy-free", "lactose-free", "vegan"],
    "allergens": []
  }'
```

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env` to customize settings:

```bash
cp .env.example .env
```

- **Local default**: `BARISTA_LLM_PROVIDER=ollama`, `OLLAMA_API_BASE=http://127.0.0.1:11434`, `BARISTA_OLLAMA_MODEL=ollama_chat/gemma4:latest`, `BARISTA_EMBEDDING_PROVIDER=ollama`, `BARISTA_OLLAMA_EMBED_MODEL=nomic-embed-text:latest`, `BARISTA_RAG_MODE=json_tool`.
- **Cloud override**: Set `GOOGLE_API_KEY` and `BARISTA_LLM_PROVIDER=gemini` (defaults to `BARISTA_GEMINI_MODEL=gemini-3.5-flash`), plus `FIRESTORE_PROJECT_ID` and `FIRESTORE_COLLECTION=coffee_menu`.

---

## 🧪 Testing & Verification

```bash
# Unit & integration tests (uses deterministic embeddings when offline)
.venv/bin/python -m pytest tests -v

# Live Slide 16 + Slide 17 stage verification against Ollama gemma4:latest
.venv/bin/python cli.py --verify-slides

# Preview Slide 15 Cloud Run IAM & source deployment
./deploy/source-based-build.sh --dry-run
```
