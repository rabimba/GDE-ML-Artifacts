# ☕ Coffee Recommendation Agent — Miami Edition

A complete **local-first + Cloud Run ready** AI Barista agent built with **Google ADK**, **Ollama (`gemma4:latest` + `nomic-embed-text:latest`)**, **Streamlit**, **FastAPI**, and a **local SQLite Firestore Vector Search twin** — with seamless override to **Gemini (`gemini-3.5-flash`)** and **Google Cloud Run**.

Built for Rabimba Karanjai's **DeepStation AI × AICamp** talk at the **AI Center at Miami Dade College** (Tuesday, Dec 8, 2026 · 6:00–9:30 PM ET — [event announcement](https://www.instagram.com/p/DgfmZxplNl4/)): **"Build an Agentic AI Application with Google ADK and Gemini"** (Coffee Recommendation Agent case study, Slides 1–19).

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

## 🗺️ Slide-to-Code Mapping (Slides 1–19)

| Slides | Topic | Implementation File(s) |
| --- | --- | --- |
| **Slides 1–3** | Problem statement, hallucination risks & architecture | [`README.md`](README.md), [`index.html`](index.html) |
| **Slides 4–6** | Google ADK `LlmAgent`, `InMemoryRunner`, Ollama `gemma4:latest` & Gemini toggle | [`agent.py`](agent.py), [`barista_stack/runner.py`](barista_stack/runner.py), [`barista_stack/config.py`](barista_stack/config.py) |
| **Slides 7–8** | Structured coffee menu schema & strict grounding prompt | [`menu.json`](menu.json), [`barista_stack/menu_loader.py`](barista_stack/menu_loader.py), [`agent.py`](agent.py) |
| **Slides 9–11** | ADK tool declarations, multi-turn sessions & telemetry X-ray | [`barista_stack/tools.py`](barista_stack/tools.py), [`barista_stack/runner.py`](barista_stack/runner.py) |
| **Slide 12** | Local Cloud Run container twin | [`cloud_run_local_api.py`](cloud_run_local_api.py) |
| **Slide 13** | Phase 1 RAG: `menu.json` + zero-arg `get_menu()` tool | [`menu.json`](menu.json), [`barista_stack/tools.py`](barista_stack/tools.py) |
| **Slide 14** | Streamlit specialty-roastery UI, dynamic sidebar & ADK event X-ray | [`app.py`](app.py), [`.streamlit/config.toml`](.streamlit/config.toml) |
| **Slide 15** | Cloud Run source-based build (`Procfile`) & least-privilege IAM (`barista-agent-sa`) | [`Procfile`](Procfile), [`requirements.txt`](requirements.txt), [`deploy/source-based-build.sh`](deploy/source-based-build.sh) |
| **Slide 16** | 3-prompt verification (Strong & Warm, Matcha Trap, Lactose Intolerant) | [`cli.py`](cli.py), [`app.py`](app.py) |
| **Slide 17** | Firestore Vector Search (`COSINE` `find_nearest()`), `nomic-embed-text` & zero-restart hot-add | [`barista_stack/embeddings.py`](barista_stack/embeddings.py), [`barista_stack/firestore_twin.py`](barista_stack/firestore_twin.py), [`barista_stack/seed_embeddings.py`](barista_stack/seed_embeddings.py) |
| **Slides 18–19** | Automated test suite, live talk runbook & Q&A | [`tests/`](tests/), [`MIAMI_TALK_RUNBOOK.md`](MIAMI_TALK_RUNBOOK.md) |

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
