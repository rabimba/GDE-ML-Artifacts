#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON=".venv/bin/python"
DATA_DB=".data/firestore_twin.db"
OLLAMA_URL="${OLLAMA_API_BASE:-http://127.0.0.1:11434}"

if [[ ! -x "$PYTHON" ]]; then
  echo "❌ Virtualenv Python not found at $SCRIPT_DIR/$PYTHON"
  echo "   Run 'make setup' first."
  exit 1
fi

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
  OLLAMA_URL="${OLLAMA_API_BASE:-http://127.0.0.1:11434}"
fi

check_ollama() {
  echo "🔎 Checking Ollama at ${OLLAMA_URL}/api/tags ..."
  if command -v curl >/dev/null 2>&1; then
    if TAGS_JSON="$(curl -sf --max-time 3 "${OLLAMA_URL}/api/tags")"; then
      echo "✅ Ollama is reachable."
      if echo "$TAGS_JSON" | grep -q "gemma4"; then
        echo "   ✓ gemma4 model detected"
      else
        echo "   ⚠️  gemma4:latest not found in tags. Run: ollama pull gemma4:latest"
      fi
      if echo "$TAGS_JSON" | grep -q "nomic-embed-text"; then
        echo "   ✓ nomic-embed-text model detected"
      else
        echo "   ⚠️  nomic-embed-text:latest not found in tags. Run: ollama pull nomic-embed-text:latest"
      fi
    else
      echo "⚠️  Ollama not reachable at ${OLLAMA_URL}."
      echo "   Start Ollama with 'ollama serve' (or set GOOGLE_API_KEY + BARISTA_LLM_PROVIDER=gemini)."
      echo "   Embeddings will automatically fall back to deterministic 768d vectors if needed."
    fi
  else
    "$PYTHON" -c "import httpx; r=httpx.get('${OLLAMA_URL}/api/tags', timeout=3.0); print('✅ Ollama reachable' if r.status_code==200 else '⚠️ Ollama returned', r.status_code)" 2>/dev/null || \
      echo "⚠️  Ollama check skipped or unreachable at ${OLLAMA_URL}."
  fi
}

ensure_seeded() {
  if [[ ! -f "$DATA_DB" ]]; then
    echo "🌱 Seeding local Firestore Vector Twin ($DATA_DB) ..."
    "$PYTHON" -m barista_stack.seed_embeddings --force
  else
    echo "✅ Vector Twin DB ready at $DATA_DB"
  fi
}

usage() {
  cat <<'EOF'
Usage: ./run_local.sh [subcommand] [args...]

Subcommands:
  up       (default) Check Ollama, seed embeddings if missing, start FastAPI twin (:8080) + Streamlit UI (:8501)
  ui       Launch Streamlit UI only on :8501
  api      Launch FastAPI Cloud Run twin only on :8080
  slides   Serve the interactive 20-slide web deck (:8088) + synchronized speaker notes
  logs     Tail real-time behind-the-scenes agent/tool logs in terminal
  cli      Forward arguments to cli.py (e.g. ./run_local.sh cli --query "Recommend something strong and warm")
  verify   Run Slide 16 + Slide 17 verification checks (cli.py --verify-slides)
  seed     Force re-seed embeddings into .data/firestore_twin.db
  help     Show this message
EOF
}

CMD="${1:-up}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$CMD" in
  up)
    check_ollama
    ensure_seeded

    API_PID=""
    cleanup() {
      if [[ -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
        echo ""
        echo "🛑 Stopping Cloud Run local API twin (PID $API_PID)..."
        kill "$API_PID" 2>/dev/null || true
        wait "$API_PID" 2>/dev/null || true
      fi
    }
    trap cleanup EXIT INT TERM

    echo "🚀 Starting FastAPI Cloud Run local twin on http://127.0.0.1:8080 ..."
    "$PYTHON" -m uvicorn cloud_run_local_api:app --host 127.0.0.1 --port 8080 --log-level warning &
    API_PID=$!

    sleep 1
    echo "☕ Launching Miami Barista Stage UI on http://127.0.0.1:8501 ..."
    echo "   FastAPI Swagger Docs: http://127.0.0.1:8080/docs"
    "$PYTHON" -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
    ;;
  ui)
    check_ollama
    ensure_seeded
    "$PYTHON" -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1 "$@"
    ;;
  api)
    ensure_seeded
    "$PYTHON" -m uvicorn cloud_run_local_api:app --host 127.0.0.1 --port 8080 "$@"
    ;;
  slides)
    ./present.sh "$@"
    ;;
  logs)
    "$PYTHON" -m barista_stack.live_logs --follow "$@"
    ;;
  cli)
    "$PYTHON" cli.py "$@"
    ;;
  verify)
    check_ollama
    ensure_seeded
    "$PYTHON" cli.py --verify-slides "$@"
    ;;
  seed)
    "$PYTHON" -m barista_stack.seed_embeddings --force "$@"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown subcommand: $CMD"
    usage
    exit 1
    ;;
esac
