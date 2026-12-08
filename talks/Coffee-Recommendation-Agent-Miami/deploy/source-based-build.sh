#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Slide 15: Cloud Run Source-Based Build & Least-Privilege IAM Deployment
# Implements the exact architecture from "Build a Coffee Recommendation Agent":
#   1. Dedicated Service Account: barista-agent-sa
#   2. Least-privilege IAM roles: roles/aiplatform.user, roles/datastore.user
#   3. Zero-Dockerfile source deployment: gcloud run deploy barista-agent --source .
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$PROJECT_DIR"

MODE="dry-run"
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      MODE="dry-run"
      ;;
    --execute)
      MODE="execute"
      ;;
    -h|--help)
      echo "Usage: $0 [--dry-run | --execute]"
      echo "  --dry-run  (default) Print Slide 15 IAM & Cloud Run deploy commands without running gcloud."
      echo "  --execute  Execute commands against GCP (requires PROJECT_ID env var and authenticated gcloud)."
      exit 0
      ;;
    *)
      echo "Unknown option: $arg"
      exit 1
      ;;
  esac
done

PROJECT_ID="${PROJECT_ID:-}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="barista-agent"
SA_NAME="barista-agent-sa"

echo "=== Slide 15: Cloud Run Source-Based Build & Least-Privilege IAM ==="
echo "Project Dir : ${PROJECT_DIR}"
echo "Mode        : ${MODE}"
echo ""

# Verify buildpack prerequisites exist locally
for required in "Procfile" "requirements.txt" "menu.json"; do
  if [[ ! -f "${PROJECT_DIR}/${required}" ]]; then
    echo "⚠️  Missing expected deployment artifact: ${required}"
  else
    echo "✓ Verified artifact: ${required}"
  fi
done
echo ""

DISPLAY_PROJECT="${PROJECT_ID:-<YOUR_PROJECT_ID>}"
SA_EMAIL="${SA_NAME}@${DISPLAY_PROJECT}.iam.gserviceaccount.com"

if [[ "$MODE" == "dry-run" ]]; then
  cat <<EOF
[DRY-RUN] Exact Slide 15 commands that will run with --execute:

# 1. Create dedicated least-privilege service account (Slide 15)
gcloud iam service-accounts create ${SA_NAME} \\
  --display-name="Barista Agent Service Account" \\
  --project="${DISPLAY_PROJECT}"

# 2. Grant ONLY Vertex AI User + Cloud Datastore/Firestore User roles (Slide 15)
gcloud projects add-iam-policy-binding "${DISPLAY_PROJECT}" \\
  --member="serviceAccount:${SA_EMAIL}" \\
  --role="roles/aiplatform.user"

gcloud projects add-iam-policy-binding "${DISPLAY_PROJECT}" \\
  --member="serviceAccount:${SA_EMAIL}" \\
  --role="roles/datastore.user"

# 3. Deploy directly from source via Cloud Buildpacks + Procfile (no Dockerfile needed!)
gcloud run deploy ${SERVICE_NAME} --source . \\
  --region="${REGION}" \\
  --project="${DISPLAY_PROJECT}" \\
  --service-account="${SA_EMAIL}" \\
  --set-env-vars="BARISTA_LLM_PROVIDER=gemini,BARISTA_RAG_MODE=vector_search,FIRESTORE_PROJECT_ID=${DISPLAY_PROJECT},FIRESTORE_COLLECTION=coffee_menu" \\
  --allow-unauthenticated

[DRY-RUN] Complete. No cloud resources were modified.
EOF
  exit 0
fi

# --execute mode
if [[ -z "$PROJECT_ID" ]]; then
  echo "❌ Error: PROJECT_ID must be set when using --execute."
  echo "   Example: PROJECT_ID=my-gcp-project ./deploy/source-based-build.sh --execute"
  exit 1
fi

if ! command -v gcloud >/dev/null 2>&1; then
  echo "❌ Error: gcloud CLI not found in PATH."
  exit 1
fi

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "1/4 Creating service account ${SA_EMAIL} (if not already present)..."
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="Barista Agent Service Account" \
    --project="${PROJECT_ID}"
else
  echo "    Service account already exists."
fi

echo "2/4 Binding roles/aiplatform.user..."
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"

echo "3/4 Binding roles/datastore.user..."
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/datastore.user"

echo "4/4 Deploying ${SERVICE_NAME} from source to Cloud Run (${REGION})..."
gcloud run deploy "${SERVICE_NAME}" --source . \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${SA_EMAIL}" \
  --set-env-vars="BARISTA_LLM_PROVIDER=gemini,BARISTA_RAG_MODE=vector_search,FIRESTORE_PROJECT_ID=${PROJECT_ID},FIRESTORE_COLLECTION=coffee_menu" \
  --allow-unauthenticated

echo "✅ Cloud Run deployment complete."
