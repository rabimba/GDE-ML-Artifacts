.DEFAULT_GOAL := help

PYTHON := .venv/bin/python
STREAMLIT := .venv/bin/streamlit
UVICORN := .venv/bin/uvicorn
PYTEST := .venv/bin/pytest

.PHONY: help setup seed run api logs cli verify test deploy-dry-run

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## Create .venv (if missing) and install dependencies
	@if [ ! -d .venv ]; then \
		if command -v uv >/dev/null 2>&1; then \
			uv venv .venv --python 3.11 || uv venv .venv; \
		else \
			python3 -m venv .venv; \
		fi; \
	fi
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(PYTHON) -e ".[dev]"; \
	else \
		$(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -e ".[dev]"; \
	fi

seed: ## Seed .data/firestore_twin.db with Slide 17 menu embeddings
	$(PYTHON) -m barista_stack.seed_embeddings --force

run: ## Launch Streamlit UI on http://localhost:8501
	$(PYTHON) -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1

api: ## Launch FastAPI Cloud Run local twin on http://localhost:8080
	$(PYTHON) -m uvicorn cloud_run_local_api:app --host 127.0.0.1 --port 8080 --reload

logs: ## Tail real-time behind-the-scenes stage logs in terminal
	$(PYTHON) -m barista_stack.live_logs --follow

cli: ## Run CLI agent (pass ARGS='--query "..."' or defaults to interactive)
	$(PYTHON) cli.py $(if $(ARGS),$(ARGS),--interactive)

verify: ## Run Slide 16 + Slide 17 live verification suite
	$(PYTHON) cli.py --verify-slides

test: ## Run pytest suite
	$(PYTHON) -m pytest tests -v

deploy-dry-run: ## Preview Slide 15 Cloud Run IAM & source-based build commands
	./deploy/source-based-build.sh --dry-run
