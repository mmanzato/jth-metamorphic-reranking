.PHONY: check install download validate eda splits retriever pools sample prompts \
        smoke-test pilot test clean

PYTHON := python3
RUN := $(if $(shell command -v uv 2>/dev/null),uv run,$(PYTHON))

check:
	@echo "== Environment check =="
	@command -v uv >/dev/null 2>&1 && echo "uv: available ($$(uv --version))" || echo "uv: NOT available, falling back to pip/venv"
	@$(PYTHON) --version
	@test -f .env && echo ".env: present" || echo ".env: MISSING (copy .env.example -> .env and fill in OPENAI_API_KEY)"
	@$(RUN) python -c "import pandas, numpy, sklearn, pydantic, yaml, dotenv, openai, tenacity, tqdm, matplotlib; print('core dependencies import OK')"

install:
	@if command -v uv >/dev/null 2>&1; then \
		uv sync --all-extras; \
	else \
		echo "uv not found; falling back to pip install -e .[dev]"; \
		$(PYTHON) -m pip install -e ".[dev]"; \
	fi

download:
	$(RUN) python scripts/00_download_data.py

validate:
	$(RUN) python scripts/01_validate_data.py

eda:
	$(RUN) python scripts/02_eda.py

splits:
	$(RUN) python scripts/03_make_splits.py

retriever:
	$(RUN) python scripts/04_train_retriever.py

pools:
	$(RUN) python scripts/05_build_candidate_pools.py

sample:
	$(RUN) python scripts/06_build_experiment_sample.py

prompts:
	$(RUN) python scripts/07_generate_prompts.py

smoke-test:
	$(RUN) python scripts/08_run_source_condition.py --model dummy --max-requests 5 --dry-run

pilot:
	$(RUN) python scripts/08_run_source_condition.py --model gpt56_luna --n-queries 30

test:
	$(RUN) pytest -q

clean:
	rm -rf artifacts/logs/* .pytest_cache
