# GramSaathi — developer commands.
# Everything runs through `uv`, which manages both Python 3.11 and the venv.

.PHONY: setup test lint format tree clean data-demo baselines compress

PY_VERSION := 3.11

setup:  ## Create .venv with Python 3.11 and install the package + dev tools
	uv python install $(PY_VERSION)
	uv venv --python $(PY_VERSION)
	uv pip install -e ".[dev]"
	@echo ""
	@echo "Environment ready. Activate with:  source .venv/bin/activate"

test:  ## Run the test suite
	uv run pytest

lint:  ## Check formatting and lint rules (no files changed)
	uv run ruff format --check .
	uv run ruff check .

format:  ## Auto-fix formatting and safe lint issues
	uv run ruff format .
	uv run ruff check --fix .

tree:  ## Print the repository layout (excludes data/, .venv and caches)
	@find . \
		\( -name .git -o -name .venv -o -name __pycache__ -o -name .ruff_cache \
		   -o -name .pytest_cache -o -name '*.egg-info' -o -path './data' \) -prune -o \
		-not -name '.DS_Store' -print \
		| sort | sed -e 's|[^/]*/|  |g'

data-demo:  ## Unzip the MIMIC-IV-ED demo from the project root into data/raw/
	@bash scripts/unpack_demo.sh

baselines:  ## Run the Phase 2 baseline experiments and write results/
	uv run python scripts/build_dataset.py
	uv run python scripts/report.py configs/experiments/phase2_baselines.yaml

compress:  ## Export, quantise and benchmark for the phone (RQ4)
	uv run python scripts/compress.py --architecture-only

clean:  ## Remove caches and build artefacts (never touches data/)
	rm -rf .pytest_cache .ruff_cache **/__pycache__ src/*.egg-info
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
