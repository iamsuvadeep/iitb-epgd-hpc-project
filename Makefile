.PHONY: setup lock test lint check workload figures report kaggle-bundle kaggle-merge

VENV := .venv
BIN := $(VENV)/bin

# One-command environment setup (Mac). Re-runnable.
setup:
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(BIN)/python -r requirements/mac.txt -r requirements/dev.txt
	uv pip install --python $(BIN)/python --no-deps -r requirements/hta.txt
	uv pip install --python $(BIN)/python -e .

# Re-pin requirements from the *.in files (only when deliberately upgrading).
lock:
	uv pip compile requirements/mac.in -o requirements/mac.txt --python-version 3.11 --python-platform aarch64-apple-darwin
	uv pip compile requirements/dev.in -o requirements/dev.txt --python-version 3.11

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check .

check: lint test

# Manifests + stats for both splits (downloads ~1.3 MB of FLEURS TSVs).
workload:
	$(BIN)/llmserve build-workload --split dev
	$(BIN)/llmserve build-workload --split test

figures:
	$(BIN)/llmserve figures

# report/report.md -> report/report.html (figures embedded) + report/report.pdf (headless Chrome, if installed).
# Run `make figures` first: the report embeds report/figures/*.png.
report:
	$(BIN)/python report/build.py
	$(BIN)/llmserve check-citations report/report.md

# Whole repo (all history) as one file for a private Kaggle Dataset (platforms/kaggle/README.md). Commit first.
kaggle-bundle:
	@git diff --quiet HEAD -- . ':(exclude)results' || (echo "commit your changes first"; exit 1)
	mkdir -p dist
	git bundle create dist/llmserve.bundle --all
	@echo "dist/llmserve.bundle at commit `git rev-parse --short HEAD`"

# Merge a Kaggle batch zip (platforms/kaggle/run_batch.sh) into results/: adds new files, never overwrites.
kaggle-merge:
	@test -n "$(ZIP)" || (echo "usage: make kaggle-merge ZIP=path/to/batch.zip"; exit 1)
	$(BIN)/python -m llmserve.kaggle_merge "$(ZIP)"
