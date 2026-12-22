# Everyday commands. The environment is the one CI uses: see README.md (Development).
PYTHON ?= python
export OVL_DEVICE ?= cpu
export OVL_TIMESTAMP ?= 0
export TOKENIZERS_PARALLELISM ?= false

.PHONY: help setup test lint check

help:
	@echo make setup - install the locked CPU environment and test tools
	@echo make test  - run the CPU tests
	@echo make lint  - run Ruff
	@echo make check - run Ruff and the CPU tests

setup:
	$(PYTHON) -m pip install --require-hashes -r requirements/preparation.lock
	$(PYTHON) -m pip install --require-hashes -r requirements/ci.lock

test:
	$(PYTHON) -m pytest -q tests

lint:
	$(PYTHON) -m ruff check simple tests

check: lint test
