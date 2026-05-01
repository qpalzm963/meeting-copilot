.PHONY: install test test-all lint format typecheck check clean help

PY := uv run

help:
	@echo "Targets:"
	@echo "  install      Install dependencies (uv sync, includes dev group)"
	@echo "  test         Run unit tests (skips integration)"
	@echo "  test-all     Run all tests including integration (requires Whisper + Ollama)"
	@echo "  lint         Run ruff check"
	@echo "  format       Run ruff format"
	@echo "  typecheck    Run mypy"
	@echo "  check        Run lint + typecheck + test (CI gate)"
	@echo "  clean        Remove caches and build artifacts"

install:
	uv sync

test:
	$(PY) pytest

test-all:
	$(PY) pytest -m 'integration or not integration'

lint:
	$(PY) ruff check .

format:
	$(PY) ruff format .

typecheck:
	$(PY) mypy meeting_copilot

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
