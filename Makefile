.PHONY: install up down fetch corpus lint typecheck test check

install:
	uv sync

up:
	docker compose up -d --wait

down:
	docker compose down

# Download the regulations into data/raw/ (needs network).
fetch:
	uv run ragulation ingest fetch

# Parse data/raw/ into data/processed/ (offline).
corpus:
	uv run ragulation ingest build

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test
