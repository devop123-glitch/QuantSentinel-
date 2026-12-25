# Convenience targets. On Windows without `make`, run the commands after the colon directly
# (or use scripts/tasks.ps1, which mirrors these targets).
.PHONY: install lint format typecheck test test-all up up-llm down migrate api worker \
        seed daily eval eval-quick frontend

install:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest -m "not slow"

test-all:
	uv run pytest

up:
	docker compose up -d --build

up-llm:
	docker compose --profile llm up -d --build

down:
	docker compose down

migrate:
	uv run alembic upgrade head

api:
	uv run uvicorn backend.api.main:app --reload

worker:
	uv run python -m backend.worker

# One-off: 10 years of NIFTY 50 history (about an hour; resumable).
seed:
	uv run python -m backend.data_layer.ingest seed --years 10

# Incremental update after the market close.
daily:
	uv run python -m backend.data_layer.ingest daily

# Reproduce every headline number in the README (writes results/).
eval:
	uv run python -m backend.evals.run_all

eval-quick:
	uv run python -m backend.evals.run_all --quick --skip-llm

frontend:
	cd frontend && npm install && npm run dev
