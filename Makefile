.PHONY: run chat db ingest

run:
	uv run uvicorn app.main:app --reload --reload-dir src

chat:
	uv run python -m app.chat

db:
	docker compose up -d --build --wait db

ingest:
	uv run python -m app.ingest.pipeline
