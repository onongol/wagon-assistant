.PHONY: chat db ingest

chat:
	uv run python -m app.chat

db:
	docker compose up -d --build --wait db

ingest:
	uv run python -m app.ingest.pipeline
