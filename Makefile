.PHONY: run chat db grafana ingest

run:
	uv run uvicorn app.api.main:app --reload --reload-dir src

chat:
	uv run python -m app.cli

db:
	docker compose up -d --build --wait db

grafana:
	docker compose up -d --build --wait grafana

ingest:
	uv run python -m app.ingest.pipeline
