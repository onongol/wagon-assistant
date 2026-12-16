.PHONY: run chat db grafana up deploy down ingest eval-search

run:
	uv run uvicorn app.api.main:app --reload --reload-dir src

chat:
	uv run python -m app.cli

db:
	docker compose up -d --build --wait db

grafana:
	docker compose up -d --build --wait grafana

up:
	docker compose up -d --build --wait

deploy:
	docker compose -f compose.yaml -f compose.production.yaml up -d --build --wait

down:
	docker compose down

ingest:
	uv run python -m app.ingest.pipeline

eval-search:
	uv run python -m app.evaluation.search
