.PHONY: run chat db redis worker grafana up deploy down ingest reindex eval-search eval-rag judge-missing

run:
	uv run uvicorn app.api.main:app --reload --reload-dir src

chat:
	uv run python -m app.cli

db:
	docker compose up -d --build --wait db

redis:
	docker compose up -d --wait redis

worker:
	uv run celery -A app.worker.celery_app worker --queues=celery,ingest --loglevel=info --concurrency=$${WORKER_CONCURRENCY:-1}

grafana:
	docker compose up -d --build --wait grafana

up:
	docker compose up -d --build --wait

deploy:
	docker compose -f compose.yaml -f compose.production.yaml up -d --build --wait

down:
	docker compose down

ingest:
	uv run python -m $(if $(DIRECT),app.ingest.pipeline,app.worker.ingest_all)

reindex:
	uv run python -m app.ingest.pipeline --full

eval-search:
	uv run python -m app.evaluation.search

eval-rag:
	uv run python -m app.evaluation.rag $(if $(LIMIT),--limit $(LIMIT))

judge-missing:
	uv run python -m app.worker.judge_missing
