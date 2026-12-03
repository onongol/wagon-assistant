.PHONY: chat db

chat:
	uv run python -m app.chat

db:
	docker compose up -d --wait db
