# wagon-assistant

Чат-помощник осмотрщика грузовых вагонов: один агент ищет ответ в нормативной документации депо и отвечает со ссылками на документ и страницу.

## Установка

```bash
uv sync
cp .env.example .env   # провайдер и модели
```

Для Ollama нужны модели из `.env`: `ollama pull qwen3.5:9b` и `ollama pull qwen3-embedding:4b`.

## Загрузка документов

PDF в репозиторий не входят: положите их в `data/docs/` под именами из `data/docs/documents.jsonl` (по строке на документ: `file` — файл, `source` — обозначение в ссылках).

## Проверки

```bash
uv run ruff check src
```
