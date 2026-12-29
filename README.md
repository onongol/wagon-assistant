# wagon-assistant

A chat assistant for freight wagon inspectors: a single agent searches the depot's regulatory documents and answers with references to the document and page. The documents, the questions and the answers are in Russian.

## Architecture

```mermaid
flowchart LR
    user([Inspector]) --> api["API and web chat<br/>FastAPI"]
    api --> agent["Agent<br/>LangChain"]
    agent <--> llm["Model<br/>Ollama or Gemini"]
    agent -- "search_docs, MCP" --> search["Search server"]
    search --> db[("Postgres<br/>pgvector, BM25")]
    api -- "answer and feedback" --> db
    api -- "answer id" --> redis[["Redis"]]
    manifest["documents.jsonl"] -- "make ingest" --> redis
    redis --> worker["Celery worker"]
    worker -- "PDF chunks, judge scores" --> db
    db --> grafana["Grafana"]
```

### How an answer is produced

1. `POST /chat` passes the question to the agent. The agent keeps the chat history in process memory by `thread_id`, so it is lost when the API restarts.
2. The agent calls the `search_docs` tool, at most three times per question. The tool runs in a separate process, an MCP server that starts together with the API.
3. The search takes the 20 best chunks by meaning (embeddings) and the 20 best by words (BM25), merges the two lists by rank (RRF) and returns 5. If the query names a clause («п. 2.8.3»), chunks with that clause come first.
4. The model refers to chunks by number, and the code replaces the numbers with the document and page. A number that was not in the search results of this chat, or a reference the model wrote by hand, is marked «(источник не подтверждён)» ("source not confirmed").
5. The answer is saved to the `answers` table and each model call of the turn to `llm_calls`, its id goes to the queue, and the user gets the answer without waiting for the judge.

The terminal chat (`make chat`) uses the same agent but does not save or evaluate answers.

### How a document becomes searchable

Docling parses the PDF, the text is split into chunks of up to 384 tokens along the document structure (each chunk starts with its section heading), embeddings are computed for the chunks, and everything is written to Postgres. Each embedding model has its own table, so after changing `EMBEDDING_MODEL` the documents have to be ingested again.

### Code

| Path in `src/app/` | What it does |
|---|---|
| `api/`, `chat_service.py`, `cli.py` | HTTP API with the web chat, and the terminal chat |
| `agent/` | building the agent, prompt, limits, calling it |
| `search/` | search by meaning, words and clause number; citation checks; the MCP server with the `search_docs` tool |
| `ingest/` | PDF parsing and chunking |
| `indexing/` | index updates: what to add, replace and delete |
| `db/` | Postgres connection and index tables |
| `worker/` | Celery queue and tasks: ingestion and the judge |
| `monitoring/` | the judge, the answer, model call and feedback tables |
| `tracing/` | Langfuse tracing |
| `evaluation/` | evaluation of search and answers on test questions |
| `llm/` | settings, model provider selection |

## Installation

```bash
uv sync
cp .env.example .env   # provider, models, database password
uv run nbstripout --install   # strip notebook outputs on commit
```

Ollama needs the models from `.env`: `ollama pull qwen3.5:9b` and `ollama pull qwen3-embedding:4b`.

## Ingesting documents

The list of documents, `data/docs/documents.jsonl`, is in the repository (one line per document: `file` is the file name, `source` is the name used in references). The PDFs are not: get them from the project maintainer and put them in `data/docs/` under the names from the list.

```bash
make db       # Postgres in Docker, port 5433
make redis    # queue in Docker, port 6380, password is REDIS_PASSWORD in .env
make worker   # worker, in a separate terminal
make ingest   # queues one task per document
```

`make ingest` exits right away, and `make worker` ingests the documents one by one: progress and errors are in its log. If the worker is stopped, the tasks wait in Redis. The Docker worker does not ingest documents: its image has neither Docling nor the PDFs, and it listens only to the judge queue.

Restart `make worker` after changing the code, `.env` or the Docling version: it keeps the old version in memory and may skip a document as unchanged.

Without the queue and the worker: `make ingest DIRECT=1`.

`make db` builds the image from `docker/postgres/Dockerfile`: Postgres 18 with the pgvector (search by meaning) and `pg_textsearch` (search by words, BM25) extensions. The first build downloads the packages, later builds take them from the cache.

The database password is set in `.env` (`POSTGRES_PASSWORD`).

Only new and changed documents are ingested and the rest are skipped, so running `make ingest` again does not create duplicates. Documents removed from `documents.jsonl` are deleted from the database only by `make ingest DIRECT=1` or `make reindex`. A document counts as changed if parsing and chunking produce different chunks: the PDF, the Docling version or the chunking rules in the code have changed. At the end, `make ingest DIRECT=1` prints how many documents were added, updated, deleted and skipped.

`make reindex` drops the tables and ingests everything from scratch, without the queue. Use it when ingestion asks for it (the table schema has changed) or when the embedding model was downloaded again under the same name: `make ingest` does not notice such a replacement. While `make reindex` is running, search sees only the documents ingested so far. If the embedding model is unavailable at the very start, the old index stays intact; if the rebuild fails halfway, the index stays incomplete until the next successful `make reindex`.

If the database was filled by a version without the document registry (the `…__sources` tables), ingestion stops with a hint: run `make reindex` once.

Parsed PDFs are saved in `data/parsed/`, so ingesting again does not parse them again. Each PDF has two files there:

- `.json` is what the index is built from;
- `.md` is a copy for reading by eye; editing it has no effect.

If the PDF or the Docling version changes, the file is parsed again automatically. If the parsing settings in the code change, delete `data/parsed/`.

## Chat

```bash
make chat
```

## Answer evaluation

An LLM judge evaluates every `POST /chat` answer: does it answer the question (`RELEVANT`, `PARTLY_RELEVANT`, `NON_RELEVANT`, with a short explanation). The score is written to the `answers` table and shown in Grafana, and also in Langfuse when tracing is on.

The judge runs in a separate process, a Celery worker. The API saves the answer, puts a task in the Redis queue and replies to the user right away. If the worker is stopped, the tasks wait in Redis and run once it starts.

```bash
make redis    # queue in Docker, port 6380, password is REDIS_PASSWORD in .env
make worker   # judge and ingestion worker, in a separate terminal
make run      # API and web chat
```

`make up` starts everything in Docker at once, including Redis and the worker.

- The judge settings in `.env` are fully separate from the agent settings. The provider is `JUDGE_PROVIDER` (`ollama` by default, or `gemini`), the model is `JUDGE_MODEL`; the worker does not start without it. Connection: `JUDGE_TIMEOUT`; for Ollama, `JUDGE_OLLAMA_BASE_URL` (from containers, `JUDGE_OLLAMA_DOCKER_URL`) and `JUDGE_OLLAMA_NUM_CTX`; for Gemini, `JUDGE_GOOGLE_API_KEY` (required). The judge never uses the agent settings: if its own are not set, the defaults apply. `JUDGE_OLLAMA_THINKING=true` lets an Ollama model think before scoring, which is off by default; a Gemini model uses its own thinking settings.
- `WORKER_CONCURRENCY` sets how many tasks the worker runs at once (1 by default; a local Ollama needs no more). In Docker the value comes from `.env`, for `make worker` from the environment: `WORKER_CONCURRENCY=2 make worker`.
- If the model did not respond in any of the retries, or Redis was unavailable, the answer stays without a score. `make judge-missing` queues all such answers.

### On test questions

```bash
make db
make eval-rag            # 50 questions with a reference page and 5 with no answer in the documents
make eval-rag LIMIT=5    # a random 5 of the 50, the same on every run, and the 5 with no answer
make eval-rag LIMIT=0    # only the 5 with no answer
```

The command asks the agent the questions from `eval/questions_docs.jsonl`, each in its own chat, and assembles the answer the same way as `POST /chat`. The same judge (`JUDGE_PROVIDER`, `JUDGE_MODEL`) then scores the answer, and the code checks what the judge cannot see: whether the answer refers to the reference page, whether the search found that page, whether the search was called, whether there are unconfirmed references, whether the answer is in Russian, and whether the agent refused to answer. On the 5 questions with no answer in the documents (`no_answer`) the agent must refuse; the judge does not score them. The result is written to `data/eval/rag-eval-<agent model>.csv`, one line per question. Each line is written immediately, so an interrupted run keeps the finished ones. The next run with the same model overwrites the file.

An error on one question (a timeout, an unavailable model, a judge failure) does not stop the run: its text goes to the `error` column.

The command prints nothing; see the CSV for the result. Check these columns first:

- `answered_no_answer`: the agent answered a question that has no answer in the documents; should never be `True`;
- `refused_found`: the agent refused although the search found the reference page; should never be `True`;
- `no_search`: the agent answered or refused without searching; should never be `True`;
- `error`: should be empty.

A refusal is detected by the exact phrase from the prompt, «В документации ответ не найден» ("No answer found in the documentation", `NO_ANSWER_REPLY`). A refusal in other words does not count, so read the answer itself in the CSV before drawing conclusions.

The columns, an analysis of the results and a comparison of two models are in `notebooks/rag_judge.ipynb`.

## Tracing

Every question to `POST /chat` (including from the web chat on `make run`) can be recorded in [Langfuse Cloud](https://cloud.langfuse.com): a tree of the agent's steps with `search_docs` calls, tokens and the time of each model call. Without keys tracing is off and the application works as usual.

1. Sign up for Langfuse Cloud, create a project, and create keys in Settings → API Keys.
2. Add them to `.env`:

   ```
   LANGFUSE_PUBLIC_KEY='pk-lf-...'
   LANGFUSE_SECRET_KEY='sk-lf-...'
   ```

   `LANGFUSE_BASE_URL` is needed only for the US region (`https://us.cloud.langfuse.com`) or your own Langfuse server.
3. Restart the application and ask a question. The trace appears in the project under Tracing. Questions from one chat are grouped into one session (Sessions).

Questions, answers and the document chunks found are sent to the Langfuse cloud. If that is not acceptable, you can host Langfuse yourself by following the [self-hosting guide](https://langfuse.com/self-hosting); only the address in `.env` changes.

The judge's score goes to the same trace: a `judge` node with the model call, and a `relevance` score with the explanation in the comment.

The terminal chat (`make chat`) is not traced.

## Deployment

After every push to `main`, CI builds the API image (`linux/amd64`) and pushes it to GHCR, tagged with the first 7 characters of the commit sha. The server does not build the application, it pulls this image.

1. Log in to GHCR on the server once. The package is private, so you need a classic PAT of a service account with only the `read:packages` scope, not a personal token:

   ```bash
   docker login ghcr.io -u <account>
   ```

2. Set the image and tag in the server's `.env`:

   ```
   APP_IMAGE=ghcr.io/<owner>/wagon-assistant
   APP_TAG=<git rev-parse --short=7 <commit>>
   ```

   `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `GRAFANA_ADMIN_PASSWORD` and `JUDGE_MODEL` are needed there too: the judge worker, Redis and Grafana start together with the API. The lines `GOOGLE_API_KEY=`, `JUDGE_GOOGLE_API_KEY=`, `LANGFUSE_PUBLIC_KEY=` and `LANGFUSE_SECRET_KEY=` must also be in the file, even if the values are empty: without them the deployment stops with an error. Close the file to other users: `chmod 600 .env`.

3. Run:

   ```bash
   make deploy
   ```

To roll back, set `APP_TAG` to the previous tag from the package's version list and run `make deploy` again. If the image cannot be pulled (a typo in the tag, no login, CI has not finished yet), the deployment stops with an error. It does not try to build the application from source on the server.

For now the server needs a checkout of the repository at the same commit: Postgres is built from `docker/postgres`, and Grafana takes its configuration from `docker/grafana`.

## Checks

```bash
uv run ruff check src tests
uv run pytest
uv run pytest -m integration   # needs the database: make db
uv run pytest -m eval          # quality thresholds: needs the database with documents and the models from .env
```

CI runs the linters, the unit tests and the integration tests on every pull request and on every push to `main`. The application image is published only after they pass.

`pytest -m eval` takes about 12 minutes on `qwen3.5:9b` (M4, 16 GB) and is run only locally, before merging branches that change the search, prompt, chunking or models. It checks:

- `hit@5` of the hybrid search on all questions with a reference page: at least 95% of the baseline in `eval/baseline/`;
- the agent's answers to 20 questions, 10 of them with no answer in the documents: not a single «(источник не подтверждён)» reference.

The baseline is updated by hand: run `make eval-search`, then copy the CSV from `data/eval/` to `eval/baseline/` and commit it.
