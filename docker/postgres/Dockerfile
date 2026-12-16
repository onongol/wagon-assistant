FROM pgvector/pgvector:0.8.7-pg18

ARG PG_TEXTSEARCH_VERSION=1.6.0*

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        "postgresql-18-pg-textsearch=${PG_TEXTSEARCH_VERSION}" \
    && rm -rf /var/lib/apt/lists/*

CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]
