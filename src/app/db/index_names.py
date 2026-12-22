import re


def index_base(embedding_model: str) -> str:
    model = re.sub(r"[^a-z0-9]+", "_", embedding_model.lower())
    return f"docs__{model}"
