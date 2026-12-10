from typing import Annotated

from langchain_core.documents import Document
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from app.config import get_settings
from app.db.config import get_database_settings
from app.llm import get_embeddings
from app.search.hybrid import hybrid_search

SEARCH_DOCS = (
    "Ищет фрагменты в нормативной документации по осмотру и ремонту вагонов. "
    "Перед каждым фрагментом указана ссылка [документ, стр. N] или "
    "[документ, стр. N–M]: приводи её в ответе без изменений. "
    "Если подходящих фрагментов нет, сообщает об этом."
)
SEARCH_DOCS_QUERY = (
    "Поисковый запрос на русском языке: узел или деталь, неисправность, "
    "что нужно узнать. Если спрашивают про пункт документа, пиши номер "
    "со словом «пункт»: «пункт 6.6.5»."
)
NOTHING_FOUND = "В документации ничего не найдено."

mcp = FastMCP("wagon-docs", log_level="WARNING")


def format_chunk(chunk: Document) -> str:
    meta = chunk.metadata
    pages = f"{meta['page']}"
    if meta["page_end"] != meta["page"]:
        pages += f"–{meta['page_end']}"
    return f"[{meta['source']}, стр. {pages}]\n{chunk.page_content}"


@mcp.tool(description=SEARCH_DOCS)
def search_docs(
    query: Annotated[str, Field(description=SEARCH_DOCS_QUERY, min_length=1)],
) -> str:
    settings = get_settings()
    chunks = hybrid_search(
        get_database_settings(),
        settings.embedding_model,
        query,
        get_embeddings(settings).embed_query(query),
        max_distance=settings.search_max_distance_docs,
    )
    return "\n\n".join(format_chunk(chunk) for chunk in chunks) or NOTHING_FOUND


if __name__ == "__main__":
    mcp.run()
