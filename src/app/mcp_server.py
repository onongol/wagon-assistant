from typing import Annotated

from langchain_core.documents import Document
from mcp.server.fastmcp import FastMCP
from pydantic import BeforeValidator, Field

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
SEARCH_DOCS_DOCUMENT = (
    "Необязательно. Название документа, как в ссылке [документ, стр. N], "
    "или его часть: «ПР НК В.1». Тогда поиск идёт только в этом документе. "
    "Указывай, если пользователь назвал документ или он ясен из разговора."
)
NOTHING_FOUND = "В документации ничего не найдено."
NOTHING_FOUND_IN_DOCUMENT = (
    "В документе «{document}» ничего не найдено. "
    "Проверь название документа или повтори поиск без него."
)

mcp = FastMCP("wagon-docs", log_level="WARNING")


def blank_to_none(value: str | None) -> str | None:
    return (value or "").strip() or None


DocumentName = Annotated[
    str | None,
    BeforeValidator(blank_to_none),
    Field(description=SEARCH_DOCS_DOCUMENT),
]


def format_chunk(chunk: Document) -> str:
    meta = chunk.metadata
    pages = f"{meta['page']}"
    if meta["page_end"] != meta["page"]:
        pages += f"–{meta['page_end']}"
    return f"[{meta['source']}, стр. {pages}]\n{chunk.page_content}"


def render_docs_result(chunks: list[Document], document: str | None) -> str:
    if chunks:
        return "\n\n".join(format_chunk(chunk) for chunk in chunks)
    if document:
        return NOTHING_FOUND_IN_DOCUMENT.format(document=document)
    return NOTHING_FOUND


@mcp.tool(description=SEARCH_DOCS)
def search_docs(
    query: Annotated[str, Field(description=SEARCH_DOCS_QUERY, min_length=1)],
    document: DocumentName = None,
) -> str:
    settings = get_settings()

    chunks = hybrid_search(
        settings=get_database_settings(),
        embedding_model=settings.embedding_model,
        query=query,
        vector=get_embeddings(settings).embed_query(query),
        max_distance=settings.search_max_distance_docs,
        source=document,
    )

    return render_docs_result(chunks, document)


if __name__ == "__main__":
    mcp.run()
