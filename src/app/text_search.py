import bm25s
import Stemmer
from langchain_core.documents import Document
from psycopg import sql
from psycopg.rows import dict_row

from app.db_config import DatabaseSettings
from app.db_connect import connect, table_name

STEMMER = Stemmer.Stemmer("russian")


def tokenize(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(
        texts,
        stopwords="ru",
        stemmer=STEMMER,
        return_ids=False,
        show_progress=False,
    )


class TextIndex:
    def __init__(self, chunks: list[Document]) -> None:
        self._chunks = chunks
        self._retriever = bm25s.BM25()
        self._retriever.index(
            tokenize([chunk.page_content for chunk in chunks]), show_progress=False
        )

    def search(self, query: str, limit: int = 5) -> list[Document]:
        """Return the chunks with the highest BM25 score, best first.

        Chunks without any query word are left out, so the list may be empty.
        """
        indices, scores = self._retriever.retrieve(
            tokenize([query]), k=min(limit, len(self._chunks)), show_progress=False
        )
        return [
            Document(
                id=self._chunks[index].id,
                page_content=self._chunks[index].page_content,
                metadata={**self._chunks[index].metadata, "score": float(score)},
            )
            for index, score in zip(indices[0], scores[0], strict=True)
            if score > 0
        ]


def load_text_index(settings: DatabaseSettings, embedding_model: str) -> TextIndex:
    """Build the BM25 index from the chunks stored for the model.

    Raises:
        psycopg.errors.UndefinedTable: Nothing is indexed for this model yet.
    """
    query = sql.SQL(
        "SELECT id, source, section, page, page_end, content FROM {} ORDER BY id"
    ).format(table_name(embedding_model))

    with connect(settings) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(query).fetchall()

    return TextIndex(
        [
            Document(id=row.pop("id"), page_content=row.pop("content"), metadata=row)
            for row in rows
        ]
    )
