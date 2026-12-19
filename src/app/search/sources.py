from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict


class Source(BaseModel):
    model_config = ConfigDict(frozen=True)

    document: str
    page: int
    page_end: int

    @property
    def place(self) -> str:
        pages = f"{self.page}"
        if self.page_end != self.page:
            pages += f"–{self.page_end}"
        return f"{self.document}, стр. {pages}"

    @property
    def label(self) -> str:
        return f"[{self.place}]"

    def overlaps(self, other: Source) -> bool:
        return (
            self.document == other.document
            and self.page <= other.page_end
            and other.page <= self.page_end
        )


def source_of(chunk: Document) -> Source:
    meta = chunk.metadata
    return Source(document=meta["source"], page=meta["page"], page_end=meta["page_end"])
