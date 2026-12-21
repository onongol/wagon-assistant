import re

from langchain_core.documents import Document

from app.indexing.chunk_fields import CLAUSES, SECTION

CLAUSE = re.compile(r"^(?:- )?(\d+(?:\.\d+)+)\.?(?=\s)", re.MULTILINE)


def chunk_clauses(text: str, section: str, previous: Document | None) -> list[str]:
    """Return the clause numbers ("2.8.3") that start lines of the chunk text.

    A chunk that does not start with a number continues the last clause of the
    previous chunk in the same section.
    """
    clauses = CLAUSE.findall(text)
    continues = (
        previous is not None
        and previous.metadata[SECTION] == section
        and previous.metadata[CLAUSES]
        and not CLAUSE.match(text.lstrip())
    )

    if continues:
        clauses.insert(0, previous.metadata[CLAUSES][-1])

    return clauses
