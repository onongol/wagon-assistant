from pathlib import Path

from pydantic import BaseModel

MANIFEST = Path("data/docs/documents.jsonl")


class ListedDocument(BaseModel):
    file: Path
    source: str


def load_documents(manifest: Path) -> list[ListedDocument]:
    """Read the JSONL manifest and resolve file paths relative to it.

    Raises:
        pydantic.ValidationError: A line is not a valid document entry.
        FileNotFoundError: A listed file does not exist.
    """
    lines = manifest.read_text(encoding="utf-8").splitlines()
    listed = [
        ListedDocument.model_validate_json(line) for line in lines if line.strip()
    ]
    for doc in listed:
        doc.file = manifest.parent / doc.file
        if not doc.file.is_file():
            raise FileNotFoundError(doc.file)
    return listed
