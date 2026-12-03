import hashlib
import logging
from functools import cache
from importlib.metadata import version
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus
from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument

PARSED_DIR = Path("data/parsed")

logger = logging.getLogger(__name__)


@cache
def _converter() -> DocumentConverter:
    return DocumentConverter()


def _cache_key(file: Path) -> str:
    digest = hashlib.sha256(file.read_bytes())
    for package in ("docling", "docling-core"):
        digest.update(f"{package}={version(package)}".encode())
    return digest.hexdigest()[:16]


def parse_document(file: Path, parsed_dir: Path = PARSED_DIR) -> DoclingDocument:
    """Return the parsed document, reusing the cached JSON when it is current.

    A Markdown copy is saved next to the JSON for manual review only. Partially
    parsed documents are not cached.
    """
    json_path = parsed_dir / f"{file.stem}-{_cache_key(file)}.json"
    if json_path.is_file():
        logger.info("Using cached %s", json_path)
        return DoclingDocument.load_from_json(json_path)

    logger.info("Parsing %s", file)
    result = _converter().convert(file)
    doc = result.document
    if result.status != ConversionStatus.SUCCESS:
        logger.warning("%s parsed with status %s, not cached", file, result.status)
        return doc

    parsed_dir.mkdir(parents=True, exist_ok=True)
    doc.save_as_markdown(json_path.with_suffix(".md"))
    # Rename last, so an interrupted run never leaves a broken cache entry.
    temp_path = json_path.with_suffix(".tmp")
    doc.save_as_json(temp_path)
    temp_path.replace(json_path)
    return doc
