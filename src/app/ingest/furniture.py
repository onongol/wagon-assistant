from collections import defaultdict

from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument

MAX_LENGTH = 100
MIN_PAGES = 3
MIN_PAGE_SHARE = 1 / 3

FURNITURE_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}


def _normalize(text: str) -> str:
    return " ".join(text.split())


def mark_page_furniture(doc: DoclingDocument) -> None:
    """Move page headers and footers that Docling left in the body to furniture.

    A short body text with letters counts as one if it matches a page header or
    footer that Docling found in the same document, or if it repeats on at least
    MIN_PAGE_SHARE of the pages and on at least MIN_PAGES. Furniture is not
    chunked. The document is changed in place.
    """
    known = {
        _normalize(item.text) for item in doc.texts if item.label in FURNITURE_LABELS
    }
    candidates = [
        item
        for item in doc.texts
        if item.content_layer == ContentLayer.BODY
        and item.prov
        and len(_normalize(item.text)) <= MAX_LENGTH
        and any(char.isalpha() for char in item.text)
    ]

    pages: defaultdict[str, set[int]] = defaultdict(set)
    for item in candidates:
        pages[_normalize(item.text)].update(prov.page_no for prov in item.prov)
    min_pages = max(MIN_PAGES, len(doc.pages) * MIN_PAGE_SHARE)
    repeated = {text for text, found in pages.items() if len(found) >= min_pages}

    for item in candidates:
        if _normalize(item.text) in known | repeated:
            item.content_layer = ContentLayer.FURNITURE
