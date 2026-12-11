from docling_core.transforms.chunker.hierarchical_chunker import DocChunk
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableItem


def table_captions(doc: DoclingDocument) -> dict[str, str]:
    """Map each table to its caption ("Таблица П-2 - ...").

    A table without a caption that comes right after another table continues
    it and gets its caption.
    """
    captions: dict[str, str] = {}
    previous = None

    for item, _ in doc.iterate_items():
        if getattr(item, "label", None) == DocItemLabel.CAPTION:
            continue

        if isinstance(item, TableItem):
            caption = item.caption_text(doc)
            if not caption and isinstance(previous, TableItem):
                caption = captions.get(previous.self_ref, "")
            if caption:
                captions[item.self_ref] = caption

        previous = item

    return captions


def with_caption(chunk: DocChunk, captions: dict[str, str]) -> DocChunk:
    """Put the caption of the chunk's table first if the text lacks it."""
    refs = [item.self_ref for item in chunk.meta.doc_items]
    caption = next((captions[ref] for ref in refs if ref in captions), None)

    if caption is None or caption in chunk.text:
        return chunk

    return chunk.model_copy(update={"text": f"{caption}\n{chunk.text}"})
