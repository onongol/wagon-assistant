from app.indexing.sync import check_sources
from app.ingest.document import MANIFEST, load_documents
from app.worker.enqueue import enqueue_ingest


def main() -> None:
    sources = [doc.source for doc in load_documents(MANIFEST)]
    check_sources(sources)
    for source in sources:
        enqueue_ingest(source)
    print(f"Queued {len(sources)} documents for the worker")


if __name__ == "__main__":
    main()
