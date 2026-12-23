from collections.abc import Callable, Iterator
from contextlib import contextmanager

from app.db.config import DatabaseSettings
from app.db.connect import connect
from app.db.index_store import IndexStore


@contextmanager
def open_store(
    db_settings: DatabaseSettings,
    embedding_model: str,
    dimensions: Callable[[], int],
    *,
    rebuild: bool = False,
) -> Iterator[IndexStore]:
    """Yield the store with its tables ready, locked until the block ends."""
    with connect(db_settings) as conn:
        conn.autocommit = True
        store = IndexStore(conn, embedding_model)
        store.lock()
        store.prepare(dimensions, rebuild=rebuild)
        yield store
