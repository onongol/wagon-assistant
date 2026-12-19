import pytest

from app.search.rows import connect_read_only


@pytest.fixture
def conn(settings, new_table):
    # Depends on new_table so it closes first: an open read transaction would
    # block DROP TABLE in the new_table teardown
    with connect_read_only(settings) as conn:
        yield conn
