from langchain_core.documents import Document

from app.ingest.clauses import chunk_clauses


def chunk(section, clauses):
    return Document(page_content="", metadata={"section": section, "clauses": clauses})


def test_clause_numbers_at_line_start_are_found():
    text = (
        "2.8.2 На станциях перед спусками.\n"
        "- 2.8.3. Время от начала отпуска.\n"
        "01.01.2013г. введено, см. п. 4.5 выше."
    )
    assert chunk_clauses(text, "2.8 Спуски", None) == ["2.8.2", "2.8.3"]


def test_text_without_numbers_has_no_clauses():
    assert chunk_clauses("Осмотр производится", "3.3", None) == []


def test_chunk_without_number_at_start_continues_previous_clause():
    previous = chunk("3.2", ["3.2.1"])
    assert chunk_clauses("- износ гребня", "3.2", previous) == ["3.2.1"]


def test_continued_clause_comes_before_new_ones():
    previous = chunk("3.2", ["3.2.1"])
    assert chunk_clauses("- прокат\n3.2.2 На участках", "3.2", previous) == [
        "3.2.1",
        "3.2.2",
    ]


def test_chunk_starting_with_a_number_does_not_continue():
    previous = chunk("3.2", ["3.2.2"])
    assert chunk_clauses("3.2.3 Требования к колесам", "3.2", previous) == ["3.2.3"]


def test_clause_does_not_continue_into_another_section():
    previous = chunk("3.2", ["3.2.3"])
    assert chunk_clauses("Осмотр производится", "3.3", previous) == []


def test_previous_chunk_without_clauses_gives_nothing_to_continue():
    previous = chunk("3.2", [])
    assert chunk_clauses("- износ гребня", "3.2", previous) == []
