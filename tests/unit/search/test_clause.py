import pytest

from app.search.clause import find_clause_number


@pytest.mark.parametrize(
    ("query", "clause"),
    [
        ("Что требует пункт 2.8.3 Инструкции 808?", "2.8.3"),
        ("Что нужно сделать по пункту 3.8.2.3?", "3.8.2.3"),
        ("Что установлено пунктом 4.5 Положения?", "4.5"),
        ("Пункт 4.5", "4.5"),
        ("см. п. 6.6.5.", "6.6.5"),
        ("по пп.3.1", "3.1"),
        ("требования п 6.6.5", "6.6.5"),
        ("по пп 3.1", "3.1"),
        ("П 2.8.3", "2.8.3"),
    ],
)
def test_clause_number_after_clause_word_is_found(query, clause):
    assert find_clause_number(query) == clause


@pytest.mark.parametrize(
    "query",
    [
        "Что требует 2.8.3?",
        "таблица 3.9 по ГОСТ 2.105",
        "пункт 4",
        "трещина от 01.01.2013",
        "трещина колёсной пары",
        "6.6.5",
        "толщина 1.5 мм",
        "суп 2.8.3",
    ],
)
def test_no_clause_number_without_clause_word_or_dot(query):
    assert find_clause_number(query) is None
