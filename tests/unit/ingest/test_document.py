import pytest
from pydantic import ValidationError

from app.ingest.document import ListedDocument, load_documents


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "b.pdf").touch()
    return tmp_path / "documents.jsonl"


def test_reads_documents_in_order_and_skips_blank_lines(manifest):
    manifest.write_text(
        '{"file": "b.pdf", "source": "Инструкция № 808-2022 ПКБ ЦВ"}\n'
        "\n"
        '{"file": "a.pdf", "source": "ПР НК В.1"}\n',
        encoding="utf-8",
    )
    assert load_documents(manifest) == [
        ListedDocument(
            file=manifest.parent / "b.pdf", source="Инструкция № 808-2022 ПКБ ЦВ"
        ),
        ListedDocument(file=manifest.parent / "a.pdf", source="ПР НК В.1"),
    ]


def test_missing_file_fails(manifest):
    manifest.write_text('{"file": "missing.pdf", "source": "Док"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"missing\.pdf"):
        load_documents(manifest)


@pytest.mark.parametrize(
    "line",
    ["not json", '{"file": "a.pdf"}', '{"source": "Док"}'],
    ids=["not-json", "no-source", "no-file"],
)
def test_bad_line_fails(manifest, line):
    manifest.write_text(line, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_documents(manifest)
