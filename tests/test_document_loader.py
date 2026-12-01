
import pytest
from src.document_loader import load_document


def test_txt_extraction():
    content = b"Artificial Intelligence is powerful."

    result = load_document(content, "notes.txt")

    assert len(result) == 1
    assert result[0]["text"] == content.decode("utf-8")
    assert result[0]["source"] == "notes.txt"


def test_empty_document():
    result = load_document(b"", "empty.txt")

    assert result == []


def test_unsupported_format():
    with pytest.raises(ValueError):
        load_document(b"sample content", "photo.jpg")


def test_uppercase_extension():
    result = load_document(b"AI and Machine Learning", "NOTES.TXT")

    assert len(result) == 1


def test_whitespace_document():
    result = load_document(b"   \n   ", "empty.txt")

    assert result == []
