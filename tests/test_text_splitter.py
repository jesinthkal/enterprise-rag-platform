
import pytest
from src.text_splitter import split_documents


def sample_document():
    return [{
        "text": "one two three four five six seven eight nine ten",
        "source": "notes.txt",
        "page": 1
    }]


def test_chunk_creation():
    chunks = split_documents(
        sample_document(),
        chunk_size=4,
        overlap=1
    )

    assert len(chunks) == 3


def test_chunk_overlap():
    chunks = split_documents(
        sample_document(),
        chunk_size=4,
        overlap=1
    )

    assert chunks[0]["text"].split()[-1] == \
        chunks[1]["text"].split()[0]


def test_source_preservation():
    chunks = split_documents(
        sample_document(),
        chunk_size=4,
        overlap=1
    )

    assert chunks[0]["source"] == "notes.txt"
    assert chunks[0]["page"] == 1


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_documents(
            sample_document(),
            chunk_size=0
        )


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_documents(
            sample_document(),
            chunk_size=4,
            overlap=4
        )


def test_empty_documents():
    assert split_documents([]) == []
