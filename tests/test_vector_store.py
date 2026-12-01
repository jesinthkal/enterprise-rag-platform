
import numpy as np
import pytest
from src.vector_store import VectorStore


def create_sample_store():
    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ], dtype="float32")

    chunks = [
        {
            "id": 0,
            "text": "Artificial Intelligence",
            "source": "ai.txt"
        },
        {
            "id": 1,
            "text": "Business Analytics",
            "source": "business.txt"
        }
    ]

    store = VectorStore()
    store.build_index(embeddings, chunks)

    return store


def test_index_creation():
    store = create_sample_store()

    assert store.index.ntotal == 2


def test_similarity_search():
    store = create_sample_store()

    query = np.array(
        [[1.0, 0.0]],
        dtype="float32"
    )

    results = store.search(query, top_k=1)

    assert len(results) == 1
    assert results[0]["source"] == "ai.txt"


def test_similarity_score():
    store = create_sample_store()

    query = np.array(
        [[1.0, 0.0]],
        dtype="float32"
    )

    results = store.search(query, top_k=1)

    assert results[0]["score"] == pytest.approx(1.0)


def test_empty_index():
    store = VectorStore()

    query = np.array(
        [[1.0, 0.0]],
        dtype="float32"
    )

    assert store.search(query) == []


def test_top_k_limit():
    store = create_sample_store()

    query = np.array(
        [[1.0, 0.0]],
        dtype="float32"
    )

    results = store.search(query, top_k=10)

    assert len(results) == 2
