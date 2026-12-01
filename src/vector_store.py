
import faiss
import numpy as np


class VectorStore:

    def __init__(self):
        self.index = None
        self.chunks = []

    def build_index(self, embeddings, chunks):

        embeddings = np.ascontiguousarray(
            embeddings, dtype="float32"
        )

        if len(chunks) == 0:
            raise ValueError("No document chunks available.")

        if len(embeddings) != len(chunks):
            raise ValueError("Embedding and chunk counts differ.")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.chunks = chunks

    def search(self, query_embedding, top_k=5):

        if self.index is None or self.index.ntotal == 0:
            return []

        top_k = min(top_k, self.index.ntotal)

        query_embedding = np.ascontiguousarray(
            query_embedding, dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            result = self.chunks[index].copy()
            result["score"] = float(score)

            results.append(result)

        return results
