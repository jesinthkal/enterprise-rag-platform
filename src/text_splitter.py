
def split_documents(
    documents,
    chunk_size=150,
    overlap=30
):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap size")

    chunks = []
    chunk_id = 0

    for document in documents:
        words = document["text"].split()

        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "source": document["source"],
                "page": document.get("page")
            })

            chunk_id += 1

            if end >= len(words):
                break

            start += chunk_size - overlap

    return chunks
