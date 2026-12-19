

import faiss
import numpy as np

from modules.embeddings import model


def create_vector_store(chunks, embeddings):

    if embeddings is None or len(embeddings) == 0:
        raise ValueError("No embeddings available.")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count do not match.")

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks
    }


def retrieve_context(question, vector_store, top_k=3):

    if not vector_store:
        return ""

    index = vector_store["index"]
    chunks = vector_store["chunks"]

    if not chunks:
        return ""

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype=np.float32
    )

    search_count = min(top_k, len(chunks))

    distances, indices = index.search(
        question_embedding,
        search_count
    )

    results = []

    for i in indices[0]:

        if 0 <= i < len(chunks):

            chunk = chunks[i]

            results.append(
                f"Source: {chunk['filename']}, "
                f"Page: {chunk['page']}\n"
                f"{chunk['text']}"
            )

    return "\n\n".join(results)
