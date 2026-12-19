

import faiss
import numpy as np


def create_vector_store(embeddings, chunks):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(
        np.array(embeddings).astype("float32")
    )

    return index, chunks


def retrieve_context(question, model, index, chunks, top_k=3):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    search_count = min(top_k, len(chunks))

    distances, indices = index.search(
        question_embedding,
        search_count
    )

    results = []

    for i in indices[0]:

        if i >= 0 and i < len(chunks):
            results.append(chunks[i])

    return results
