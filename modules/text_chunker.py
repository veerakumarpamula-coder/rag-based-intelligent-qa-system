

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(pages):

    chunks = []

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "text": chunk_text,
                    "filename": page_data["filename"],
                    "page": page_data["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks
