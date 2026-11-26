"""Page-preserving sliding windows. Defaults are deliberately below MiniLM's token limit.
Word windows are approximate, not a guarantee against token truncation in every language.
"""


def chunk_documents(segments, chunk_size=120, overlap=20):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks, metadata = [], []
    for segment in segments:
        words = segment.get("text", "").split()
        for start in range(0, len(words), chunk_size - overlap):
            chunks.append(" ".join(words[start : start + chunk_size]))
            metadata.append({k: v for k, v in segment.items() if k != "text"})
            if start + chunk_size >= len(words):
                break
    return chunks, metadata
