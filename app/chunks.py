import re

from app import embeddings


def split_text(text, size=750, overlap=100):
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundaries = list(re.finditer(r"[.!?]\s+|\s+", text[start + size // 2 : end]))
            if boundaries:
                end = start + size // 2 + boundaries[-1].end()
        raw = text[start:end]
        if raw.strip():
            left = start + len(raw) - len(raw.lstrip())
            right = end - (len(raw) - len(raw.rstrip()))
            chunks.append({"text": text[left:right], "start_offset": left, "end_offset": right})
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def prepare_chunks(message):
    chunks = split_text(message["content"])
    vectors = embeddings.embed_texts([chunk["text"] for chunk in chunks])
    return [
        chunk | {"embedding": vector.tobytes()}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def save_chunks(database, message, chunks):
    if database.execute(
        "SELECT 1 FROM chunks WHERE message_id=? AND user_id=?", (message["id"], message["user_id"])
    ).fetchone():
        return
    for chunk in chunks:
        database.execute(
            """INSERT INTO chunks(message_id,user_id,text,embedding,created_at,start_offset,end_offset)
            VALUES(?,?,?,?,?,?,?)""",
            (
                message["id"],
                message["user_id"],
                chunk["text"],
                chunk["embedding"],
                message["created_at"],
                chunk["start_offset"],
                chunk["end_offset"],
            ),
        )
