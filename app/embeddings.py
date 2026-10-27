from functools import lru_cache
from threading import Lock

import numpy as np

DIMENSIONS = 384
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model_lock = Lock()


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    if not texts:
        return np.empty((0, DIMENSIONS), dtype=np.float32)
    with model_lock:
        encoded = get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    vectors = np.asarray(encoded, dtype=np.float32)
    if vectors.shape != (len(texts), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("Embedding model must return finite 384-dimensional vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Embedding model returned a zero vector")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def load_vector(blob):
    vector = np.frombuffer(blob, dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all():
        raise ValueError("Stored embedding is not a finite 384-dimensional float32 vector")
    if not np.isclose(np.linalg.norm(vector), 1.0, atol=0.001):
        raise ValueError("Stored embedding is not normalized")
    return vector


def rank_rows(rows, query_vector, limit):
    if not rows:
        return []
    matrix = np.stack([load_vector(row["embedding"]) for row in rows])
    scores = matrix @ query_vector
    indices = np.argsort(-scores, kind="stable")[:limit]
    return [(rows[int(index)], float(scores[index])) for index in indices]
