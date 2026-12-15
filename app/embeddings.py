import os
from functools import lru_cache
from threading import Lock

# Torch emits this informational macOS notice during import. It is unrelated to
# Ledger's operation; hide only that specific message while leaving other logs visible.
os.environ.setdefault("TORCH_DISTRIBUTED_DEBUG", "OFF")

import numpy as np

DIMENSIONS = 384
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model_lock = Lock()
# This model is required to run the app and is downloaded on first use. Once cached,
# use the local copy so startup does not check the Hugging Face Hub every time.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")


@lru_cache(maxsize=1)
def get_model():
    import logging
    import warnings

    # PyTorch prints this known informational notice directly to stderr on macOS.
    # Import under a narrow stderr redirect so actual application errors stay visible.
    import contextlib
    import io

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Redirects are currently not supported in MacOs.*")
        with contextlib.redirect_stderr(io.StringIO()):
            from sentence_transformers import SentenceTransformer

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    with contextlib.redirect_stderr(io.StringIO()):
        return SentenceTransformer(MODEL_NAME, local_files_only=True, token=False)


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
