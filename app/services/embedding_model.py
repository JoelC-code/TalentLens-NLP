"""Shared Sentence Transformer loader used by classification and RAG."""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the configured embedding model once per Python process."""
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv(
        "EMBEDDING_MODEL",
        "paraphrase-multilingual-MiniLM-L12-v2",
    )
    return SentenceTransformer(model_name)


def get_embedding_model_name() -> str:
    return os.getenv(
        "EMBEDDING_MODEL",
        "paraphrase-multilingual-MiniLM-L12-v2",
    )
