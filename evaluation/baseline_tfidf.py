"""TF-IDF + cosine-similarity retrieval baseline for the proposal."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def rank_tfidf(query: str, documents: list[dict], top_k: int = 3) -> list[str]:
    if not query or not documents or top_k <= 0:
        return []
    texts = [str(item.get("text", "")) for item in documents]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    order = scores.argsort()[::-1][: min(top_k, len(documents))]
    return [str(documents[int(index)]["chunk_id"]) for index in order]
