"""Compare TF-IDF retrieval with Sentence Transformer retrieval.

Dataset format: one JSON object per line. See dataset/retrieval_template.jsonl.
"""

import argparse
import json
from pathlib import Path
import statistics

from app.rag.chunker import CVChunk
from app.rag.retriever import rank_chunks_for_query
from evaluation.baseline_tfidf import rank_tfidf


def retrieval_metrics(ranked_ids: list[str], relevant_ids: set[str], k: int) -> tuple[float, float]:
    if not relevant_ids or k <= 0:
        return 0.0, 0.0
    top_ids = ranked_ids[:k]
    hits = len(set(top_ids) & relevant_ids)
    precision_at_k = hits / k
    recall_at_k = hits / len(relevant_ids)
    return precision_at_k, recall_at_k


def load_dataset(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
    if not records:
        raise ValueError("Evaluation dataset is empty.")
    return records


def evaluate(dataset: list[dict], top_k: int = 3) -> dict:
    from app.services.embedding_model import get_embedding_model

    embedding_model = get_embedding_model()
    result_values = {
        "tfidf": {"precision": [], "recall": []},
        "sentence_transformer": {"precision": [], "recall": []},
    }
    query_count = 0

    for case in dataset:
        for requirement in case.get("requirements", []):
            documents = requirement.get("chunks", [])
            relevant_ids = set(requirement.get("relevant_chunk_ids", []))
            query = str(requirement.get("text", "")).strip()
            if not query or not documents or not relevant_ids:
                continue

            tfidf_ranked = rank_tfidf(query, documents, top_k=top_k)
            tfidf_p, tfidf_r = retrieval_metrics(tfidf_ranked, relevant_ids, top_k)
            result_values["tfidf"]["precision"].append(tfidf_p)
            result_values["tfidf"]["recall"].append(tfidf_r)

            chunks = [
                CVChunk(
                    chunk_id=str(item["chunk_id"]),
                    candidate_id=str(case.get("case_id", "evaluation")),
                    source_file=None,
                    section=str(item.get("section", "unknown")),
                    text=str(item.get("text", "")),
                    source_quote=item.get("source_quote"),
                    metadata={},
                )
                for item in documents
            ]
            semantic_ranked = rank_chunks_for_query(
                query,
                chunks,
                model=embedding_model,
                top_k=top_k,
                min_similarity=-1.0,
            )
            semantic_ids = [item.chunk.chunk_id for item in semantic_ranked]
            semantic_p, semantic_r = retrieval_metrics(semantic_ids, relevant_ids, top_k)
            result_values["sentence_transformer"]["precision"].append(semantic_p)
            result_values["sentence_transformer"]["recall"].append(semantic_r)
            query_count += 1

    if query_count == 0:
        raise ValueError("No evaluable requirements found. Check relevant_chunk_ids in the dataset.")

    output = {"queries_evaluated": query_count, "top_k": top_k, "methods": {}}
    for method, metrics in result_values.items():
        output["methods"][method] = {
            "precision_at_k": round(statistics.mean(metrics["precision"]), 4),
            "recall_at_k": round(statistics.mean(metrics["recall"]), 4),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="evaluation/dataset/retrieval_template.jsonl")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    result = evaluate(load_dataset(Path(args.dataset)), top_k=args.top_k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
