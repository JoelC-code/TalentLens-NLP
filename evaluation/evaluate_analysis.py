"""Summarise human ratings for LLM-without-RAG vs LLM-with-RAG.

CSV columns: system,case_id,accuracy,relevance,completeness
Allowed systems: llm_without_rag, llm_with_rag
Ratings are integers from 1 through 5.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics

METRICS = ("accuracy", "relevance", "completeness")
SYSTEMS = ("llm_without_rag", "llm_with_rag")


def evaluate_ratings(csv_path: Path) -> dict:
    scores = defaultdict(lambda: defaultdict(list))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"system", "case_id", *METRICS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            system = row["system"].strip()
            if system not in SYSTEMS:
                raise ValueError(f"Row {row_number}: unknown system '{system}'.")
            for metric in METRICS:
                score = int(row[metric])
                if score < 1 or score > 5:
                    raise ValueError(f"Row {row_number}: {metric} must be between 1 and 5.")
                scores[system][metric].append(score)

    means = {}
    for system in SYSTEMS:
        means[system] = {
            metric: round(statistics.mean(scores[system][metric]), 3)
            if scores[system][metric] else None
            for metric in METRICS
        }

    differences = {}
    for metric in METRICS:
        baseline = means[SYSTEMS[0]][metric]
        rag = means[SYSTEMS[1]][metric]
        differences[metric] = round(rag - baseline, 3) if baseline is not None and rag is not None else None

    return {
        "ratings_per_system": {
            system: {metric: len(scores[system][metric]) for metric in METRICS}
            for system in SYSTEMS
        },
        "mean_scores": means,
        "rag_minus_baseline": differences,
        "scale": "1 (lowest) to 5 (highest)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV file containing human ratings")
    args = parser.parse_args()
    print(json.dumps(evaluate_ratings(Path(args.csv)), indent=2))


if __name__ == "__main__":
    main()
