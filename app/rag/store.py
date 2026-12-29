"""Small SQLite persistence layer for candidate CV chunks and embeddings.

For a production Laravel deployment, the same records can instead be saved in
Laravel's database. SQLite keeps the Python service self-contained for the ALP.
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.chunker import CVChunk


class SQLiteChunkStore:
    def __init__(self, database_path: str | None = None) -> None:
        self.database_path = database_path or os.getenv(
            "RAG_STORE_PATH", "storage/rag_chunks.sqlite3"
        )
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cv_chunks (
                    candidate_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    source_file TEXT,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_quote TEXT,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (candidate_id, chunk_id)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cv_chunks_candidate ON cv_chunks(candidate_id)"
            )

    def replace_candidate_chunks(
        self,
        candidate_id: str,
        chunks: list[CVChunk],
        embeddings: np.ndarray,
        model_name: str,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each CV chunk must have exactly one embedding.")

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM cv_chunks WHERE candidate_id = ?", (candidate_id,)
            )
            rows = []
            for chunk, embedding in zip(chunks, embeddings):
                rows.append(
                    (
                        candidate_id,
                        chunk.chunk_id,
                        chunk.source_file,
                        chunk.section,
                        chunk.text,
                        chunk.source_quote,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        json.dumps(np.asarray(embedding, dtype=float).tolist()),
                        model_name,
                    )
                )
            connection.executemany(
                """
                INSERT INTO cv_chunks (
                    candidate_id, chunk_id, source_file, section, text,
                    source_quote, metadata_json, embedding_json, model_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_candidate_chunks(
        self, candidate_id: str, model_name: str
    ) -> tuple[list[CVChunk], np.ndarray]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM cv_chunks
                WHERE candidate_id = ? AND model_name = ?
                ORDER BY chunk_id
                """,
                (candidate_id, model_name),
            ).fetchall()

        chunks: list[CVChunk] = []
        vectors: list[list[float]] = []
        for row in rows:
            chunks.append(
                CVChunk(
                    chunk_id=row["chunk_id"],
                    candidate_id=row["candidate_id"],
                    source_file=row["source_file"],
                    section=row["section"],
                    text=row["text"],
                    source_quote=row["source_quote"],
                    metadata=json.loads(row["metadata_json"]),
                )
            )
            vectors.append(json.loads(row["embedding_json"]))

        if not vectors:
            return [], np.empty((0, 0), dtype=float)
        return chunks, np.asarray(vectors, dtype=float)

    def delete_candidate(self, candidate_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM cv_chunks WHERE candidate_id = ?", (candidate_id,)
            )


def persistence_enabled() -> bool:
    return os.getenv("RAG_PERSIST_CHUNKS", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
