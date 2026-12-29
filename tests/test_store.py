import numpy as np

from app.rag.chunker import CVChunk
from app.rag.store import SQLiteChunkStore


def test_sqlite_store_round_trip(tmp_path):
    database = tmp_path / "rag.sqlite3"
    store = SQLiteChunkStore(str(database))
    chunks = [
        CVChunk(
            chunk_id="skill-001",
            candidate_id="candidate-1",
            source_file="cv.pdf",
            section="skills",
            text="Skill: Python",
            source_quote="Python",
            metadata={"skill": "Python"},
        )
    ]
    embeddings = np.asarray([[0.2, 0.8]], dtype=float)
    store.replace_candidate_chunks("candidate-1", chunks, embeddings, "fake-model")

    loaded_chunks, loaded_embeddings = store.get_candidate_chunks(
        "candidate-1", "fake-model"
    )
    assert len(loaded_chunks) == 1
    assert loaded_chunks[0].text == "Skill: Python"
    assert loaded_chunks[0].metadata["skill"] == "Python"
    assert np.allclose(loaded_embeddings, embeddings)
