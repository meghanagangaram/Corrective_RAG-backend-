import json
import re
from pathlib import Path

import numpy as np

from app.config import settings
from app.services.embeddings import embed_texts, embed_query

STORE_FILE = "store.json"


class VectorStore:
    def __init__(self) -> None:
        self.persist_dir = Path(settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.persist_dir / STORE_FILE
        self.documents: list[str] = []
        self.sources: list[str] = []
        self.embeddings: np.ndarray | None = None
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        data = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.documents = data.get("documents", [])
        self.sources = data.get("sources", [])
        vectors = data.get("embeddings", [])
        self.embeddings = np.array(vectors, dtype=np.float32) if vectors else None

    def _save(self) -> None:
        payload = {
            "documents": self.documents,
            "sources": self.sources,
            "embeddings": self.embeddings.tolist() if self.embeddings is not None else [],
        }
        self.store_path.write_text(json.dumps(payload), encoding="utf-8")

    def add_documents(self, texts: list[str], source: str) -> int:
        if not texts:
            return 0

        new_embeddings = np.array(embed_texts(texts), dtype=np.float32)
        self.documents.extend(texts)
        self.sources.extend([source] * len(texts))

        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        self._save()
        return len(texts)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or settings.retrieval_top_k
        if not self.documents or self.embeddings is None:
            return []

        query_vec = np.array(embed_query(query), dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vec)
        norms = np.where(norms == 0, 1e-10, norms)
        similarities = np.dot(self.embeddings, query_vec) / norms

        top_indices = np.argsort(similarities)[::-1][: min(k, len(self.documents))]
        chunks = []
        for idx in top_indices:
            score = float(similarities[idx])
            chunks.append(
                {
                    "content": self.documents[idx],
                    "source": self.sources[idx],
                    "score": round(max(0.0, score), 4),
                }
            )
        return chunks

    def count(self) -> int:
        return len(self.documents)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start >= len(text):
            break
    return chunks


vector_store = VectorStore()
