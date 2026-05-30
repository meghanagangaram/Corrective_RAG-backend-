from app.config import settings
from app.models.schemas import RetrievedChunk
from app.services.vector_store import vector_store


def retrieve_context(query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    results = vector_store.search(query, top_k=top_k or settings.retrieval_top_k)
    return [RetrievedChunk(**item) for item in results]
