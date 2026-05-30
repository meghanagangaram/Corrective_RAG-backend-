from openai import OpenAI

from app.config import settings
from app.models.schemas import RetrievedChunk


def _get_client() -> OpenAI | None:
    if not settings.openai_api_key:
        return None
    return OpenAI(api_key=settings.openai_api_key)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No context retrieved."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[{i}] (source: {chunk.source}, relevance: {chunk.score:.2f})\n{chunk.content}"
        )
    return "\n\n".join(parts)


def generate_draft_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    context = _format_context(chunks)
    client = _get_client()

    def fallback_generate():
        if not chunks:
            return (
                "I could not find relevant information in the knowledge base to answer "
                "your question. Please upload documents or configure a valid OPENAI_API_KEY."
            )
        top = chunks[0]
        return (
            f"Based on the retrieved context from {top.source}:\n\n"
            f"{top.content[:800]}"
        )

    if client is None:
        return fallback_generate()

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Answer ONLY using the provided context. "
                        "If the context is insufficient, say so clearly. Cite sources by name."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nContext:\n{context}",
                },
            ],
            temperature=0.3,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"OpenAI API generation failed ({e}), using local fallback.")
        return fallback_generate()


def revise_answer(
    query: str,
    draft: str,
    chunks: list[RetrievedChunk],
    feedback: str,
) -> str:
    context = _format_context(chunks)
    client = _get_client()

    def fallback_revise():
        return draft + "\n\n[Revision note: " + feedback + "]"

    if client is None:
        return fallback_revise()

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Revise the draft answer using the context and critic feedback. "
                        "Fix unsupported claims and stay grounded in evidence."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Context:\n{context}\n\n"
                        f"Draft answer:\n{draft}\n\n"
                        f"Critic feedback:\n{feedback}"
                    ),
                },
            ],
            temperature=0.2,
        )
        return (response.choices[0].message.content or draft).strip()
    except Exception as e:
        print(f"OpenAI API revision failed ({e}), using local fallback.")
        return fallback_revise()
