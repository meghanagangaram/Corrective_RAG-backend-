import json

from openai import OpenAI

from app.config import settings


def _get_client() -> OpenAI | None:
    if not settings.openai_api_key:
        return None
    return OpenAI(api_key=settings.openai_api_key)


def _llm_json(system: str, user: str, fallback: dict) -> dict:
    client = _get_client()
    if client is None:
        return fallback

    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)
    except Exception:
        return fallback


def rewrite_query(query: str) -> str:
    fallback = {"rewritten_query": query.strip()}
    result = _llm_json(
        system=(
            "You improve search queries for retrieval. Return JSON: "
            '{"rewritten_query": "..."} with a clearer, keyword-rich query.'
        ),
        user=f"Original query: {query}",
        fallback=fallback,
    )
    return result.get("rewritten_query", query).strip() or query


def refine_query_for_retrieval(query: str, failure_reason: str) -> str:
    fallback = {"refined_query": query.strip()}
    result = _llm_json(
        system=(
            "You refine retrieval queries after a failed answer verification. "
            'Return JSON: {"refined_query": "..."}.'
        ),
        user=(
            f"Original query: {query}\n"
            f"Failure reason: {failure_reason}\n"
            "Produce a better search query to retrieve missing evidence."
        ),
        fallback=fallback,
    )
    return result.get("refined_query", query).strip() or query
