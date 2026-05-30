import json

from openai import OpenAI

from app.config import settings
from app.models.schemas import CheckResult, RetrievedChunk, VerificationResult


def _get_client() -> OpenAI | None:
    if not settings.openai_api_key:
        return None
    return OpenAI(api_key=settings.openai_api_key)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No context available."
    return "\n\n".join(
        f"- ({c.source}) {c.content[:400]}" for c in chunks
    )


def _heuristic_verify(
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> VerificationResult:
    has_context = len(chunks) > 0
    avg_score = sum(c.score for c in chunks) / len(chunks) if chunks else 0.0
    answer_len = len(answer.strip())

    relevance = answer_len > 20 and query.lower()[:20] in answer.lower() or answer_len > 50
    grounding = has_context and avg_score >= 0.25
    hallucination = has_context and "I don't know" not in answer and "insufficient" not in answer.lower()
    consistency = answer_len > 10 and not answer.strip().endswith("...")

    checks = [
        CheckResult(
            name="Relevance",
            passed=relevance,
            score=0.7 if relevance else 0.3,
            reason="Answer addresses the query (heuristic).",
        ),
        CheckResult(
            name="Evidence grounding",
            passed=grounding,
            score=min(1.0, avg_score + 0.2) if has_context else 0.1,
            reason="Retrieved chunks support the answer (similarity heuristic).",
        ),
        CheckResult(
            name="Hallucination check",
            passed=hallucination and has_context,
            score=0.6 if has_context else 0.2,
            reason="Answer appears grounded when context exists (heuristic).",
        ),
        CheckResult(
            name="Consistency check",
            passed=consistency,
            score=0.75 if consistency else 0.4,
            reason="Answer is complete and internally coherent (heuristic).",
        ),
    ]

    overall = sum(c.score for c in checks) / len(checks)
    passed = all(c.passed for c in checks) and overall >= 0.55
    action = "pass" if passed else ("re_retrieve" if avg_score < 0.35 else "revise_answer")

    return VerificationResult(
        passed=passed,
        checks=checks,
        overall_score=round(overall, 3),
        action=action,
    )


def verify_answer(
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> VerificationResult:
    client = _get_client()
    if client is None:
        return _heuristic_verify(query, answer, chunks)

    context = _format_context(chunks)
    try:
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a verification critic for RAG answers. Evaluate the draft "
                        "against the query and retrieved context. Return JSON:\n"
                        "{\n"
                        '  "passed": boolean,\n'
                        '  "overall_score": 0.0-1.0,\n'
                        '  "action": "pass" | "re_retrieve" | "revise_answer",\n'
                        '  "checks": [\n'
                        '    {"name": "Relevance", "passed": bool, "score": float, "reason": "..."},\n'
                        '    {"name": "Evidence grounding", "passed": bool, "score": float, "reason": "..."},\n'
                        '    {"name": "Hallucination check", "passed": bool, "score": float, "reason": "..."},\n'
                        '    {"name": "Consistency check", "passed": bool, "score": float, "reason": "..."}\n'
                        "  ]\n"
                        "}\n"
                        "Use re_retrieve when evidence is weak/missing; revise_answer when "
                        "evidence exists but the draft is poorly written or partially unsupported."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Query: {query}\n\n"
                        f"Retrieved context:\n{context}\n\n"
                        f"Draft answer:\n{answer}"
                    ),
                },
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = json.loads(response.choices[0].message.content or "{}")
        checks = [CheckResult(**c) for c in raw.get("checks", [])]
        if len(checks) < 4:
            return _heuristic_verify(query, answer, chunks)

        return VerificationResult(
            passed=bool(raw.get("passed", False)),
            checks=checks,
            overall_score=float(raw.get("overall_score", 0.0)),
            action=raw.get("action", "revise_answer"),
        )
    except Exception:
        return _heuristic_verify(query, answer, chunks)
