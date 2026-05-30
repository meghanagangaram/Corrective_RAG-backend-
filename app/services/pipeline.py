from app.config import settings
from app.models.schemas import (
    PipelineEvent,
    PipelineStep,
    QueryResponse,
    VerificationResult,
)
from app.services.critic import verify_answer
from app.services.generator import generate_draft_answer, revise_answer
from app.services.query_rewriter import refine_query_for_retrieval, rewrite_query
from app.services.retriever import retrieve_context


class CorrectiveRAGPipeline:
    def run(self, query: str, max_iterations: int | None = None) -> QueryResponse:
        max_iters = max_iterations or settings.max_correction_iterations
        events: list[PipelineEvent] = []
        rewritten = rewrite_query(query)

        events.append(
            PipelineEvent(
                step=PipelineStep.QUERY_RECEIVED,
                message="User query received.",
                data={"query": query},
            )
        )
        events.append(
            PipelineEvent(
                step=PipelineStep.QUERY_REWRITTEN,
                message="Query analyzed and rewritten for retrieval.",
                data={"rewritten_query": rewritten},
            )
        )

        current_query = rewritten
        chunks = []
        draft = ""
        verification: VerificationResult | None = None
        iteration = 0
        chunks_changed = True

        while iteration < max_iters:
            iteration += 1

            if chunks_changed or iteration == 1:
                events.append(
                    PipelineEvent(
                        step=PipelineStep.RETRIEVING,
                        message=f"Retrieving context (iteration {iteration}).",
                        data={"query": current_query},
                    )
                )
                chunks = retrieve_context(current_query)
                events.append(
                    PipelineEvent(
                        step=PipelineStep.CONTEXT_RETRIEVED,
                        message=f"Retrieved {len(chunks)} context chunks.",
                        data={"chunks": [c.model_dump() for c in chunks]},
                    )
                )
                chunks_changed = False

                events.append(
                    PipelineEvent(
                        step=PipelineStep.GENERATING,
                        message="Generating draft answer with LLM.",
                    )
                )
                draft = generate_draft_answer(query, chunks)
                events.append(
                    PipelineEvent(
                        step=PipelineStep.DRAFT_READY,
                        message="Draft answer produced.",
                        data={"draft": draft},
                    )
                )

            events.append(
                PipelineEvent(
                    step=PipelineStep.VERIFYING,
                    message="Running verification / critic layer.",
                )
            )
            verification = verify_answer(query, draft, chunks)
            events.append(
                PipelineEvent(
                    step=PipelineStep.VERIFYING,
                    message="Verification complete.",
                    data=verification.model_dump(),
                )
            )

            if verification.passed:
                events.append(
                    PipelineEvent(
                        step=PipelineStep.FINAL_ANSWER,
                        message="Answer passed all checks.",
                        data={"answer": draft},
                    )
                )
                break

            if iteration >= max_iters:
                events.append(
                    PipelineEvent(
                        step=PipelineStep.FINAL_ANSWER,
                        message="Max correction iterations reached; returning best draft.",
                        data={"answer": draft, "warning": "verification_failed"},
                    )
                )
                break

            failed_checks = [c.name for c in verification.checks if not c.passed]
            feedback = "; ".join(
                f"{c.name}: {c.reason}" for c in verification.checks if not c.passed
            )

            events.append(
                PipelineEvent(
                    step=PipelineStep.CORRECTION,
                    message="Verification failed — entering correction loop.",
                    data={
                        "failed_checks": failed_checks,
                        "action": verification.action,
                    },
                )
            )

            if verification.action == "re_retrieve":
                new_query = refine_query_for_retrieval(
                    current_query,
                    feedback or "Evidence insufficient.",
                )
                if new_query.strip().lower() != current_query.strip().lower():
                    current_query = new_query
                    chunks_changed = True
                    events.append(
                        PipelineEvent(
                            step=PipelineStep.CORRECTION,
                            message="Refined query for re-retrieval.",
                            data={"refined_query": current_query},
                        )
                    )
                else:
                    events.append(
                        PipelineEvent(
                            step=PipelineStep.CORRECTION,
                            message="Query refinement yielded no change; falling back to answer revision.",
                        )
                    )
                    draft = revise_answer(query, draft, chunks, feedback)
                    events.append(
                        PipelineEvent(
                            step=PipelineStep.CORRECTION,
                            message="Revised answer based on feedback.",
                            data={"revised_draft": draft},
                        )
                    )
                    # Verify the revised answer right away
                    verification = verify_answer(query, draft, chunks)
                    if verification.passed:
                        events.append(
                            PipelineEvent(
                                step=PipelineStep.FINAL_ANSWER,
                                message="Revised answer passed verification.",
                                data={"answer": draft},
                            )
                        )
                        break
            else:
                draft = revise_answer(query, draft, chunks, feedback)
                events.append(
                    PipelineEvent(
                        step=PipelineStep.CORRECTION,
                        message="Revised answer based on feedback.",
                        data={"revised_draft": draft},
                    )
                )
                # Verify the revised answer right away
                verification = verify_answer(query, draft, chunks)
                if verification.passed:
                    events.append(
                        PipelineEvent(
                            step=PipelineStep.FINAL_ANSWER,
                            message="Revised answer passed verification.",
                            data={"answer": draft},
                        )
                    )
                    break

        return QueryResponse(
            query=query,
            rewritten_query=rewritten,
            answer=draft,
            passed_verification=verification.passed if verification else False,
            iterations=iteration,
            events=events,
            retrieved_chunks=chunks,
            verification=verification,
        )


pipeline = CorrectiveRAGPipeline()
