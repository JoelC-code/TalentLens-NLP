"""Call Gemini and enforce server-side grounding of its RAG output."""

from app.rag.evidence_guard import validate_selected_evidence
from app.rag.requirements import JobRequirement
from app.rag.retriever import RequirementRetrieval
from app.rag.schemas import RAGLLMResponse
from app.services.llm import ask_gemini


def analyze_with_gemini(
    prompt: str,
    requirements: list[JobRequirement],
    retrievals: list[RequirementRetrieval],
) -> tuple[dict, list[dict]]:
    raw_response = ask_gemini(prompt, schema=RAGLLMResponse)
    parsed = RAGLLMResponse.model_validate_json(raw_response)

    requirement_by_id = {item.requirement_id: item for item in requirements}
    retrieval_by_id = {item.requirement.requirement_id: item for item in retrievals}

    # Keep only the first response for each known requirement ID. Unknown IDs
    # and duplicate assessments must not create extra criteria in the result.
    decision_by_id = {}
    for decision in parsed.requirements:
        if decision.requirement_id in requirement_by_id:
            decision_by_id.setdefault(decision.requirement_id, decision)

    grounded_requirements: list[dict] = []
    status_by_id: dict[str, str] = {}

    for requirement in requirements:
        decision = decision_by_id.get(requirement.requirement_id)
        retrieval = retrieval_by_id.get(requirement.requirement_id)
        matches = retrieval.matches if retrieval else []
        available = {
            match.chunk.chunk_id: match.to_dict()
            for match in matches
        }

        if not matches:
            status = "not_found"
            explanation = "No relevant CV evidence was retrieved for this requirement. It is not documented in the retrieved CV content."
            selected_ids: list[str] = []
        elif decision is None:
            status = "not_found"
            explanation = "The model did not return an assessment for this requirement. No fulfilment can be confirmed."
            selected_ids = []
        else:
            status = decision.status
            explanation = decision.explanation.strip() or "No explanation was returned."
            selected_ids = list(dict.fromkeys(
                chunk_id
                for chunk_id in decision.evidence_chunk_ids
                if chunk_id in available
            ))

            if status in {"fulfilled", "partially_fulfilled"} and not selected_ids:
                status = "not_found"
                explanation = (
                    "The model did not cite valid retrieved evidence for this requirement. "
                    "It must therefore be treated as not documented in the CV."
                )

            # Add a second, deterministic evidence check for named technical
            # skills. Semantic retrieval can find adjacent concepts (for
            # example, Excel near SQL), but adjacency is not proof of a skill.
            if status in {"fulfilled", "partially_fulfilled"} and selected_ids:
                evidence_check = validate_selected_evidence(
                    requirement.text,
                    [available[chunk_id] for chunk_id in selected_ids],
                )
                if evidence_check["strict"]:
                    selected_ids = [
                        item["chunk_id"] for item in evidence_check["evidence"]
                    ]
                    if evidence_check["level"] == "none":
                        status = "not_found"
                        selected_ids = []
                        explanation = evidence_check["reason"]
                    elif evidence_check["level"] == "partial":
                        if status == "fulfilled":
                            status = "partially_fulfilled"
                        explanation = evidence_check["reason"]

            if status == "not_found":
                selected_ids = []

        status_by_id[requirement.requirement_id] = status
        grounded_requirements.append(
            {
                "requirement_id": requirement.requirement_id,
                "requirement": requirement.text,
                "status": status,
                "explanation": explanation,
                "evidence": [available[chunk_id] for chunk_id in selected_ids],
                "retrieved_candidates": list(available.values()),
            }
        )

    valid_chunk_ids_by_requirement = {
        item["requirement_id"]: {evidence["chunk_id"] for evidence in item["evidence"]}
        for item in grounded_requirements
    }

    grounded_questions: list[dict] = []
    for question in parsed.interview_questions:
        requirement_id = question.requirement_id
        if requirement_id not in requirement_by_id:
            # All RAG interview questions must map to an HR-supplied criterion.
            continue

        allowed_ids = valid_chunk_ids_by_requirement.get(requirement_id, set())
        requirement_status = status_by_id.get(requirement_id, "not_found")
        evidence_ids = [
            chunk_id
            for chunk_id in dict.fromkeys(question.evidence_chunk_ids)
            if chunk_id in allowed_ids
        ]
        if requirement_status == "not_found":
            evidence_ids = []

        # Questions about documented/partially documented experience must cite
        # retrieved chunks. A question for a not-found requirement may have no
        # evidence, because its purpose is to clarify an information gap.
        if requirement_status != "not_found" and not evidence_ids:
            continue

        based_on = question.based_on.strip()
        if requirement_status == "not_found":
            based_on = f"No supporting evidence was found for: {requirement_by_id[requirement_id].text}"

        grounded_questions.append(
            {
                "category": question.category,
                "question": question.question,
                "based_on": based_on,
                "requirement_id": requirement_id,
                "evidence_chunk_ids": evidence_ids,
            }
        )

    # Derive these lists from the validated requirement results rather than
    # trusting free-form LLM claims that could introduce unseen criteria.
    grounded_strengths = [
        f"{item['requirement']}: {item['explanation']}"
        for item in grounded_requirements
        if item["status"] == "fulfilled"
    ]
    grounded_gaps = [
        f"{item['requirement']}: {item['explanation']}"
        for item in grounded_requirements
        if item["status"] in {"partially_fulfilled", "not_found"}
    ]

    fulfilled_count = sum(item["status"] == "fulfilled" for item in grounded_requirements)
    partial_count = sum(item["status"] == "partially_fulfilled" for item in grounded_requirements)
    not_found_count = sum(item["status"] == "not_found" for item in grounded_requirements)
    total_count = len(grounded_requirements)
    overall_summary = (
        f"Reviewed {total_count} job criteria: {fulfilled_count} clearly supported, "
        f"{partial_count} partially supported, and {not_found_count} not documented "
        "in the CV. This is an evidence summary, not a hiring decision."
    )

    result = {
        "overall_summary": overall_summary,
        "requirements": grounded_requirements,
        "strengths": grounded_strengths,
        "gaps": grounded_gaps,
    }
    return result, grounded_questions
