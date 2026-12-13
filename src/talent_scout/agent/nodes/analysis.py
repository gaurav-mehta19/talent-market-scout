import logging
from typing import Any

from talent_scout.agent import prompts
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.nodes.common import usage_entry
from talent_scout.agent.schemas import BatchExtractionDraft, PostingExtractionDraft
from talent_scout.agent.state import BatchTask, ScoutState
from talent_scout.domain.errors import LLMGenerationError
from talent_scout.domain.models import (
    BatchOutcome,
    PostedSalary,
    PostingExtraction,
    SalarySource,
)
from talent_scout.domain.services.relevance import TitleRelevanceMatcher

logger = logging.getLogger(__name__)

_MAX_SKILLS = 12


class PrepareAnalysisNode:
    def __call__(self, state: ScoutState) -> dict[str, Any]:
        limits = state["limits"]
        postings = state.get("postings", [])
        if state.get("halt_reason") or not postings:
            return {"analysis_postings": []}
        plan = state.get("approved_plan") or state["search_plan"]
        selected = TitleRelevanceMatcher(plan.all_titles).prioritise(
            postings, limits.max_analysed_postings
        )
        assumptions: list[str] = []
        warnings: list[str] = []
        if len(postings) > len(selected):
            assumptions.append(
                f"Analysed the {len(selected)} most relevant and recent of {len(postings)} unique "
                "postings to keep analysis cost bounded."
            )
        relevant = state.get("title_relevant_count", 0)
        if relevant < limits.min_relevant_postings:
            retries = state.get("fetch_attempt", 0)
            warnings.append(
                f"Only {relevant} title-matched postings were found after {retries} broadening "
                f"retr{'y' if retries == 1 else 'ies'} (target minimum "
                f"{limits.min_relevant_postings}); treat the findings as directional."
            )
        return {"analysis_postings": selected, "assumptions": assumptions, "warnings": warnings}


class AnalyseBatchNode:
    def __init__(self, deps: ScoutDependencies) -> None:
        self._llm = deps.extraction_llm

    def __call__(self, state: BatchTask) -> dict[str, Any]:
        index = state["batch_index"]
        postings = state["postings"]
        posting_ids = [posting.posting_id for posting in postings]
        name = f"analyse_batch_{index + 1}"
        messages = prompts.batch_messages(state["request"], state["search_plan"], postings)
        try:
            result = self._llm.generate(BatchExtractionDraft, messages, task=name)
        except LLMGenerationError as error:
            logger.warning("Batch %d failed: %s", index + 1, error)
            return {
                "batch_outcomes": [
                    BatchOutcome(batch_index=index, posting_ids=posting_ids, error=str(error)[:300])
                ],
                "warnings": [
                    f"Analysis batch {index + 1} ({len(postings)} postings) failed; those postings "
                    "use title matching only and contribute no skills or text salaries."
                ],
            }
        known = set(posting_ids)
        extractions: dict[str, PostingExtraction] = {}
        for draft in result.value.postings:
            if draft.posting_id in known and draft.posting_id not in extractions:
                extractions[draft.posting_id] = self._to_extraction(draft)
        missing = len(known) - len(extractions)
        warnings = (
            [f"Batch {index + 1}: the model skipped {missing} postings; title matching used."]
            if missing
            else []
        )
        return {
            "batch_outcomes": [
                BatchOutcome(
                    batch_index=index,
                    posting_ids=posting_ids,
                    extractions=list(extractions.values()),
                    model=result.model,
                )
            ],
            "warnings": warnings,
            "llm_usage": [usage_entry(name, result.usage)],
        }

    @staticmethod
    def _to_extraction(draft: PostingExtractionDraft) -> PostingExtraction:
        salary = draft.stated_salary
        stated = None
        if salary is not None and (salary.minimum or salary.maximum) and salary.currency.strip():
            stated = PostedSalary(
                minimum=salary.minimum if salary.minimum and salary.minimum > 0 else None,
                maximum=salary.maximum if salary.maximum and salary.maximum > 0 else None,
                currency=salary.currency.strip().upper(),
                period=salary.period,
                is_estimate=False,
                source=SalarySource.DESCRIPTION,
            )
        return PostingExtraction(
            posting_id=draft.posting_id,
            is_relevant=draft.is_relevant,
            seniority=draft.seniority,
            work_mode=draft.work_mode,
            skills=[skill.strip() for skill in draft.skills if skill.strip()][:_MAX_SKILLS],
            stated_salary=stated,
        )
