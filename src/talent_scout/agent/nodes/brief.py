import logging
from typing import Any

from talent_scout.agent import prompts
from talent_scout.agent.brief_composer import BriefComposer, BriefContext
from talent_scout.agent.dependencies import ScoutDependencies
from talent_scout.agent.nodes.common import usage_entry
from talent_scout.agent.schemas import BriefDraft
from talent_scout.agent.state import PlanReviewDecision, ScoutState
from talent_scout.domain.errors import FxRateUnavailableError, LLMGenerationError
from talent_scout.domain.models import (
    AnalysedPosting,
    ConvertedSalary,
    HiringOutlook,
    MarketStats,
    PostingExtraction,
    SearchOutcome,
    SearchPlan,
)
from talent_scout.domain.services.facts import FactSheetBuilder
from talent_scout.domain.services.market_stats import MarketStatsCalculator, MarketStatsInput
from talent_scout.domain.services.markets import Market
from talent_scout.domain.services.outlook import OutlookAssessor
from talent_scout.domain.services.relevance import TitleRelevanceMatcher
from talent_scout.infrastructure.fx.provider import FxRateProvider

logger = logging.getLogger(__name__)

_TASK = "write_brief"


class AggregateMarketNode:
    def __init__(
        self,
        deps: ScoutDependencies,
        calculator: MarketStatsCalculator | None = None,
        fact_builder: FactSheetBuilder | None = None,
        assessor: OutlookAssessor | None = None,
    ) -> None:
        self._markets = deps.markets
        self._fx = deps.fx_provider
        self._clock = deps.clock
        self._calculator = calculator or MarketStatsCalculator()
        self._facts = fact_builder or FactSheetBuilder()
        self._assessor = assessor or OutlookAssessor()

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        request = state["request"]
        plan = state.get("approved_plan") or state.get("search_plan")
        analysed = self._analysed(state, plan)
        market = self._market(request.country_code, request.currency)
        total, total_label = self._market_total(state.get("search_outcomes", []), plan)
        stats = self._calculator.calculate(
            MarketStatsInput(
                market=market,
                postings_fetched=state.get("postings_fetched", 0),
                unique_postings=state.get("postings", []),
                analysed=analysed,
                market_total_available=total,
                market_total_query=total_label,
                failed_batches=sum(not o.succeeded for o in state.get("batch_outcomes", [])),
                location_broadened=state.get("location_broadened", False),
                now=self._clock(),
            )
        )
        warnings: list[str] = []
        stats = self._convert(stats, request.currency, warnings)
        assessment = self._assessor.assess(stats)
        return {
            "market_stats": stats,
            "relevant_posting_ids": [
                item.posting.posting_id for item in analysed if item.extraction.is_relevant
            ],
            "facts": self._facts.build(stats),
            "outlook": HiringOutlook(
                rating=assessment.rating,
                reason=assessment.default_reason,
                confidence=assessment.confidence,
                signals=assessment.signals,
            ),
            "warnings": warnings,
        }

    @staticmethod
    def _analysed(state: ScoutState, plan: SearchPlan | None) -> list[AnalysedPosting]:
        extractions = {
            extraction.posting_id: extraction
            for outcome in state.get("batch_outcomes", [])
            for extraction in outcome.extractions
        }
        matcher = TitleRelevanceMatcher(plan.all_titles if plan else [])
        analysed: list[AnalysedPosting] = []
        for posting in state.get("analysis_postings", []):
            extraction = extractions.get(posting.posting_id)
            source = "llm"
            if extraction is None:
                extraction = PostingExtraction(
                    posting_id=posting.posting_id, is_relevant=matcher.is_relevant(posting)
                )
                source = "title_rule"
            analysed.append(
                AnalysedPosting(posting=posting, extraction=extraction, extraction_source=source)
            )
        return analysed

    def _market(self, country_code: str | None, currency: str | None) -> Market:
        if self._markets.is_supported(country_code):
            return self._markets.get(country_code or "")
        return Market(
            country_code=(country_code or "unknown").lower(),
            name="Unsupported market",
            currency=currency or "USD",
            hourly_ceiling=200,
            monthly_ceiling=15_000,
        )

    @staticmethod
    def _market_total(
        outcomes: list[SearchOutcome], plan: SearchPlan | None
    ) -> tuple[int | None, str | None]:
        if plan is None:
            return None, None
        primary = plan.primary_title.lower()
        candidates = [
            outcome.record
            for outcome in outcomes
            if outcome.record.keywords.lower() == primary
            and outcome.record.total_available is not None
            and outcome.record.error is None
        ]
        if not candidates:
            return None, None
        record = min(candidates, key=lambda item: (item.attempt, -(item.total_available or 0)))
        where = record.location or f"all of {record.country_code.upper()}"
        label = f"'{record.keywords}' in {where}, last {record.max_days_old} days"
        return record.total_available, label

    def _convert(
        self, stats: MarketStats, currency: str | None, warnings: list[str]
    ) -> MarketStats:
        pay = stats.compensation
        if (
            not currency
            or currency.upper() == stats.currency
            or not pay.has_data
            or self._fx is None
            or pay.p25 is None
            or pay.median is None
            or pay.p75 is None
        ):
            return stats
        provider: FxRateProvider = self._fx
        try:
            quote = provider.quote(stats.currency, currency.upper())
        except FxRateUnavailableError as error:
            warnings.append(f"{error}; pay is shown in {stats.currency} only.")
            return stats
        converted = ConvertedSalary(
            currency=quote.target,
            rate=quote.rate,
            rate_date=quote.rate_date,
            source=quote.source,
            p25=round(pay.p25 * quote.rate, -2),
            median=round(pay.median * quote.rate, -2),
            p75=round(pay.p75 * quote.rate, -2),
        )
        return stats.model_copy(
            update={"compensation": pay.model_copy(update={"converted": converted})}
        )


class WriteBriefNode:
    def __init__(self, deps: ScoutDependencies, composer: BriefComposer | None = None) -> None:
        self._llm = deps.reasoning_llm
        self._clock = deps.clock
        self._composer = composer or BriefComposer()

    def __call__(self, state: ScoutState) -> dict[str, Any]:
        request = state["request"]
        plan = state.get("approved_plan") or state.get("search_plan")
        stats = state["market_stats"]
        facts = state.get("facts", [])
        outlook = state["outlook"]
        warnings = list(state.get("warnings", []))
        usage = list(state.get("llm_usage", []))
        draft: BriefDraft | None = None
        if plan is not None and stats.demand.relevant_postings > 0:
            messages = prompts.brief_messages(
                request, plan, stats, facts, outlook, [*state.get("broaden_steps", []), *warnings]
            )
            try:
                result = self._llm.generate(BriefDraft, messages, task=_TASK)
                draft = result.value
                usage.append(usage_entry(_TASK, result.usage))
            except LLMGenerationError as error:
                logger.warning("Brief writing failed: %s", error)
                warnings.append(
                    "Brief writer model failed; the brief uses rule-based text "
                    f"({str(error)[:150]})."
                )
        relevant_ids = set(state.get("relevant_posting_ids", []))
        context = BriefContext(
            request=request,
            plan=plan,
            stats=stats,
            facts=facts,
            outlook=outlook,
            relevant_postings=[
                p for p in state.get("analysis_postings", []) if p.posting_id in relevant_ids
            ],
            clarifications=state.get("clarifications", []),
            plan_review_note=self._plan_review_note(state),
            searches=[outcome.record for outcome in state.get("search_outcomes", [])],
            fetch_attempts=state.get("fetch_attempt", 0) + 1,
            broaden_steps=state.get("broaden_steps", []),
            postings_fetched=state.get("postings_fetched", 0),
            unique_postings=len(state.get("postings", [])),
            assumptions=state.get("assumptions", []),
            warnings=warnings,
            usage=usage,
            generated_at=self._clock(),
        )
        return {"brief": self._composer.compose(context, draft)}

    @staticmethod
    def _plan_review_note(state: ScoutState) -> str:
        options = state.get("options")
        if options is not None and not options.require_plan_approval:
            return "Plan approval was skipped for this run (auto-approve)."
        review = state.get("plan_review")
        if review is None:
            return "The plan was not reviewed."
        if review.decision == PlanReviewDecision.EDITED:
            changed = ", ".join(review.edits.model_dump(exclude_none=True, exclude_defaults=True))
            return f"The user edited the plan ({changed or 'no fields changed'})."
        revisions = state.get("plan_revisions", 0)
        suffix = f" after {revisions} revision(s)" if revisions else ""
        return f"The user approved the plan{suffix}."
