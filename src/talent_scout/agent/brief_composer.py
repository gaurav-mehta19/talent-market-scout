from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from talent_scout.agent.schemas import BriefDraft
from talent_scout.domain.models import (
    ClarificationExchange,
    ConfidenceLevel,
    HiringOutlook,
    HiringRequest,
    Insight,
    JobPosting,
    MarketBrief,
    MarketFact,
    MarketStats,
    ModelUsage,
    OutlookRating,
    PostingCounts,
    PostingReference,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
    SearchRecord,
)
from talent_scout.domain.services.formatting import format_money, format_percent
from talent_scout.domain.services.grounding import NumberGrounding
from talent_scout.domain.services.skills import SkillCanonicalizer
from talent_scout.domain.services.text import core_title_tokens, normalize_key

_MIN_INSIGHTS = 4
_MAX_INSIGHTS = 7
_LEAD_SKILLS = 5
_FALLBACK_FACT_ORDER = (
    "compensation.range",
    "demand.volume",
    "skills.",
    "recency.freshness",
    "employers.top",
    "compensation.disclosure",
    "seniority.mix",
    "work_mode.mix",
    "demand.none",
)
_CONFIDENCE_RANK = {ConfidenceLevel.HIGH: 0, ConfidenceLevel.MEDIUM: 1, ConfidenceLevel.LOW: 2}


@dataclass(frozen=True, slots=True)
class BriefContext:
    request: HiringRequest
    plan: SearchPlan | None
    stats: MarketStats
    facts: Sequence[MarketFact]
    outlook: HiringOutlook
    relevant_postings: Sequence[JobPosting]
    clarifications: Sequence[ClarificationExchange] = ()
    plan_review_note: str | None = None
    searches: Sequence[SearchRecord] = ()
    fetch_attempts: int = 1
    broaden_steps: Sequence[str] = ()
    postings_fetched: int = 0
    unique_postings: int = 0
    assumptions: Sequence[str] = ()
    warnings: Sequence[str] = ()
    usage: Sequence[ModelUsage] = ()
    generated_at: datetime = field(default_factory=datetime.now)


class BriefComposer:
    def __init__(self, skill_canonicalizer: SkillCanonicalizer | None = None) -> None:
        self._skills = skill_canonicalizer or SkillCanonicalizer()

    def compose(self, context: BriefContext, draft: BriefDraft | None) -> MarketBrief:
        notes: list[str] = []
        grounding = self._grounding(context)
        insights = self._insights(context, draft, grounding, notes)
        summary = self._summary(context, draft, grounding, notes)
        outlook = self._outlook(context, draft, grounding, notes)
        recommendations = self._recommendations(context, draft, outlook.rating)
        return MarketBrief(
            request=context.request,
            role=context.request.role or (context.plan.primary_title if context.plan else ""),
            location=self._location(context),
            summary=summary,
            insights=insights,
            recommendations=recommendations,
            hiring_outlook=outlook,
            market_snapshot=context.stats,
            run_notes=self._run_notes(context, notes),
            sources=[
                PostingReference(
                    posting_id=posting.posting_id,
                    title=posting.title,
                    company=posting.company,
                    location=posting.location,
                    created_at=posting.created_at,
                    url=posting.url,
                )
                for posting in context.relevant_postings
            ],
        )

    @staticmethod
    def _location(context: BriefContext) -> str:
        if context.plan is not None:
            return context.plan.display_location
        return context.request.display_location

    @staticmethod
    def _grounding(context: BriefContext) -> NumberGrounding:
        signals = context.outlook.signals.model_dump()
        signal_texts = [f"{value:.2f} {value:.0%}" for value in signals.values()]
        return NumberGrounding([*(fact.statement for fact in context.facts), *signal_texts])

    def _insights(
        self,
        context: BriefContext,
        draft: BriefDraft | None,
        grounding: NumberGrounding,
        notes: list[str],
    ) -> list[Insight]:
        facts = {fact.fact_id: fact for fact in context.facts}
        insights: dict[str, Insight] = {}
        for item in draft.insights if draft else []:
            fact = facts.get(item.fact_id)
            if fact is None or fact.fact_id in insights:
                continue
            finding = item.finding.strip()
            if not finding or not grounding.is_grounded(finding):
                notes.append(
                    f"Insight on '{fact.fact_id}' cited numbers not in the data; replaced with "
                    "the underlying fact."
                )
                finding = fact.statement
            insights[fact.fact_id] = self._insight(fact, finding)
            if len(insights) >= _MAX_INSIGHTS:
                break
        if len(insights) < _MIN_INSIGHTS:
            for fact in self._fallback_facts(context.facts):
                if len(insights) >= _MIN_INSIGHTS:
                    break
                insights.setdefault(fact.fact_id, self._insight(fact, fact.statement))
        return sorted(insights.values(), key=lambda insight: _CONFIDENCE_RANK[insight.confidence])

    @staticmethod
    def _insight(fact: MarketFact, finding: str) -> Insight:
        return Insight(
            category=fact.category,
            finding=finding,
            confidence=fact.confidence,
            postings_count=fact.postings_count,
            confidence_reason=fact.confidence_reason,
            fact_id=fact.fact_id,
            evidence_posting_ids=fact.evidence_posting_ids,
        )

    @staticmethod
    def _fallback_facts(facts: Sequence[MarketFact]) -> list[MarketFact]:
        def rank(fact: MarketFact) -> tuple[int, int]:
            for index, prefix in enumerate(_FALLBACK_FACT_ORDER):
                if fact.fact_id.startswith(prefix):
                    return index, _CONFIDENCE_RANK[fact.confidence]
            return len(_FALLBACK_FACT_ORDER), _CONFIDENCE_RANK[fact.confidence]

        return sorted(facts, key=rank)

    def _summary(
        self,
        context: BriefContext,
        draft: BriefDraft | None,
        grounding: NumberGrounding,
        notes: list[str],
    ) -> str:
        if draft and draft.summary.strip():
            if grounding.is_grounded(draft.summary):
                return draft.summary.strip()
            notes.append("The drafted summary cited numbers not in the data; used a template.")
        return self._template_summary(context)

    def _template_summary(self, context: BriefContext) -> str:
        stats = context.stats
        role = context.request.role or (context.plan.primary_title if context.plan else "this role")
        location = self._location(context)
        demand = stats.demand
        if demand.relevant_postings == 0:
            return (
                f"No relevant {role} postings were found for {location}, so this brief cannot "
                "describe the market. Try a broader location or a more common job title."
            )
        sentences = [
            f"{demand.relevant_postings} relevant postings were analysed for {role} in {location}."
        ]
        pay = stats.compensation
        if pay.has_data:
            sentences.append(
                f"Disclosed annual pay has a median of {format_money(pay.median, pay.currency)} "
                f"({format_percent(pay.disclosure_rate)} of postings disclose usable pay)."
            )
        else:
            sentences.append("Too few postings disclose pay to estimate a salary range.")
        top_skills = [skill.name for skill in stats.skills.top_skills[:3]]
        if top_skills:
            sentences.append(f"The most requested skills are {', '.join(top_skills)}.")
        return " ".join(sentences)

    @staticmethod
    def _outlook(
        context: BriefContext,
        draft: BriefDraft | None,
        grounding: NumberGrounding,
        notes: list[str],
    ) -> HiringOutlook:
        if draft and draft.outlook_reason.strip():
            if grounding.is_grounded(draft.outlook_reason):
                return context.outlook.model_copy(update={"reason": draft.outlook_reason.strip()})
            notes.append("The drafted outlook reason cited ungrounded numbers; used the rule text.")
        return context.outlook

    def _recommendations(
        self, context: BriefContext, draft: BriefDraft | None, rating: OutlookRating
    ) -> Recommendations:
        observed = [title.name for title in context.stats.demand.top_titles]
        planned = context.plan.all_titles if context.plan else []
        known = {normalize_key(title): title for title in [*observed, *planned]}
        title = self._pick_title(draft, known, observed, planned, context)
        alternatives = [
            known[key]
            for key in dict.fromkeys(
                normalize_key(t) for t in (draft.alternative_titles if draft else [])
            )
            if key in known and known[key] != title
        ][:3] or [t for t in observed if t != title][:3]
        return Recommendations(
            job_title=title,
            alternative_titles=alternatives,
            salary_band=self._salary_band(context.stats, rating),
            converted_salary_band=self._converted_band(context.stats, rating),
            lead_skills=self._lead_skills(context.stats, draft),
            rationale=(draft.recommendation_rationale.strip() if draft else "")
            or "Title and skills are the most frequent among relevant postings.",
        )

    @staticmethod
    def _pick_title(
        draft: BriefDraft | None,
        known: dict[str, str],
        observed: list[str],
        planned: list[str],
        context: BriefContext,
    ) -> str:
        if draft:
            key = normalize_key(draft.recommended_title)
            if key in known:
                return known[key]
        target_tokens = [core_title_tokens(title) for title in planned]
        for candidate in observed:
            tokens = core_title_tokens(candidate)
            if any(target and target <= tokens for target in target_tokens):
                return candidate
        if planned:
            return planned[0]
        return context.request.role or "Unspecified role"

    def _lead_skills(self, stats: MarketStats, draft: BriefDraft | None) -> list[str]:
        available = [skill.name for skill in stats.skills.top_skills]
        chosen: dict[str, None] = {}
        for name in draft.lead_skills if draft else []:
            canonical = self._skills.canonical(name)
            if canonical in available:
                chosen.setdefault(canonical, None)
        for name in available:
            if len(chosen) >= 3:
                break
            chosen.setdefault(name, None)
        return list(chosen)[:_LEAD_SKILLS]

    @staticmethod
    def _band_bounds(
        p25: float, median: float, p75: float, rating: OutlookRating
    ) -> tuple[float, float, str]:
        if rating == OutlookRating.FAVOURABLE:
            return p25, p75, "middle 50% (25th to 75th percentile)"
        return (
            median,
            p75,
            "median to 75th percentile, because competition rewards paying above the midpoint",
        )

    def _salary_band(self, stats: MarketStats, rating: OutlookRating) -> SalaryBand | None:
        pay = stats.compensation
        if not pay.has_data or pay.p25 is None or pay.median is None or pay.p75 is None:
            return None
        low, high, label = self._band_bounds(pay.p25, pay.median, pay.p75, rating)
        return SalaryBand(
            minimum=low,
            maximum=high,
            currency=pay.currency,
            period="year",
            basis=(
                f"{label.capitalize()} of {pay.sample_size} disclosed annual salaries "
                f"({pay.advertised_count} advertised, {pay.description_count} from description "
                "text)."
            ),
        )

    def _converted_band(self, stats: MarketStats, rating: OutlookRating) -> SalaryBand | None:
        converted = stats.compensation.converted
        if converted is None:
            return None
        low, high, label = self._band_bounds(converted.p25, converted.median, converted.p75, rating)
        return SalaryBand(
            minimum=round(low, -2),
            maximum=round(high, -2),
            currency=converted.currency,
            period="year",
            basis=(
                f"{label.capitalize()} converted from {stats.compensation.currency} at "
                f"{converted.rate:.6g} ({converted.source}, {converted.rate_date})."
            ),
        )

    @staticmethod
    def _run_notes(context: BriefContext, composer_notes: list[str]) -> RunNotes:
        stats = context.stats
        models = list(dict.fromkeys(usage.model for usage in context.usage))
        return RunNotes(
            clarifications=list(context.clarifications),
            search_plan=context.plan,
            plan_review=context.plan_review_note,
            searches=list(context.searches),
            fetch_attempts=context.fetch_attempts,
            broaden_steps=list(context.broaden_steps),
            posting_counts=PostingCounts(
                fetched=context.postings_fetched,
                unique=context.unique_postings,
                relevant=stats.demand.relevant_postings,
                analysed=stats.analysed_postings,
                with_disclosed_salary=stats.compensation.sample_size,
            ),
            assumptions=list(dict.fromkeys(context.assumptions)),
            warnings=list(dict.fromkeys([*context.warnings, *composer_notes])),
            models_used=models,
            llm_usage=list(context.usage),
            generated_at=context.generated_at,
        )
