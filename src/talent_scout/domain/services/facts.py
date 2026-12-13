from talent_scout.domain.models import FactCategory, MarketFact, MarketStats
from talent_scout.domain.services.confidence import ConfidencePolicy
from talent_scout.domain.services.formatting import (
    format_count_list,
    format_money,
    format_percent,
)
from talent_scout.domain.services.text import slugify

_SKILL_FACTS = 6


class FactSheetBuilder:
    def __init__(self, policy: ConfidencePolicy | None = None) -> None:
        self._policy = policy or ConfidencePolicy()

    def build(self, stats: MarketStats) -> list[MarketFact]:
        facts: list[MarketFact] = []
        relevant = stats.demand.relevant_postings
        if relevant == 0:
            return [self._no_data_fact(stats)]
        facts.append(self._volume_fact(stats))
        recency = self._recency_fact(stats)
        if recency:
            facts.append(recency)
        employers = self._employer_fact(stats)
        if employers:
            facts.append(employers)
        facts.extend(self._compensation_facts(stats))
        facts.extend(self._skill_facts(stats))
        facts.extend(self._mix_facts(stats))
        return facts

    def _fact(
        self,
        fact_id: str,
        category: FactCategory,
        statement: str,
        postings: int,
        *,
        evidence: list[str] | None = None,
        dispersion: float | None = None,
        disclosure_rate: float | None = None,
        location_sensitive: bool = False,
        broadened: bool = False,
    ) -> MarketFact:
        assessment = self._policy.assess(
            postings,
            dispersion=dispersion,
            disclosure_rate=disclosure_rate,
            location_broadened=broadened and location_sensitive,
        )
        return MarketFact(
            fact_id=fact_id,
            category=category,
            statement=statement,
            postings_count=postings,
            confidence=assessment.level,
            confidence_reason=assessment.reason,
            evidence_posting_ids=evidence or [],
        )

    def _no_data_fact(self, stats: MarketStats) -> MarketFact:
        return self._fact(
            "demand.none",
            FactCategory.DEMAND,
            f"No relevant postings were found ({stats.demand.unique_postings} unique postings "
            "fetched, none matched the role).",
            0,
        )

    def _volume_fact(self, stats: MarketStats) -> MarketFact:
        demand = stats.demand
        statement = (
            f"{demand.relevant_postings} relevant postings were analysed out of "
            f"{demand.unique_postings} unique postings fetched."
        )
        if demand.market_total_available:
            scope = f" ({demand.market_total_query})" if demand.market_total_query else ""
            statement += (
                f" Adzuna reports {demand.market_total_available:,} open postings for the "
                f"primary search{scope}."
            )
        return self._fact(
            "demand.volume",
            FactCategory.DEMAND,
            statement,
            demand.relevant_postings,
            location_sensitive=True,
            broadened=stats.location_broadened,
        )

    def _recency_fact(self, stats: MarketStats) -> MarketFact | None:
        recency = stats.demand.recency
        if not recency.dated_postings:
            return None
        statement = (
            f"{format_percent(recency.share_last_14_days)} of dated relevant postings were "
            f"published in the last 14 days and {format_percent(recency.share_last_30_days)} in "
            f"the last 30 days (median age {recency.median_age_days} days)."
        )
        return self._fact(
            "recency.freshness", FactCategory.RECENCY, statement, recency.dated_postings
        )

    def _employer_fact(self, stats: MarketStats) -> MarketFact | None:
        demand = stats.demand
        if not demand.top_employers:
            return None
        leaders = format_count_list([(e.name, e.postings) for e in demand.top_employers[:3]])
        statement = (
            f"{demand.distinct_employers} distinct employers are hiring across "
            f"{demand.relevant_postings} relevant postings; the most active are {leaders}."
        )
        return self._fact(
            "employers.top", FactCategory.EMPLOYERS, statement, demand.relevant_postings
        )

    def _compensation_facts(self, stats: MarketStats) -> list[MarketFact]:
        pay = stats.compensation
        relevant = stats.demand.relevant_postings
        disclosure_statement = (
            f"{pay.sample_size} of {relevant} relevant postings "
            f"({format_percent(pay.disclosure_rate)}) disclose usable pay"
        )
        if pay.estimated_excluded:
            disclosure_statement += (
                f"; {pay.estimated_excluded} Adzuna salary estimates were excluded because "
                "they are modelled, not advertised"
            )
        facts = [
            self._fact(
                "compensation.disclosure",
                FactCategory.COMPENSATION,
                disclosure_statement + ".",
                relevant,
            )
        ]
        if not pay.has_data:
            return facts
        statement = (
            f"Disclosed annual pay has a median of {format_money(pay.median, pay.currency)} "
            f"with a middle 50% range of {format_money(pay.p25, pay.currency)} to "
            f"{format_money(pay.p75, pay.currency)}, based on {pay.sample_size} postings."
        )
        facts.insert(
            0,
            self._fact(
                "compensation.range",
                FactCategory.COMPENSATION,
                statement,
                pay.sample_size,
                evidence=pay.evidence_posting_ids,
                dispersion=pay.dispersion,
                disclosure_rate=pay.disclosure_rate,
                location_sensitive=True,
                broadened=stats.location_broadened,
            ),
        )
        return facts

    def _skill_facts(self, stats: MarketStats) -> list[MarketFact]:
        relevant = stats.demand.relevant_postings
        base = stats.skills.postings_with_skills
        return [
            self._fact(
                f"skills.{slugify(skill.name)}",
                FactCategory.SKILLS,
                f"{skill.name} is mentioned in {skill.postings} of {relevant} relevant postings "
                f"({format_percent(skill.share)}).",
                base,
                evidence=skill.evidence_posting_ids,
            )
            for skill in stats.skills.top_skills[:_SKILL_FACTS]
        ]

    def _mix_facts(self, stats: MarketStats) -> list[MarketFact]:
        relevant = stats.demand.relevant_postings
        facts: list[MarketFact] = []
        for fact_id, category, label, mix in (
            ("seniority.mix", FactCategory.SENIORITY, "Seniority mix", stats.demand.seniority_mix),
            ("work_mode.mix", FactCategory.WORK_MODE, "Work-mode mix", stats.demand.work_mode_mix),
        ):
            specified = {key: value for key, value in mix.items() if key != "unspecified"}
            specified_total = sum(specified.values())
            if not specified_total:
                continue
            parts = ", ".join(
                f"{key} {format_percent(value / specified_total)}"
                for key, value in specified.items()
            )
            facts.append(
                self._fact(
                    fact_id,
                    category,
                    f"{label} among {specified_total} of {relevant} postings that state it: "
                    f"{parts}.",
                    specified_total,
                )
            )
        return facts
