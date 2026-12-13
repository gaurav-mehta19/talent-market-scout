from collections.abc import Iterable, Sequence

from talent_scout.domain.models import MarketBrief, MarketStats, RunNotes, SalaryBand
from talent_scout.domain.services.formatting import format_money, format_percent

_SOURCE_PREVIEW = 15


def _cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def _bullets(items: Iterable[str], empty: str = "None.") -> list[str]:
    values = [f"- {item}" for item in items]
    return values or [f"- {empty}"]


def _band(band: SalaryBand | None) -> str:
    if band is None:
        return "Not enough disclosed pay to recommend a band."
    return (
        f"{format_money(band.minimum, band.currency)} to "
        f"{format_money(band.maximum, band.currency)} "
        f"per {band.period}. {band.basis}"
    )


class MarkdownBriefRenderer:
    def render(self, brief: MarketBrief) -> str:
        sections = [
            self._header(brief),
            self._summary(brief),
            self._outlook(brief),
            self._insights(brief),
            self._recommendations(brief),
            self._snapshot(brief.market_snapshot),
            self._run_notes(brief.run_notes),
            self._sources(brief),
        ]
        return "\n\n".join("\n".join(section) for section in sections) + "\n"

    @staticmethod
    def _header(brief: MarketBrief) -> list[str]:
        notes = brief.run_notes
        generated = notes.generated_at.strftime("%d %b %Y %H:%M UTC")
        return [
            f"# Talent Market Brief: {brief.role} in {brief.location}",
            "",
            f'> Request: "{brief.request.raw_text}" · Generated {generated} · Source: '
            f"{notes.data_source} · {notes.posting_counts.relevant} relevant postings analysed",
        ]

    @staticmethod
    def _summary(brief: MarketBrief) -> list[str]:
        return ["## Summary", "", brief.summary]

    @staticmethod
    def _outlook(brief: MarketBrief) -> list[str]:
        outlook = brief.hiring_outlook
        signals = outlook.signals
        return [
            f"## Hiring outlook: {outlook.rating}",
            "",
            f"{outlook.reason} *(Confidence: {outlook.confidence}.)*",
            "",
            *_table(
                ["Signal (0 to 1)", "Value"],
                [
                    ["Demand score", f"{signals.score:.2f}"],
                    ["Market volume", f"{signals.market_volume:.2f}"],
                    ["Freshness (share posted in 14 days)", f"{signals.freshness:.2f}"],
                    ["Employer breadth", f"{signals.employer_breadth:.2f}"],
                    ["Seniority pressure", f"{signals.seniority_pressure:.2f}"],
                    ["Pay transparency (context only)", f"{signals.pay_transparency:.2f}"],
                ],
            ),
        ]

    @staticmethod
    def _insights(brief: MarketBrief) -> list[str]:
        if not brief.insights:
            return ["## Key insights", "", "No insights could be drawn from the data."]
        return [
            "## Key insights",
            "",
            *_table(
                ["#", "Insight", "Confidence", "Postings", "Why this confidence"],
                [
                    [
                        index,
                        insight.finding,
                        insight.confidence,
                        insight.postings_count,
                        insight.confidence_reason,
                    ]
                    for index, insight in enumerate(brief.insights, start=1)
                ],
            ),
        ]

    @staticmethod
    def _recommendations(brief: MarketBrief) -> list[str]:
        recs = brief.recommendations
        alternatives = ", ".join(recs.alternative_titles) or "none"
        lines = [
            "## Recommendations",
            "",
            f"- **Job title:** {recs.job_title} (also test: {alternatives})",
            f"- **Salary band:** {_band(recs.salary_band)}",
        ]
        if recs.converted_salary_band is not None:
            lines.append(f"- **Salary band (converted):** {_band(recs.converted_salary_band)}")
        skills = ", ".join(recs.lead_skills) or "No skills were extracted from the postings."
        lines.extend(
            [f"- **Lead the job description with:** {skills}", f"- **Why:** {recs.rationale}"]
        )
        return lines

    def _snapshot(self, stats: MarketStats) -> list[str]:
        return [
            "## Market snapshot",
            "",
            *self._demand(stats),
            "",
            *self._compensation(stats),
            "",
            *self._skills(stats),
            "",
            *self._mix(stats),
        ]

    @staticmethod
    def _demand(stats: MarketStats) -> list[str]:
        demand = stats.demand
        recency = demand.recency
        total = (
            f"{demand.market_total_available:,} ({demand.market_total_query})"
            if demand.market_total_available
            else "n/a"
        )
        lines = [
            "### Demand and volume",
            "",
            *_table(
                ["Metric", "Value"],
                [
                    ["Postings fetched (incl. duplicates)", demand.postings_fetched],
                    ["Unique postings", demand.unique_postings],
                    ["Relevant postings analysed", demand.relevant_postings],
                    ["Adzuna total for primary search", total],
                    ["Distinct employers", demand.distinct_employers],
                    [
                        "Posted in last 7 / 14 / 30 days",
                        f"{format_percent(recency.share_last_7_days)} / "
                        f"{format_percent(recency.share_last_14_days)} / "
                        f"{format_percent(recency.share_last_30_days)}",
                    ],
                    ["Median posting age (days)", recency.median_age_days or "n/a"],
                    [
                        "Search broadened beyond location",
                        "yes" if stats.location_broadened else "no",
                    ],
                ],
            ),
        ]
        if demand.top_employers:
            lines.extend(
                [
                    "",
                    "**Top hiring employers**",
                    "",
                    *_table(
                        ["Employer", "Postings", "Share"],
                        [
                            [e.name, e.postings, format_percent(e.share)]
                            for e in demand.top_employers
                        ],
                    ),
                ]
            )
        return lines

    @staticmethod
    def _compensation(stats: MarketStats) -> list[str]:
        pay = stats.compensation
        lines = ["### Compensation (annual, " + pay.currency + ")", ""]
        if not pay.has_data:
            lines.append(
                f"No usable disclosed pay among {stats.demand.relevant_postings} relevant postings "
                f"({pay.estimated_excluded} Adzuna estimates excluded)."
            )
            return lines
        rows: list[list[object]] = [
            ["25th percentile", format_money(pay.p25, pay.currency)],
            ["Median", format_money(pay.median, pay.currency)],
            ["75th percentile", format_money(pay.p75, pay.currency)],
            [
                "Range",
                f"{format_money(pay.minimum, pay.currency)} to "
                f"{format_money(pay.maximum, pay.currency)}",
            ],
            [
                "Postings with usable pay",
                f"{pay.sample_size} ({format_percent(pay.disclosure_rate)})",
            ],
            [
                "From advertised salary / description text",
                f"{pay.advertised_count} / {pay.description_count}",
            ],
            ["Period inferred from magnitude", pay.period_inferred_count],
            [
                "Excluded: Adzuna estimates / outliers / other currency",
                f"{pay.estimated_excluded} / {pay.outliers_excluded} / "
                f"{pay.other_currency_excluded}",
            ],
        ]
        if pay.converted is not None:
            converted = pay.converted
            rows.append(
                [
                    f"Median in {converted.currency}",
                    f"{format_money(converted.median, converted.currency)} "
                    f"(rate {converted.rate:.6g}, {converted.rate_date})",
                ]
            )
        lines.extend(_table(["Statistic", "Value"], rows))
        return lines

    @staticmethod
    def _skills(stats: MarketStats) -> list[str]:
        skills = stats.skills
        if not skills.top_skills:
            return ["### Most-requested skills", "", "No skills were extracted."]
        return [
            "### Most-requested skills",
            "",
            f"Counted once per posting across {stats.demand.relevant_postings} relevant postings "
            f"({skills.postings_with_skills} mention at least one skill).",
            "",
            *_table(
                ["Skill", "Postings", "Share"],
                [[s.name, s.postings, format_percent(s.share)] for s in skills.top_skills],
            ),
        ]

    @staticmethod
    def _mix(stats: MarketStats) -> list[str]:
        demand = stats.demand

        def describe(mix: dict[str, int]) -> str:
            return ", ".join(f"{key} {value}" for key, value in mix.items()) or "n/a"

        titles = ", ".join(f"{t.name} ({t.postings})" for t in demand.top_titles) or "n/a"
        return [
            "### Seniority, work mode and titles",
            "",
            f"- **Seniority:** {describe(demand.seniority_mix)}",
            f"- **Work mode:** {describe(demand.work_mode_mix)}",
            f"- **Most common titles:** {titles}",
        ]

    @staticmethod
    def _run_notes(notes: RunNotes) -> list[str]:
        lines = ["## Run notes", "", "### Questions asked", ""]
        if notes.clarifications:
            lines.extend(
                _table(
                    ["Round", "Question", "Answer"],
                    [[c.round_number, c.question, c.answer] for c in notes.clarifications],
                )
            )
        else:
            lines.append("None; the request was clear.")
        plan = notes.search_plan
        lines.extend(["", "### Search plan", ""])
        if plan is not None:
            lines.extend(
                [
                    f"- **Titles:** {', '.join(plan.all_titles)}",
                    f"- **Location:** {plan.display_location}",
                    f"- **Date window:** last {plan.max_days_old} days · **Target:** "
                    f"{plan.target_postings} postings",
                    f"- **Rationale:** {plan.rationale or 'n/a'}",
                    f"- **Review:** {notes.plan_review or 'n/a'}",
                ]
            )
        else:
            lines.append("No search was planned.")
        counts = notes.posting_counts
        lines.extend(
            [
                "",
                "### Postings analysed",
                "",
                f"{counts.fetched} fetched, {counts.unique} unique, {counts.analysed} analysed, "
                f"{counts.relevant} relevant, {counts.with_disclosed_salary} with usable pay. "
                f"Fetch attempts: {notes.fetch_attempts}.",
            ]
        )
        if notes.searches:
            lines.extend(
                [
                    "",
                    "### Searches run",
                    "",
                    *_table(
                        ["Attempt", "Query", "Location", "Days", "Returned", "Total", "Error"],
                        [
                            [
                                s.attempt + 1,
                                s.keywords,
                                s.location or "nationwide",
                                s.max_days_old,
                                s.postings_returned,
                                s.total_available if s.total_available is not None else "n/a",
                                s.error or "",
                            ]
                            for s in notes.searches
                        ],
                    ),
                ]
            )
        lines.extend(["", "### Broadening", "", *_bullets(notes.broaden_steps, "Not needed.")])
        lines.extend(["", "### Assumptions", "", *_bullets(notes.assumptions)])
        lines.extend(["", "### Warnings", "", *_bullets(notes.warnings)])
        if notes.llm_usage:
            lines.extend(
                [
                    "",
                    "### Model usage",
                    "",
                    *_table(
                        ["Task", "Model", "Input tokens", "Output tokens"],
                        [
                            [u.task, u.model, u.input_tokens, u.output_tokens]
                            for u in notes.llm_usage
                        ],
                    ),
                ]
            )
        return lines

    @staticmethod
    def _sources(brief: MarketBrief) -> list[str]:
        if not brief.sources:
            return ["## Sources", "", "No postings were analysed."]
        preview = brief.sources[:_SOURCE_PREVIEW]
        lines = [
            "## Sources",
            "",
            f"Showing {len(preview)} of {len(brief.sources)} relevant postings; the full list "
            "with ids is in the JSON brief.",
            "",
            *_table(
                ["Title", "Company", "Location", "Posted", "Link"],
                [
                    [
                        s.title,
                        s.company or "",
                        s.location or "",
                        s.created_at.date().isoformat() if s.created_at else "",
                        f"[view]({s.url})" if s.url else "",
                    ]
                    for s in preview
                ],
            ),
        ]
        return lines
