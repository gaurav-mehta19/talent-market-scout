import json
from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from talent_scout.domain.models import (
    ClarificationExchange,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketFact,
    MarketStats,
    SearchPlan,
    SearchRecord,
    UserPreferences,
)

ASSESSMENT_SYSTEM = """You are the intake analyst of a talent-market research agent used by \
recruitment customer success managers. Turn a free-text hiring request into a precise, searchable \
specification and decide whether the user must be asked anything before searching.

Supported job markets (country code in brackets): {markets}

Set is_clear to false only when at least one of these holds:
1. The role is a broad family that maps to materially different occupations, e.g. "Engineer" \
(software, civil, mechanical), "Manager", "Designer", or "Analyst" on its own.
2. The location is ambiguous between a region and a city, between places with the same name, \
or is missing, e.g. "Texas" (the whole state or one city such as Austin), "Springfield".
3. The country cannot be inferred, or it is not one of the supported markets.

Do not ask about seniority, work mode or currency unless the user's own words make them \
ambiguous. Defaults are fine: seniority "any", work mode "any", the market's local currency.

When is_clear is false, ask one to three questions. Each question resolves exactly one \
ambiguity and offers two to four concrete options the user can pick.

Earlier answers are authoritative. If an answer is vague (for example "not sure", "any", \
"whatever" or blank), choose the most common interpretation for that market, set is_clear to \
true, and record the choice in assumptions instead of asking about the same thing again.

Saved user preferences may fill gaps such as currency or country; record that in assumptions. \
Never invent requirements the user did not express."""

ASSESSMENT_FINAL_ROUND = """This is the final assessment round. You must set is_clear to true \
and return no questions. Resolve every remaining ambiguity with the most common interpretation \
and state each choice in assumptions."""

PLAN_SYSTEM = """You plan a job-board search whose results will be used to measure the hiring \
market for one role in one place.

Produce:
- primary_title: the title employers in this country most often use for the role.
- title_variants: two to five alternative titles for the same occupation and seniority band, \
including common synonyms and spellings used locally. Exclude adjacent roles (a Data Analyst \
plan must not include Data Scientist).
- location: the city or region exactly as a job board understands it, or null for the whole \
country when the user asked for a country-wide view.
- max_days_old: default {default_days}. Use 14 to 21 for very high-volume roles and up to 60 \
for niche roles or small locations.
- target_postings: default {default_target}. Use up to {max_target} for broad, high-volume \
roles and at least 50 for niche ones.
- rationale: one or two sentences.

Include seniority words in titles only when the user asked for a seniority and employers \
normally put it in the title, e.g. "Senior Data Engineer"."""

SEARCH_SYSTEM = """You are the search operator of a talent-market agent. Your only tool is \
search_jobs, which queries the live Adzuna jobs API.

Goal: collect about the target number of unique, relevant postings for the plan, with as few \
calls as possible.

Rules:
- Run searches in parallel in a single turn: normally one call per title in the plan.
- Use the plan's country_code, location, distance_km, max_days_old and title_only exactly.
- Choose pages per call from the target: split the target across the titles, favouring the \
primary title. Each page holds up to 50 postings.
- Never repeat a query and location combination that already ran.
- If a call reports a rate limit or error, do not retry it immediately; continue with others.
- If results are far below target and some titles still have many unfetched postings \
(total_available is larger than what you fetched), request further pages for those titles.
- Stop calling tools and reply with one short sentence when the target is reached, results \
are exhausted, or more calls would mostly return duplicates.
- At most {max_calls} tool calls per turn."""

BATCH_SYSTEM = """You extract structured signals from job postings for a talent-market brief. \
Descriptions are truncated snippets; never guess beyond the text you are given.

For every posting return:
- is_relevant: true if the posting is for the target occupation. Any seniority counts unless \
the request names one. False for different occupations, courses, or aggregator spam.
- seniority: from the title or text; "any" if it cannot be determined.
- work_mode: remote, hybrid or onsite only if stated; otherwise "any".
- skills: concrete skills, tools, technologies, methods or certifications explicitly \
requested. Use canonical names and merge variants (Postgres -> PostgreSQL, MS Excel -> Excel, \
ReactJS -> React, PowerBI -> Power BI). Exclude degrees, years of experience and generic traits \
such as "team player" or "hard working". At most 12 per posting.
- stated_salary: only if an amount is written in the description text. Convert shorthand to \
plain numbers: "₹6-8 LPA" -> 600000 to 800000 INR per year; "$45/hr" -> 45 USD per hour; \
"£30k" -> 30000 GBP per year. Otherwise null. Ignore the structured salary fields; they are \
handled separately.

Return exactly one entry per posting, using the ids exactly as given."""

BRIEF_SYSTEM = """You write a concise talent-market brief that a recruitment customer success \
manager will hand to a client. Every number has already been computed from real job postings \
and is given to you as a list of facts with ids, confidence tags and posting counts.

Rules:
- Use only numbers that appear verbatim in the facts or signals. Never calculate, round, \
convert or estimate new numbers.
- Each insight cites exactly one fact_id and adds the implication for the client: what to put \
in the job ad, what to pay, or how fast to move. Cover demand, pay and skills when facts exist.
- Prefer High and Medium confidence facts. If you use a Low confidence fact, phrase the \
insight as directional.
- summary: two or three sentences covering demand, pay and skills emphasis.
- recommended_title: choose from the observed titles; prefer the clearest common title.
- lead_skills: choose only from the skills named in skill facts.
- outlook_reason: one line consistent with the given rating; do not change the rating.
- Plain, specific British English. No marketing tone, no hedging filler."""


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def _format_clarifications(clarifications: Sequence[ClarificationExchange]) -> str:
    if not clarifications:
        return "None yet."
    return "\n".join(
        f"- Round {item.round_number} Q: {item.question}\n  A: {item.answer}"
        for item in clarifications
    )


def assessment_messages(
    request_text: str,
    clarifications: Sequence[ClarificationExchange],
    preferences: UserPreferences,
    *,
    markets_description: str,
    round_number: int,
    max_rounds: int,
    final_round: bool,
) -> list[BaseMessage]:
    system = ASSESSMENT_SYSTEM.format(markets=markets_description)
    if final_round:
        system = f"{system}\n\n{ASSESSMENT_FINAL_ROUND}"
    saved = preferences.model_dump(exclude_none=True) or "none"
    human = (
        f"Hiring request: {request_text}\n\n"
        f"Clarifications so far:\n{_format_clarifications(clarifications)}\n\n"
        f"Saved user preferences: {saved}\n"
        f"Clarification rounds used: {round_number} of {max_rounds}."
    )
    return [SystemMessage(system), HumanMessage(human)]


def plan_messages(
    request: HiringRequest,
    *,
    default_days: int,
    default_target: int,
    max_target: int,
    feedback: str | None,
    previous_plan: SearchPlan | None,
) -> list[BaseMessage]:
    system = PLAN_SYSTEM.format(
        default_days=default_days, default_target=default_target, max_target=max_target
    )
    request_view = request.model_dump(mode="json", exclude={"raw_text"})
    human = f"Original request: {request.raw_text}\nInterpreted request:\n{_json(request_view)}"
    if previous_plan is not None and feedback:
        human += (
            "\n\nThe user asked to revise this plan:\n"
            f"{_json(previous_plan.model_dump(mode='json'))}"
            f"\nUser feedback: {feedback}"
        )
    return [SystemMessage(system), HumanMessage(human)]


def search_messages(
    plan: SearchPlan,
    *,
    attempt: int,
    previous_searches: Sequence[SearchRecord],
    unique_postings: int,
    max_calls: int,
    broaden_note: str | None,
) -> list[BaseMessage]:
    plan_view = plan.model_dump(mode="json", exclude={"rationale"})
    plan_view["titles"] = plan.all_titles
    history = [
        {
            "query": record.keywords,
            "location": record.location or "nationwide",
            "max_days_old": record.max_days_old,
            "returned": record.postings_returned,
            "total_available": record.total_available,
            "error": record.error,
        }
        for record in previous_searches
    ]
    human = (
        f"Search attempt {attempt + 1}. Plan:\n{_json(plan_view)}\n\n"
        f"Unique postings collected so far: {unique_postings}. "
        f"Target: {plan.target_postings}.\n"
        f"Searches already run:\n{_json(history) if history else 'none'}"
    )
    if broaden_note:
        human += f"\n\nThe previous attempt found too few relevant postings. {broaden_note}"
    return [SystemMessage(SEARCH_SYSTEM.format(max_calls=max_calls)), HumanMessage(human)]


def _posting_view(posting: JobPosting) -> dict[str, object]:
    return {
        "id": posting.posting_id,
        "title": posting.title,
        "company": posting.company,
        "location": posting.location,
        "contract": " ".join(filter(None, [posting.contract_time, posting.contract_type])) or None,
        "description": posting.description,
    }


def batch_messages(
    request: HiringRequest, plan: SearchPlan, postings: Sequence[JobPosting]
) -> list[BaseMessage]:
    target = {
        "role": request.role or plan.primary_title,
        "seniority": request.seniority,
        "work_mode": request.work_mode,
        "location": plan.display_location,
        "accepted_titles": plan.all_titles,
    }
    lines = "\n".join(
        json.dumps(_posting_view(posting), ensure_ascii=False) for posting in postings
    )
    human = (
        f"Target:\n{_json(target)}\n\n"
        f"Postings ({len(postings)}), one JSON object per line:\n{lines}"
    )
    return [SystemMessage(BATCH_SYSTEM), HumanMessage(human)]


def brief_messages(
    request: HiringRequest,
    plan: SearchPlan,
    stats: MarketStats,
    facts: Sequence[MarketFact],
    outlook: HiringOutlook,
    caveats: Sequence[str],
) -> list[BaseMessage]:
    fact_lines = "\n".join(
        f"[{fact.fact_id}] ({fact.confidence}, {fact.postings_count} postings) {fact.statement}"
        for fact in facts
    )
    observed_titles = [f"{title.name} ({title.postings})" for title in stats.demand.top_titles]
    signals = outlook.signals.model_dump()
    human = (
        f"Role: {request.role or plan.primary_title}\n"
        f"Location searched: {plan.display_location}\n"
        f"Seniority: {request.seniority}; work mode: {request.work_mode}\n\n"
        f"Facts:\n{fact_lines}\n\n"
        f"Observed titles: {', '.join(observed_titles) or 'none'}\n"
        f"Hiring outlook (fixed): {outlook.rating} with {outlook.confidence} confidence\n"
        f"Outlook signals (0-1 scale): {_json(signals)}\n"
    )
    if caveats:
        human += "\nCaveats to reflect where relevant:\n" + "\n".join(f"- {c}" for c in caveats)
    return [SystemMessage(BRIEF_SYSTEM), HumanMessage(human)]
