import pytest
from langgraph.store.memory import InMemoryStore

from talent_scout.agent.schemas import (
    BatchExtractionDraft,
    BriefDraft,
    RequestAssessmentDraft,
    SearchPlanDraft,
)
from talent_scout.application.events import EventType, RunPhase
from talent_scout.domain.errors import JobSearchAuthError, RunNotFoundError
from talent_scout.domain.models import (
    ConfidenceLevel,
    LocationScope,
    OutlookRating,
    SearchQuery,
    UserPreferences,
)
from talent_scout.infrastructure.persistence.preferences import PreferenceRepository
from tests.fakes import (
    FakeJobBoard,
    FixedFxProvider,
    ScriptedLLM,
    assessment,
    batch_extractor,
    brief_writer,
    in_order,
    inventory,
    plan_draft,
    question,
    search_agent,
)
from tests.harness import build_harness, drive, make_settings

BANGALORE_POOLS = {
    "data analyst": inventory("Data Analyst", 150, location="Bangalore"),
    "business data analyst": inventory("Business Data Analyst", 110, location="Bangalore"),
}


def bangalore_catalogue(query: SearchQuery) -> list:
    return BANGALORE_POOLS.get(query.keywords.lower(), [])


def data_analyst_llms(**assessment_overrides: object) -> tuple[ScriptedLLM, ScriptedLLM]:
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(
                assessment("Data Analyst", "Bangalore", "in", **assessment_overrides)
            ),
            SearchPlanDraft: in_order(
                plan_draft("Data Analyst", ["Business Data Analyst"], "Bangalore")
            ),
            BriefDraft: brief_writer("Data Analyst"),
        },
        tool_responder=search_agent(pages=4),
    )
    extraction = ScriptedLLM({BatchExtractionDraft: batch_extractor()})
    return reasoning, extraction


def test_clear_request_runs_end_to_end_and_batches_large_volumes() -> None:
    reasoning, extraction = data_analyst_llms()
    harness = build_harness(
        reasoning=reasoning, extraction=extraction, board=FakeJobBoard(bangalore_catalogue)
    )

    result = drive(harness.service, "Data Analyst, Bangalore")
    brief = result.brief

    assert result.interrupts == []
    assert result.events[0].type == EventType.STARTED
    assert brief.market_snapshot.analysed_postings == 260
    assert sum(task.startswith("analyse_batch_") for task in extraction.tasks) == 6
    assert brief.run_notes.posting_counts.unique == 260
    assert brief.run_notes.clarifications == []
    assert brief.hiring_outlook.rating in set(OutlookRating)
    assert 4 <= len(brief.insights) <= 7
    assert all(insight.postings_count > 0 for insight in brief.insights)
    assert brief.recommendations.salary_band is not None
    assert brief.recommendations.salary_band.currency == "INR"
    assert brief.recommendations.salary_band.period == "year"


def test_skills_are_counted_once_per_posting_and_variants_are_merged() -> None:
    reasoning, extraction = data_analyst_llms()
    harness = build_harness(
        reasoning=reasoning, extraction=extraction, board=FakeJobBoard(bangalore_catalogue)
    )

    brief = drive(harness.service, "Data Analyst, Bangalore").brief
    skills = {skill.name: skill for skill in brief.market_snapshot.skills.top_skills}
    relevant = brief.market_snapshot.demand.relevant_postings

    assert skills["SQL"].postings == relevant
    assert "PostgreSQL" in skills
    assert "Postgres" not in skills
    assert "Data Visualization" in skills
    assert all(skill.postings <= relevant for skill in skills.values())
    assert "Underwater Basket Weaving" not in brief.recommendations.lead_skills


def test_predicted_salaries_are_excluded_from_pay_statistics() -> None:
    reasoning, extraction = data_analyst_llms()
    harness = build_harness(
        reasoning=reasoning, extraction=extraction, board=FakeJobBoard(bangalore_catalogue)
    )

    pay = drive(harness.service, "Data Analyst, Bangalore").brief.market_snapshot.compensation

    assert pay.estimated_excluded > 0
    assert pay.sample_size > 0
    assert pay.p25 is not None and pay.median is not None and pay.p75 is not None
    assert pay.p25 <= pay.median <= pay.p75


def test_ambiguous_request_pauses_for_clarification_and_plan_review() -> None:
    austin = inventory(
        "Software Engineer", 90, location="Austin", currency="USD", base_salary=110_000
    )
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(
                assessment(
                    None,
                    "Texas",
                    "us",
                    clear=False,
                    scope=LocationScope.REGION,
                    questions=[
                        question("Which kind of engineer?", "Software Engineer", "Civil Engineer"),
                        question("Which city in Texas?", "Austin", "Dallas", "Anywhere in Texas"),
                    ],
                ),
                assessment("Software Engineer", "Austin", "us"),
            ),
            SearchPlanDraft: in_order(
                plan_draft("Software Engineer", ["Software Developer"], "Austin"),
                plan_draft("Software Engineer", ["Backend Engineer"], "Austin"),
            ),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Software Engineer"),
        },
        tool_responder=search_agent(pages=2),
    )
    harness = build_harness(
        reasoning=reasoning,
        board=FakeJobBoard(lambda query: austin if "Engineer" in query.keywords else []),
    )

    result = drive(
        harness.service,
        "Engineer, Texas",
        [
            {"answers": {"r1q1": "Software Engineer", "r1q2": "Austin"}},
            {"action": "revise", "feedback": "Include backend engineering titles."},
            {"action": "edit", "edits": {"max_days_old": 14}},
        ],
        require_plan_approval=True,
    )
    brief = result.brief

    kinds = [payload["kind"] for payload in result.interrupts]
    assert kinds == ["clarification", "plan_review", "plan_review"]
    assert [q["question_id"] for q in result.interrupts[0]["questions"]] == ["r1q1", "r1q2"]
    assert result.interrupts[2]["plan"]["title_variants"] == ["Backend Engineer"]
    answers = {item.question_id: item.answer for item in brief.run_notes.clarifications}
    assert answers == {"r1q1": "Software Engineer", "r1q2": "Austin"}
    assert brief.role == "Software Engineer"
    assert brief.run_notes.search_plan is not None
    assert brief.run_notes.search_plan.max_days_old == 14
    assert {query.max_days_old for query in harness.board.queries} == {14}
    assert "Software Engineer" in str(reasoning.prompts["assess_request"][1][-1].content)


def test_vague_answers_are_recorded_and_the_final_round_proceeds_with_assumptions() -> None:
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(
                assessment(None, None, "us", clear=False, questions=[question("Which role?")]),
                assessment(None, None, "us", clear=False, questions=[question("Which role?")]),
                assessment(
                    "Engineer",
                    None,
                    "us",
                    clear=False,
                    scope=LocationScope.COUNTRY,
                    assumptions=["Searched all engineering roles nationwide."],
                ),
            ),
            SearchPlanDraft: in_order(plan_draft("Engineer")),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Engineer"),
        },
        tool_responder=search_agent(pages=1),
    )
    pool = inventory("Engineer", 40, location=None, currency="USD", base_salary=90_000)
    harness = build_harness(reasoning=reasoning, board=FakeJobBoard(lambda _: pool))

    result = drive(harness.service, "Engineer", ["not sure", ""])
    brief = result.brief

    assert len(result.interrupts) == 2
    assert [item.answer for item in brief.run_notes.clarifications] == ["not sure", "(no answer)"]
    assert "Searched all engineering roles nationwide." in brief.run_notes.assumptions
    assert brief.location == "All of US"


def test_thin_results_broaden_the_search_up_to_two_times() -> None:
    nationwide = inventory(
        "Software Engineer", 80, location=None, currency="USD", base_salary=100_000
    )
    local = nationwide[:5]

    def catalogue(query: SearchQuery) -> list:
        return local if query.location else nationwide

    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(assessment("Software Engineer", "Austin", "us")),
            SearchPlanDraft: in_order(plan_draft("Software Engineer", [], "Austin", days=30)),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Software Engineer"),
        },
        tool_responder=search_agent(pages=2),
    )
    harness = build_harness(reasoning=reasoning, board=FakeJobBoard(catalogue))

    brief = drive(harness.service, "Software Engineer, Austin").brief
    queries = harness.board.queries

    assert len(brief.run_notes.broaden_steps) == 2
    assert brief.run_notes.fetch_attempts == 3
    assert any(query.distance_km == 50 and query.max_days_old == 60 for query in queries)
    assert queries[-1].location is None and queries[-1].max_days_old == 90
    assert brief.market_snapshot.location_broadened is True
    assert brief.market_snapshot.demand.relevant_postings == 80
    assert brief.hiring_outlook.confidence == ConfidenceLevel.MEDIUM


def test_niche_role_continues_after_retries_and_says_so() -> None:
    pool = inventory("Quantum Error Correction Researcher", 4, location=None, currency="GBP")
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(
                assessment("Quantum Error Correction Researcher", None, "gb")
            ),
            SearchPlanDraft: in_order(plan_draft("Quantum Error Correction Researcher")),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Quantum Error Correction Researcher"),
        },
        tool_responder=search_agent(pages=1),
    )
    harness = build_harness(reasoning=reasoning, board=FakeJobBoard(lambda _: pool))

    brief = drive(harness.service, "Quantum Error Correction Researcher, UK").brief

    assert len(brief.run_notes.broaden_steps) == 2
    assert any("treat the findings as directional" in w for w in brief.run_notes.warnings)
    assert brief.hiring_outlook.confidence == ConfidenceLevel.LOW
    assert all(insight.confidence == ConfidenceLevel.LOW for insight in brief.insights)


def test_model_outage_degrades_to_rule_based_pipeline() -> None:
    store = InMemoryStore()
    PreferenceRepository(store).save("tester", UserPreferences(country_code="in"))
    pool = inventory("Data Analyst", 60, location="Bangalore")
    harness = build_harness(
        reasoning=ScriptedLLM(), board=FakeJobBoard(lambda _: pool), store=store
    )

    brief = drive(harness.service, "Data Analyst, Bangalore").brief
    warnings = " ".join(brief.run_notes.warnings)

    assert "Request assessment failed" in warnings
    assert "Search agent unavailable" in warnings
    assert "Analysis batch 1" in warnings
    assert "Brief writer model failed" in warnings
    assert brief.market_snapshot.demand.relevant_postings == 60
    assert brief.summary
    assert len(brief.insights) >= 4
    assert {query.keywords for query in harness.board.queries} == {"Data Analyst"}


def test_rejected_job_board_credentials_stop_searching_and_explain_why() -> None:
    reasoning, extraction = data_analyst_llms()
    board = FakeJobBoard(bangalore_catalogue, error=JobSearchAuthError("bad credentials"))
    harness = build_harness(reasoning=reasoning, extraction=extraction, board=board)

    brief = drive(harness.service, "Data Analyst, Bangalore").brief

    assert len(board.queries) == 2
    assert brief.run_notes.broaden_steps == []
    assert any("rejected the API credentials" in w for w in brief.run_notes.warnings)
    assert brief.market_snapshot.demand.relevant_postings == 0
    assert brief.hiring_outlook.rating == OutlookRating.COMPETITIVE
    assert brief.hiring_outlook.confidence == ConfidenceLevel.LOW
    assert "write_brief" not in reasoning.tasks


def test_unsupported_market_is_explained_without_searching() -> None:
    reasoning = ScriptedLLM(
        {RequestAssessmentDraft: in_order(assessment("Data Analyst", "Tokyo", "jp"))}
    )
    board = FakeJobBoard(lambda _: [])
    harness = build_harness(
        reasoning=reasoning, board=board, settings=make_settings(max_clarification_rounds=1)
    )

    result = drive(harness.service, "Data Analyst, Tokyo", [{"answers": {"r1q1": "Japan"}}])
    brief = result.brief

    assert "country" in result.interrupts[0]["questions"][0]["question"].lower()
    assert board.queries == []
    assert any("not covered by Adzuna" in w for w in brief.run_notes.warnings)
    assert brief.insights[0].fact_id == "demand.none"


def test_tool_calls_beyond_the_per_turn_cap_are_skipped() -> None:
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(assessment("Data Analyst", "Bangalore", "in")),
            SearchPlanDraft: in_order(
                plan_draft("Data Analyst", ["Business Data Analyst", "Reporting Analyst"])
            ),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Data Analyst"),
        },
        tool_responder=search_agent(pages=1),
    )
    harness = build_harness(
        reasoning=reasoning,
        board=FakeJobBoard(bangalore_catalogue),
        settings=make_settings(max_tool_calls_per_turn=2, min_relevant_postings=10),
    )

    drive(harness.service, "Data Analyst, Bangalore")
    second_turn = reasoning.prompts["search_agent"][1]

    assert {query.keywords for query in harness.board.queries} == {
        "Data Analyst",
        "Business Data Analyst",
    }
    assert "per-turn call limit" in str(second_turn[-1].content)


def test_fabricated_numbers_from_the_writer_are_replaced_with_facts() -> None:
    _, extraction = data_analyst_llms()
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(assessment("Data Analyst", "Bangalore", "in")),
            SearchPlanDraft: in_order(plan_draft("Data Analyst", [], "Bangalore")),
            BriefDraft: brief_writer("Data Analyst", fabricated_finding="Demand grew 937% in Q3."),
        },
        tool_responder=search_agent(pages=4),
    )
    harness = build_harness(
        reasoning=reasoning, extraction=extraction, board=FakeJobBoard(bangalore_catalogue)
    )

    brief = drive(harness.service, "Data Analyst, Bangalore").brief

    assert all("937" not in insight.finding for insight in brief.insights)
    assert any("cited numbers not in the data" in w for w in brief.run_notes.warnings)


def test_preferences_are_remembered_across_runs_and_currency_is_converted() -> None:
    store = InMemoryStore()
    fx = FixedFxProvider(rate=0.012)
    first_reasoning, extraction = data_analyst_llms(currency="USD")
    first = build_harness(
        reasoning=first_reasoning,
        extraction=extraction,
        board=FakeJobBoard(bangalore_catalogue),
        fx=fx,
        store=store,
    )
    first_brief = drive(first.service, "Data Analyst, Bangalore, pay in USD").brief

    converted = first_brief.recommendations.converted_salary_band
    assert converted is not None and converted.currency == "USD"
    assert PreferenceRepository(store).load("tester") == UserPreferences(
        currency="USD", country_code="in"
    )

    second_reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(assessment("Data Analyst", "Bangalore", None)),
            SearchPlanDraft: in_order(plan_draft("Data Analyst", [], "Bangalore")),
            BriefDraft: brief_writer("Data Analyst"),
        },
        tool_responder=search_agent(pages=4),
    )
    second = build_harness(
        reasoning=second_reasoning,
        extraction=extraction,
        board=FakeJobBoard(bangalore_catalogue),
        fx=fx,
        store=store,
    )
    second_brief = drive(second.service, "Data Analyst, Bangalore").brief

    assert second_brief.request.country_code == "in"
    assert second_brief.request.currency == "USD"
    assert any("saved job market" in a for a in second_brief.run_notes.assumptions)


def test_fx_outage_keeps_local_currency_and_warns() -> None:
    reasoning, extraction = data_analyst_llms(currency="USD")
    harness = build_harness(
        reasoning=reasoning,
        extraction=extraction,
        board=FakeJobBoard(bangalore_catalogue),
        fx=FixedFxProvider(fail=True),
    )

    brief = drive(harness.service, "Data Analyst, Bangalore").brief

    assert brief.recommendations.converted_salary_band is None
    assert any("pay is shown in INR only" in w for w in brief.run_notes.warnings)


def test_service_validates_input_and_reports_run_state() -> None:
    reasoning, extraction = data_analyst_llms()
    harness = build_harness(
        reasoning=reasoning, extraction=extraction, board=FakeJobBoard(bangalore_catalogue)
    )
    service = harness.service

    with pytest.raises(ValueError):
        service.start("   ", user_id="tester")
    with pytest.raises(ValueError):
        service.start("x" * 501, user_id="tester")
    with pytest.raises(RunNotFoundError):
        service.resume("missing-thread", {"answers": {}})

    result = drive(service, "Data Analyst, Bangalore")
    thread_id = result.events[0].thread_id

    assert service.snapshot(thread_id).phase == RunPhase.COMPLETED
    with pytest.raises(RunNotFoundError):
        service.resume(thread_id, {"answers": {}})
