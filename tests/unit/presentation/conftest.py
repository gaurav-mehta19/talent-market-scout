import pytest

from talent_scout.agent.schemas import (
    BatchExtractionDraft,
    BriefDraft,
    RequestAssessmentDraft,
    SearchPlanDraft,
)
from talent_scout.application.container import Application
from talent_scout.domain.models import LocationScope, MarketBrief
from tests.fakes import (
    FakeJobBoard,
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
from tests.harness import Harness, build_harness, drive, make_settings

TEXAS_POOL = inventory(
    "Software Engineer", 60, location="Austin", currency="USD", base_salary=120_000
)


def texas_harness() -> Harness:
    reasoning = ScriptedLLM(
        {
            RequestAssessmentDraft: in_order(
                assessment(
                    None,
                    "Texas",
                    "us",
                    clear=False,
                    scope=LocationScope.REGION,
                    questions=[question("Which kind of engineer?", "Software", "Civil")],
                ),
                assessment("Software Engineer", "Austin", "us"),
            ),
            SearchPlanDraft: in_order(plan_draft("Software Engineer", [], "Austin")),
            BatchExtractionDraft: batch_extractor(),
            BriefDraft: brief_writer("Software Engineer"),
        },
        tool_responder=search_agent(pages=2),
    )
    return build_harness(reasoning=reasoning, board=FakeJobBoard(lambda _: TEXAS_POOL))


@pytest.fixture
def harness() -> Harness:
    return texas_harness()


@pytest.fixture
def application(harness: Harness) -> Application:
    return Application(settings=make_settings(), graph=harness.graph, service=harness.service)


@pytest.fixture(scope="module")
def texas_brief() -> MarketBrief:
    return drive(
        texas_harness().service,
        "Engineer, Texas",
        [{"answers": {"r1q1": "Software"}}],
    ).brief
