import json
from pathlib import Path

from talent_scout.application.events import EventType, RunEvent
from talent_scout.domain.models import MarketBrief
from talent_scout.presentation.cli.responders import ScriptedResponder
from talent_scout.presentation.markdown import MarkdownBriefRenderer
from talent_scout.presentation.output import BriefWriter, RunTranscript


def test_markdown_contains_every_required_section(texas_brief: MarketBrief) -> None:
    markdown = MarkdownBriefRenderer().render(texas_brief)

    for heading in (
        "## Summary",
        f"## Hiring outlook: {texas_brief.hiring_outlook.rating}",
        "## Key insights",
        "## Recommendations",
        "## Market snapshot",
        "## Run notes",
        "### Questions asked",
        "## Sources",
    ):
        assert heading in markdown
    assert "Which kind of engineer?" in markdown
    assert texas_brief.insights[0].finding in markdown


def test_markdown_escapes_table_breaking_characters(texas_brief: MarketBrief) -> None:
    insight = texas_brief.insights[0].model_copy(update={"finding": "Pipes | break\ntables"})
    brief = texas_brief.model_copy(update={"insights": [insight]})

    markdown = MarkdownBriefRenderer().render(brief)

    assert "Pipes \\| break tables" in markdown


def test_writer_saves_json_markdown_and_transcript(
    texas_brief: MarketBrief, tmp_path: Path
) -> None:
    transcript = RunTranscript(request="Engineer, Texas")
    transcript.record_event(
        RunEvent(
            type=EventType.INTERRUPT,
            thread_id="t1",
            interrupt={"kind": "clarification", "questions": []},
        )
    )
    transcript.record_response({"answers": {"r1q1": "Software"}})

    paths = BriefWriter().write(texas_brief, tmp_path, transcript)

    assert [path.name for path in paths] == ["brief.json", "brief.md", "transcript.json"]
    assert MarketBrief.model_validate_json((tmp_path / "brief.json").read_text()) == texas_brief
    saved = json.loads((tmp_path / "transcript.json").read_text())
    assert saved["thread_id"] == "t1"
    assert saved["events"][1] == {
        "type": "user_response",
        "response": {"answers": {"r1q1": "Software"}},
    }


def test_scripted_responder_replays_answers_in_order(tmp_path: Path) -> None:
    path = tmp_path / "answers.json"
    path.write_text(
        json.dumps({"clarifications": [{"answers": {"r1q1": "A"}}], "plan_reviews": ["approve"]})
    )
    responder = ScriptedResponder.from_file(path)

    assert responder.respond({"kind": "clarification"}) == {"answers": {"r1q1": "A"}}
    assert responder.respond({"kind": "plan_review"}) == "approve"
    assert responder.respond({"kind": "plan_review"}) == {"action": "approve"}
    assert responder.respond({"kind": "clarification"}) == []
