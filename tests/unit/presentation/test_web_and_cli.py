import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from talent_scout.application.container import Application
from talent_scout.domain.errors import ConfigurationError
from talent_scout.presentation.cli import app as cli
from talent_scout.presentation.web.app import create_app


def events_of(body: str) -> list[dict[str, Any]]:
    frames = [frame for frame in body.split("\n\n") if frame.strip()]
    return [json.loads(frame.split("data: ", 1)[1]) for frame in frames]


def test_web_run_pauses_for_questions_and_resumes_to_a_brief(application: Application) -> None:
    with TestClient(create_app(application)) as client:
        started = client.post("/api/runs", json={"request": "Engineer, Texas", "user_id": "web"})
        first = events_of(started.text)
        thread_id = first[0]["thread_id"]

        snapshot = client.get(f"/api/runs/{thread_id}").json()
        resumed = client.post(
            f"/api/runs/{thread_id}/resume", json={"response": {"answers": {"r1q1": "Software"}}}
        )
        second = events_of(resumed.text)
        approved = client.post(
            f"/api/runs/{thread_id}/resume", json={"response": {"action": "approve"}}
        )
        third = events_of(approved.text)
        markdown = client.get(f"/api/runs/{thread_id}/brief.md")

    assert started.headers["content-type"].startswith("text/event-stream")
    assert first[0]["type"] == "started"
    assert first[-1]["type"] == "interrupt"
    assert first[-1]["interrupt"]["questions"][0]["question_id"] == "r1q1"
    assert snapshot["phase"] == "awaiting_input"
    assert second[-1]["type"] == "interrupt"
    assert second[-1]["interrupt"]["kind"] == "plan_review"
    assert third[-1]["type"] == "completed"
    assert third[-1]["brief"]["role"] == "Software Engineer"
    assert third[-1]["markdown"].startswith("# ")
    assert any(event["type"] == "progress" for event in third)
    assert markdown.status_code == 200
    assert "## Summary" in markdown.text


def test_web_rejects_invalid_requests(application: Application) -> None:
    with TestClient(create_app(application)) as client:
        too_short = client.post("/api/runs", json={"request": "x"})
        unknown = client.post("/api/runs/nope/resume", json={"response": "approve"})
        missing = client.get("/api/runs/nope")

    assert too_short.status_code == 422
    assert unknown.status_code == 404
    assert missing.status_code == 404


def test_web_reports_missing_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> Application:
        raise ConfigurationError("Missing required settings: ANTHROPIC_API_KEY")

    monkeypatch.setattr("talent_scout.presentation.web.app.build_application", fail)

    with TestClient(create_app()) as client:
        health = client.get("/api/health").json()
        run = client.post("/api/runs", json={"request": "Data Analyst, Pune"})
        page = client.get("/")

    assert health["status"] == "misconfigured"
    assert run.status_code == 503
    assert "ANTHROPIC_API_KEY" in run.json()["detail"]
    assert page.status_code == 200


def test_ui_assets_are_revalidated_so_updates_are_never_stale(application: Application) -> None:
    with TestClient(create_app(application)) as client:
        responses = [client.get(path) for path in ("/", "/static/app.js", "/static/styles.css")]
        head = client.head("/")

    assert all(response.status_code == 200 for response in responses)
    assert all(response.headers["cache-control"] == "no-cache" for response in responses)
    assert head.status_code == 200


def test_cli_run_with_scripted_answers_writes_the_brief(
    application: Application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"clarifications": [{"answers": {"r1q1": "Software"}}]}))
    output = tmp_path / "out"
    monkeypatch.setattr(cli, "build_application", lambda: application)

    result = CliRunner().invoke(
        cli.app,
        [
            "run",
            "Engineer, Texas",
            "--auto-approve",
            "--answers",
            str(answers),
            "--output-dir",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    transcript = json.loads((output / "transcript.json").read_text())
    kinds = [entry["type"] for entry in transcript["events"]]
    assert "interrupt" in kinds and "user_response" in kinds and "completed" in kinds
    assert json.loads((output / "brief.json").read_text())["role"] == "Software Engineer"


def test_cli_exits_cleanly_when_configuration_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> Application:
        raise ConfigurationError("Missing required settings: ADZUNA_APP_ID")

    monkeypatch.setattr(cli, "build_application", fail)

    result = CliRunner().invoke(cli.app, ["run", "Data Analyst, Pune", "--auto-approve"])

    assert result.exit_code == 2
    assert "ADZUNA_APP_ID" in result.output


def test_cli_prints_the_graph() -> None:
    result = CliRunner().invoke(cli.app, ["graph"])

    assert result.exit_code == 0
    assert "ask_clarification" in result.output
    assert "analyse_batch" in result.output
