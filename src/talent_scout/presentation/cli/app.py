import logging
from collections.abc import Iterator
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown

from talent_scout.agent.diagram import render_mermaid
from talent_scout.application.container import Application, build_application
from talent_scout.application.events import EventType, RunEvent
from talent_scout.domain.errors import ConfigurationError, RunNotFoundError
from talent_scout.domain.models import MarketBrief
from talent_scout.domain.services.text import slugify
from talent_scout.presentation.cli.responders import (
    ConsoleResponder,
    InterruptResponder,
    ScriptedResponder,
)
from talent_scout.presentation.logging import configure_logging
from talent_scout.presentation.markdown import MarkdownBriefRenderer
from talent_scout.presentation.output import BriefWriter, RunTranscript

app = typer.Typer(
    help="Talent Market Scout: turn a hiring request into an evidence-backed market brief.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _open_application() -> Application:
    try:
        return build_application()
    except ConfigurationError as error:
        console.print(f"[bold red]Configuration error:[/] {error}")
        raise typer.Exit(code=2) from error


def _drive(
    application: Application,
    events: Iterator[RunEvent],
    responder: InterruptResponder,
    transcript: RunTranscript,
) -> MarketBrief | None:
    current = events
    while True:
        pending: RunEvent | None = None
        with console.status("[cyan]Working…[/]") as status:
            for event in current:
                transcript.record_event(event)
                if event.type == EventType.PROGRESS:
                    console.print(f"[green]✓[/] {event.message}")
                elif event.type == EventType.STARTED:
                    console.print(f"[bold]{event.message}[/] [dim](thread {event.thread_id})[/]")
                elif event.type == EventType.INTERRUPT:
                    pending = event
                elif event.type == EventType.COMPLETED:
                    return event.brief
                elif event.type == EventType.ERROR:
                    console.print(f"[bold red]Run failed:[/] {event.message}")
                    return None
                status.update(f"[cyan]{event.message or 'Working…'}[/]")
        if pending is None or pending.interrupt is None:
            return None
        response = responder.respond(pending.interrupt)
        transcript.record_response(response)
        current = application.service.resume(pending.thread_id, response)


def _finish(brief: MarketBrief | None, transcript: RunTranscript, output_dir: Path | None) -> None:
    if brief is None:
        raise typer.Exit(code=1)
    console.rule("[bold green]Market brief[/]")
    console.print(Markdown(MarkdownBriefRenderer().render(brief)))
    directory = output_dir or Path("runs") / f"{slugify(transcript.request)}-{transcript.thread_id}"
    for path in BriefWriter().write(brief, directory, transcript):
        console.print(f"[dim]Saved {path}[/]")


@app.command()
def run(
    request: str = typer.Argument(..., help="Hiring request, e.g. 'Data Analyst, Bangalore'."),
    user: str = typer.Option("default", help="User id used to remember preferences."),
    auto_approve: bool = typer.Option(False, help="Skip the plan approval pause."),
    answers: Path | None = typer.Option(
        None, help="JSON file with scripted answers for non-interactive runs."
    ),
    output_dir: Path | None = typer.Option(None, help="Directory for brief.json and brief.md."),
    verbose: bool = typer.Option(False, help="Show detailed logs."),
) -> None:
    configure_logging(verbose)
    responder: InterruptResponder = (
        ScriptedResponder.from_file(answers) if answers else ConsoleResponder(console)
    )
    application = _open_application()
    transcript = RunTranscript(request=request)
    try:
        events = application.service.start(
            request, user_id=user, require_plan_approval=not auto_approve
        )
        brief = _drive(application, events, responder, transcript)
    except ValueError as error:
        console.print(f"[bold red]Invalid request:[/] {error}")
        raise typer.Exit(code=2) from error
    finally:
        application.close()
    _finish(brief, transcript, output_dir)


@app.command()
def resume(
    thread_id: str = typer.Argument(..., help="Thread id of a paused run."),
    output_dir: Path | None = typer.Option(None, help="Directory for brief.json and brief.md."),
    verbose: bool = typer.Option(False, help="Show detailed logs."),
) -> None:
    configure_logging(verbose)
    application = _open_application()
    try:
        snapshot = application.service.snapshot(thread_id)
        transcript = RunTranscript(request=f"resume-{thread_id}", thread_id=thread_id)
        if snapshot.brief is not None:
            brief: MarketBrief | None = snapshot.brief
        elif snapshot.interrupt is None:
            console.print("[yellow]That run is not waiting for input.[/]")
            raise typer.Exit(code=1)
        else:
            responder = ConsoleResponder(console)
            response = responder.respond(snapshot.interrupt)
            transcript.record_response(response)
            events = application.service.resume(thread_id, response)
            brief = _drive(application, events, responder, transcript)
    except RunNotFoundError as error:
        console.print(f"[bold red]{error}[/]")
        raise typer.Exit(code=1) from error
    finally:
        application.close()
    _finish(brief, transcript, output_dir)


@app.command()
def graph() -> None:
    console.print(render_mermaid(), markup=False, highlight=False)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Interface to bind."),
    port: int = typer.Option(8000, help="Port to listen on."),
) -> None:
    configure_logging(False)
    uvicorn.run("talent_scout.presentation.web.app:create_app", host=host, port=port, factory=True)


def main() -> None:
    logging.captureWarnings(True)
    app()
