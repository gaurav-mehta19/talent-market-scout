import json
from collections import deque
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from talent_scout.agent.interrupts import InterruptKind


class InterruptResponder(Protocol):
    def respond(self, payload: dict[str, Any]) -> Any: ...


class ScriptedResponder:
    def __init__(self, clarifications: list[Any], plan_reviews: list[Any]) -> None:
        self._clarifications = deque(clarifications)
        self._plan_reviews = deque(plan_reviews)

    @classmethod
    def from_file(cls, path: Path) -> "ScriptedResponder":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("The answers file must contain a JSON object.")
        clarifications = data.get("clarifications", [])
        plan_reviews = data.get("plan_reviews", [])
        if not isinstance(clarifications, list) or not isinstance(plan_reviews, list):
            raise ValueError("'clarifications' and 'plan_reviews' must be JSON arrays.")
        return cls(clarifications, plan_reviews)

    def respond(self, payload: dict[str, Any]) -> Any:
        if payload.get("kind") == InterruptKind.PLAN_REVIEW:
            return self._plan_reviews.popleft() if self._plan_reviews else {"action": "approve"}
        return self._clarifications.popleft() if self._clarifications else []


class ConsoleResponder:
    def __init__(self, console: Console) -> None:
        self._console = console

    def respond(self, payload: dict[str, Any]) -> Any:
        if payload.get("kind") == InterruptKind.PLAN_REVIEW:
            return self._review_plan(payload)
        return self._answer_questions(payload)

    def _answer_questions(self, payload: dict[str, Any]) -> dict[str, str]:
        console = self._console
        console.rule(
            f"[bold yellow]Clarification needed[/] (round {payload.get('round_number')} of "
            f"{payload.get('max_rounds')})"
        )
        answers: dict[str, str] = {}
        for question in payload.get("questions", []):
            console.print(f"\n[bold]{question['question']}[/]")
            if question.get("reason"):
                console.print(f"[dim]{question['reason']}[/]")
            options: list[str] = question.get("options") or []
            for index, option in enumerate(options, start=1):
                console.print(f"  [cyan]{index}[/]. {option}")
            raw = Prompt.ask("Your answer (number or text)", console=console, default="")
            answers[question["question_id"]] = self._resolve_option(raw, options)
        return answers

    @staticmethod
    def _resolve_option(raw: str, options: list[str]) -> str:
        text = raw.strip()
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        return text

    def _review_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        console = self._console
        plan = payload.get("plan", {})
        console.rule("[bold yellow]Review the search plan[/]")
        table = Table(show_header=False, box=None)
        titles = [plan.get("primary_title", ""), *plan.get("title_variants", [])]
        location = plan.get("location") or "whole country"
        table.add_row("Titles", ", ".join(title for title in titles if title))
        table.add_row("Location", f"{location} ({str(plan.get('country_code', '')).upper()})")
        table.add_row("Date window", f"last {plan.get('max_days_old')} days")
        table.add_row("Target postings", str(plan.get("target_postings")))
        table.add_row("Rationale", plan.get("rationale") or "")
        console.print(table)
        choices = ["a", "e", "r"] if payload.get("can_revise") else ["a", "e"]
        action = Prompt.ask(
            "[a]pprove, [e]dit" + (", or ask to [r]evise" if "r" in choices else ""),
            choices=choices,
            default="a",
            console=console,
        )
        if action == "e":
            return {"action": "edit", "edits": self._collect_edits(plan)}
        if action == "r":
            feedback = Prompt.ask("What should change?", console=console)
            return {"action": "revise", "feedback": feedback}
        return {"action": "approve"}

    def _collect_edits(self, plan: dict[str, Any]) -> dict[str, Any]:
        console = self._console
        edits: dict[str, Any] = {}
        variants = Prompt.ask(
            "Title variants (comma separated, blank to keep)", default="", console=console
        )
        if variants.strip():
            edits["title_variants"] = [v.strip() for v in variants.split(",") if v.strip()]
        location = Prompt.ask(
            "Location (blank to keep, '*' for the whole country)", default="", console=console
        )
        if location.strip() == "*":
            edits["search_nationwide"] = True
        elif location.strip():
            edits["location"] = location.strip()
        days = Prompt.ask("Date window in days (blank to keep)", default="", console=console)
        if days.strip().isdigit():
            edits["max_days_old"] = int(days)
        target = Prompt.ask("Target postings (blank to keep)", default="", console=console)
        if target.strip().isdigit():
            edits["target_postings"] = int(target)
        return edits
