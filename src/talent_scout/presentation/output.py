import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from talent_scout.application.events import RunEvent
from talent_scout.domain.models import MarketBrief
from talent_scout.presentation.markdown import MarkdownBriefRenderer


@dataclass
class RunTranscript:
    request: str
    thread_id: str | None = None
    entries: list[dict[str, Any]] = field(default_factory=list)

    def record_event(self, event: RunEvent) -> None:
        self.thread_id = event.thread_id
        entry: dict[str, Any] = {"type": event.type.value}
        if event.node:
            entry["node"] = event.node
        if event.message:
            entry["message"] = event.message
        if event.interrupt is not None:
            entry["interrupt"] = event.interrupt
        self.entries.append(entry)

    def record_response(self, response: Any) -> None:
        self.entries.append({"type": "user_response", "response": response})

    def to_dict(self) -> dict[str, Any]:
        return {"request": self.request, "thread_id": self.thread_id, "events": self.entries}


class BriefWriter:
    def __init__(self, renderer: MarkdownBriefRenderer | None = None) -> None:
        self._renderer = renderer or MarkdownBriefRenderer()

    def write(
        self, brief: MarketBrief, directory: Path, transcript: RunTranscript | None = None
    ) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / "brief.json"
        markdown_path = directory / "brief.md"
        json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        markdown_path.write_text(self._renderer.render(brief), encoding="utf-8")
        written = [json_path, markdown_path]
        if transcript is not None:
            transcript_path = directory / "transcript.json"
            transcript_path.write_text(
                json.dumps(transcript.to_dict(), indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            written.append(transcript_path)
        return written
