from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from talent_scout.domain.models import MarketBrief


class EventType(StrEnum):
    STARTED = "started"
    PROGRESS = "progress"
    INTERRUPT = "interrupt"
    COMPLETED = "completed"
    ERROR = "error"


class RunEvent(BaseModel):
    type: EventType
    thread_id: str
    node: str | None = None
    message: str | None = None
    interrupt: dict[str, Any] | None = None
    brief: MarketBrief | None = None


class RunPhase(StrEnum):
    AWAITING_INPUT = "awaiting_input"
    COMPLETED = "completed"
    IN_PROGRESS = "in_progress"


class RunSnapshot(BaseModel):
    thread_id: str
    phase: RunPhase
    interrupt: dict[str, Any] | None = None
    brief: MarketBrief | None = None
