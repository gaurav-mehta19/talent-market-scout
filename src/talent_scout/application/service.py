import itertools
import logging
import uuid
from collections.abc import Iterator
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from talent_scout.agent.state import RunOptions
from talent_scout.application.events import EventType, RunEvent, RunPhase, RunSnapshot
from talent_scout.application.progress import describe_progress
from talent_scout.domain.errors import RunNotFoundError, ScoutError
from talent_scout.domain.models import HiringRequest, MarketBrief

logger = logging.getLogger(__name__)

_INTERRUPT_KEY = "__interrupt__"
_MAX_REQUEST_LENGTH = 500
_RECURSION_LIMIT = 80


class ScoutService:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    @staticmethod
    def new_thread_id() -> str:
        return uuid.uuid4().hex

    def start(
        self,
        request_text: str,
        *,
        user_id: str,
        require_plan_approval: bool = True,
        thread_id: str | None = None,
    ) -> Iterator[RunEvent]:
        text = " ".join(request_text.split())
        if not text:
            raise ValueError("The hiring request is empty.")
        if len(text) > _MAX_REQUEST_LENGTH:
            raise ValueError(f"The hiring request is longer than {_MAX_REQUEST_LENGTH} characters.")
        thread = thread_id or self.new_thread_id()
        inputs = {
            "request": HiringRequest(raw_text=text),
            "options": RunOptions(user_id=user_id, require_plan_approval=require_plan_approval),
        }
        started = RunEvent(
            type=EventType.STARTED, thread_id=thread, message=f"Started run for '{text}'."
        )
        return itertools.chain([started], self._run(inputs, thread))

    def resume(self, thread_id: str, response: Any) -> Iterator[RunEvent]:
        snapshot = self.snapshot(thread_id)
        if snapshot.phase != RunPhase.AWAITING_INPUT:
            raise RunNotFoundError(f"Run {thread_id} is not waiting for input.")
        return self._run(Command(resume=response), thread_id)

    def snapshot(self, thread_id: str) -> RunSnapshot:
        state = self._graph.get_state(self._config(thread_id))
        if not state.values and not state.next:
            raise RunNotFoundError(f"No run found with id {thread_id}.")
        if state.interrupts:
            return RunSnapshot(
                thread_id=thread_id,
                phase=RunPhase.AWAITING_INPUT,
                interrupt=self._payload(state.interrupts[0].value),
            )
        brief = state.values.get("brief")
        if isinstance(brief, MarketBrief) and not state.next:
            return RunSnapshot(thread_id=thread_id, phase=RunPhase.COMPLETED, brief=brief)
        return RunSnapshot(thread_id=thread_id, phase=RunPhase.IN_PROGRESS)

    def _run(self, payload: Any, thread_id: str) -> Iterator[RunEvent]:
        config = self._config(thread_id)
        try:
            for chunk in self._graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == _INTERRUPT_KEY:
                        for item in update:
                            yield RunEvent(
                                type=EventType.INTERRUPT,
                                thread_id=thread_id,
                                interrupt=self._payload(item.value),
                            )
                        return
                    yield RunEvent(
                        type=EventType.PROGRESS,
                        thread_id=thread_id,
                        node=node,
                        message=describe_progress(
                            node, update if isinstance(update, dict) else None
                        ),
                    )
        except ScoutError as error:
            logger.warning("Run %s stopped: %s", thread_id, error)
            yield RunEvent(type=EventType.ERROR, thread_id=thread_id, message=str(error))
            return
        except Exception:
            logger.exception("Run %s failed unexpectedly", thread_id)
            yield RunEvent(
                type=EventType.ERROR,
                thread_id=thread_id,
                message="The run failed unexpectedly; see the server log for details.",
            )
            return
        snapshot = self.snapshot(thread_id)
        if snapshot.brief is not None:
            yield RunEvent(type=EventType.COMPLETED, thread_id=thread_id, brief=snapshot.brief)
            return
        yield RunEvent(
            type=EventType.ERROR,
            thread_id=thread_id,
            message="The run ended without producing a brief.",
        )

    @staticmethod
    def _payload(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {"value": value}

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": _RECURSION_LIMIT}
