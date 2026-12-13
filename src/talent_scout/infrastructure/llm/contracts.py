from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class TokenUsage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class StructuredResult[T: BaseModel]:
    value: T
    model: str
    usage: TokenUsage
    attempts: int = 1
    errors: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ToolCallResult:
    message: AIMessage
    model: str
    usage: TokenUsage


class StructuredLLM(Protocol):
    def generate[T: BaseModel](
        self, schema: type[T], messages: Sequence[BaseMessage], *, task: str
    ) -> StructuredResult[T]: ...


class ToolCallingLLM(Protocol):
    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, task: str
    ) -> ToolCallResult: ...
