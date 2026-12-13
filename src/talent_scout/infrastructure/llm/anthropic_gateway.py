import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import anthropic
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from talent_scout.domain.errors import LLMAuthenticationError, LLMGenerationError
from talent_scout.infrastructure.llm.contracts import (
    StructuredResult,
    TokenUsage,
    ToolCallResult,
)

logger = logging.getLogger(__name__)

_FATAL_ERRORS = (anthropic.AuthenticationError, anthropic.PermissionDeniedError)
_SLOT_ERRORS = (anthropic.APIError,)
_PARSE_ERRORS = (OutputParserException, ValidationError, ValueError)


@dataclass(frozen=True, slots=True)
class ModelSlot:
    name: str
    chat_model: BaseChatModel


def _usage(model: str, message: AIMessage | None) -> TokenUsage:
    metadata = getattr(message, "usage_metadata", None) or {}
    return TokenUsage(
        model=model,
        input_tokens=int(metadata.get("input_tokens", 0)),
        output_tokens=int(metadata.get("output_tokens", 0)),
    )


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error)[:300]}"


class AnthropicLLMGateway:
    def __init__(self, slots: Sequence[ModelSlot], *, parse_attempts: int) -> None:
        if not slots:
            raise ValueError("At least one model slot is required")
        self._slots = tuple(slots)
        self._parse_attempts = parse_attempts

    @property
    def slots(self) -> tuple[ModelSlot, ...]:
        return self._slots

    @property
    def model_names(self) -> list[str]:
        return [slot.name for slot in self._slots]

    def generate[T: BaseModel](
        self, schema: type[T], messages: Sequence[BaseMessage], *, task: str
    ) -> StructuredResult[T]:
        errors: list[str] = []
        attempts = 0
        for slot in self._slots:
            runnable = slot.chat_model.with_structured_output(
                schema, method="json_schema", include_raw=True
            )
            for _ in range(self._parse_attempts):
                attempts += 1
                try:
                    output = cast(dict[str, Any], runnable.invoke(list(messages)))
                except _FATAL_ERRORS as error:
                    raise LLMAuthenticationError(
                        "Anthropic rejected the API key; check ANTHROPIC_API_KEY"
                    ) from error
                except _SLOT_ERRORS as error:
                    errors.append(f"{slot.name}: {_describe(error)}")
                    logger.warning("%s failed on %s: %s", task, slot.name, _describe(error))
                    break
                except _PARSE_ERRORS as error:
                    errors.append(f"{slot.name}: {_describe(error)}")
                    logger.warning("%s returned malformed output on %s", task, slot.name)
                    continue
                parsed = output.get("parsed")
                raw = output.get("raw")
                if isinstance(parsed, schema):
                    return StructuredResult(
                        value=parsed,
                        model=slot.name,
                        usage=_usage(slot.name, raw),
                        attempts=attempts,
                        errors=tuple(errors),
                    )
                reason = output.get("parsing_error") or self._stop_reason(raw)
                errors.append(f"{slot.name}: unusable output ({reason})")
                logger.warning("%s returned unusable output on %s: %s", task, slot.name, reason)
        raise LLMGenerationError(f"{task} failed after {attempts} attempts: {'; '.join(errors)}")

    def call_tools(
        self, messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, task: str
    ) -> ToolCallResult:
        errors: list[str] = []
        for slot in self._slots:
            runnable = slot.chat_model.bind_tools(list(tools), tool_choice="auto")
            try:
                message = runnable.invoke(list(messages))
            except _FATAL_ERRORS as error:
                raise LLMAuthenticationError(
                    "Anthropic rejected the API key; check ANTHROPIC_API_KEY"
                ) from error
            except _SLOT_ERRORS as error:
                errors.append(f"{slot.name}: {_describe(error)}")
                logger.warning("%s failed on %s: %s", task, slot.name, _describe(error))
                continue
            if isinstance(message, AIMessage):
                return ToolCallResult(
                    message=message, model=slot.name, usage=_usage(slot.name, message)
                )
            errors.append(f"{slot.name}: unexpected response type {type(message).__name__}")
        raise LLMGenerationError(f"{task} failed: {'; '.join(errors)}")

    @staticmethod
    def _stop_reason(raw: AIMessage | None) -> str:
        if raw is None:
            return "no response"
        metadata = raw.response_metadata or {}
        return f"stop_reason={metadata.get('stop_reason', 'unknown')}"
