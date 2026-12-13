from collections.abc import Sequence
from typing import Any

import anthropic
import httpx
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from talent_scout.domain.errors import LLMAuthenticationError, LLMGenerationError
from talent_scout.infrastructure.llm.anthropic_gateway import AnthropicLLMGateway, ModelSlot

REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
MESSAGES = [HumanMessage("hello")]


class Answer(BaseModel):
    text: str


class StubRunnable:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = outcomes

    def invoke(self, messages: Sequence[Any]) -> Any:
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StubChatModel:
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.bound: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> StubRunnable:
        self.bound.append(kwargs)
        return StubRunnable(self.outcomes)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> StubRunnable:
        self.bound.append(kwargs)
        return StubRunnable(self.outcomes)


def raw(input_tokens: int = 10, output_tokens: int = 5, stop: str = "end_turn") -> AIMessage:
    return AIMessage(
        content="",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        response_metadata={"stop_reason": stop},
    )


def parsed(text: str) -> dict[str, Any]:
    return {"parsed": Answer(text=text), "raw": raw(), "parsing_error": None}


def gateway(*models: StubChatModel, parse_attempts: int = 2) -> AnthropicLLMGateway:
    slots = [ModelSlot(name=f"model-{index}", chat_model=m) for index, m in enumerate(models)]
    return AnthropicLLMGateway(slots, parse_attempts=parse_attempts)


def overloaded() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(message="connection reset", request=REQUEST)


def test_returns_parsed_output_with_usage() -> None:
    primary = StubChatModel(parsed("hi"))

    result = gateway(primary).generate(Answer, MESSAGES, task="test")

    assert result.value == Answer(text="hi")
    assert result.model == "model-0"
    assert result.usage.input_tokens == 10
    assert primary.bound[0] == {"method": "json_schema", "include_raw": True}


def test_malformed_output_is_retried_on_the_same_model() -> None:
    primary = StubChatModel(OutputParserException("bad json"), parsed("fixed"))

    result = gateway(primary).generate(Answer, MESSAGES, task="test")

    assert result.value.text == "fixed"
    assert result.attempts == 2
    assert "bad json" in result.errors[0]


def test_api_failure_falls_back_to_the_next_model() -> None:
    primary = StubChatModel(overloaded())
    fallback = StubChatModel(parsed("from fallback"))

    result = gateway(primary, fallback).generate(Answer, MESSAGES, task="test")

    assert result.model == "model-1"
    assert result.value.text == "from fallback"


def test_refusals_are_treated_as_unusable_output() -> None:
    refusal = {"parsed": None, "raw": raw(stop="refusal"), "parsing_error": None}
    primary = StubChatModel(refusal, refusal)
    fallback = StubChatModel(parsed("ok"))

    result = gateway(primary, fallback).generate(Answer, MESSAGES, task="test")

    assert result.model == "model-1"
    assert any("stop_reason=refusal" in error for error in result.errors)


def test_exhausting_every_model_raises_a_generation_error() -> None:
    with pytest.raises(LLMGenerationError, match="failed after 2 attempts"):
        gateway(StubChatModel(overloaded()), StubChatModel(overloaded())).generate(
            Answer, MESSAGES, task="test"
        )


def test_authentication_errors_are_fatal() -> None:
    error = anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx.Response(401, request=REQUEST), body=None
    )
    fallback = StubChatModel(parsed("never used"))

    with pytest.raises(LLMAuthenticationError):
        gateway(StubChatModel(error), fallback).generate(Answer, MESSAGES, task="test")
    assert fallback.outcomes


def test_tool_calls_use_auto_choice_and_fall_back() -> None:
    reply = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_jobs", "args": {"query": "x"}, "id": "1", "type": "tool_call"}
        ],
    )
    primary = StubChatModel(overloaded())
    fallback = StubChatModel(reply)

    result = gateway(primary, fallback).call_tools(MESSAGES, [], task="search")

    assert result.message.tool_calls[0]["name"] == "search_jobs"
    assert result.model == "model-1"
    assert fallback.bound[0] == {"tool_choice": "auto"}


def test_gateway_requires_at_least_one_model() -> None:
    with pytest.raises(ValueError):
        AnthropicLLMGateway([], parse_attempts=1)
