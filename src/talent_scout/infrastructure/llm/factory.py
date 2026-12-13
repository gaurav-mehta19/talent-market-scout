from langchain_anthropic import ChatAnthropic

from talent_scout.config.settings import ReasoningEffort, Settings
from talent_scout.domain.errors import ConfigurationError
from talent_scout.infrastructure.llm.anthropic_gateway import AnthropicLLMGateway, ModelSlot

SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_chat_model(
    settings: Settings, model: str, effort: ReasoningEffort, *, server_side_fallback: bool
) -> ChatAnthropic:
    if settings.anthropic_api_key is None:
        raise ConfigurationError("ANTHROPIC_API_KEY is not set; copy .env.example to .env")
    options: dict[str, object] = {}
    if server_side_fallback:
        options["betas"] = [SERVER_SIDE_FALLBACK_BETA]
        options["model_kwargs"] = {"fallbacks": "default"}
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.llm_max_output_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_sdk_retries,
        reasoning_effort=effort,
        **options,
    )


def build_gateway(settings: Settings, effort: ReasoningEffort) -> AnthropicLLMGateway:
    slots = [
        ModelSlot(
            name=settings.primary_model,
            chat_model=build_chat_model(
                settings,
                settings.primary_model,
                effort,
                server_side_fallback=settings.server_side_fallbacks,
            ),
        )
    ]
    if settings.fallback_model and settings.fallback_model != settings.primary_model:
        slots.append(
            ModelSlot(
                name=settings.fallback_model,
                chat_model=build_chat_model(
                    settings, settings.fallback_model, effort, server_side_fallback=False
                ),
            )
        )
    return AnthropicLLMGateway(slots, parse_attempts=settings.llm_parse_attempts)
