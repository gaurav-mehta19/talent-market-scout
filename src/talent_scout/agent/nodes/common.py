from talent_scout.domain.models import ModelUsage
from talent_scout.infrastructure.llm.contracts import TokenUsage


def usage_entry(task: str, usage: TokenUsage) -> ModelUsage:
    return ModelUsage(
        task=task,
        model=usage.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )
