import re
from collections.abc import Iterable

_NUMBER_PATTERN = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _normalise(token: str) -> str:
    value = token.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def extract_numbers(text: str) -> set[str]:
    return {_normalise(match) for match in _NUMBER_PATTERN.findall(text)}


class NumberGrounding:
    def __init__(self, sources: Iterable[str]) -> None:
        allowed: set[str] = set()
        for source in sources:
            allowed |= extract_numbers(source)
        self._allowed = allowed

    def ungrounded(self, text: str) -> set[str]:
        return extract_numbers(text) - self._allowed

    def is_grounded(self, text: str) -> bool:
        return not self.ungrounded(text)
