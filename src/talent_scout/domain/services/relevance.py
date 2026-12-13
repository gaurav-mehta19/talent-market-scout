from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from talent_scout.domain.models import JobPosting
from talent_scout.domain.services.text import core_title_tokens


class TitleRelevanceMatcher:
    def __init__(self, target_titles: Sequence[str]) -> None:
        self._targets = [tokens for tokens in map(core_title_tokens, target_titles) if tokens]

    def is_relevant(self, posting: JobPosting) -> bool:
        if not self._targets:
            return True
        posting_tokens = core_title_tokens(posting.title)
        return any(target <= posting_tokens for target in self._targets)

    def filter(self, postings: Iterable[JobPosting]) -> list[JobPosting]:
        return [posting for posting in postings if self.is_relevant(posting)]

    def prioritise(self, postings: Sequence[JobPosting], limit: int) -> list[JobPosting]:
        oldest = datetime.min.replace(tzinfo=UTC)
        ranked = sorted(
            postings,
            key=lambda posting: (self.is_relevant(posting), posting.created_at or oldest),
            reverse=True,
        )
        return ranked[:limit]
