from typing import Protocol

from talent_scout.domain.models import SearchPage, SearchQuery


class JobSearchGateway(Protocol):
    @property
    def source_name(self) -> str: ...

    def search(self, query: SearchQuery) -> SearchPage: ...
