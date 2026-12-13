from collections.abc import Iterable

from talent_scout.domain.models import JobPosting
from talent_scout.domain.services.text import normalize_key


def posting_fingerprint(posting: JobPosting) -> str:
    return "|".join(
        (
            normalize_key(posting.title),
            normalize_key(posting.company),
            normalize_key(posting.location),
        )
    )


def deduplicate_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    seen_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    unique: list[JobPosting] = []
    for posting in postings:
        fingerprint = posting_fingerprint(posting)
        if posting.posting_id in seen_ids or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(posting.posting_id)
        seen_fingerprints.add(fingerprint)
        unique.append(posting)
    return unique
