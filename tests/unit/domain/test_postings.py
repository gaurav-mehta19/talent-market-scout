import pytest

from talent_scout.domain.services.batching import chunk
from talent_scout.domain.services.dedupe import deduplicate_postings
from talent_scout.domain.services.relevance import TitleRelevanceMatcher
from tests.fakes import make_posting


def test_duplicates_are_removed_by_id_and_by_title_company_location() -> None:
    postings = [
        make_posting("a:1", "Data Analyst", company="Acme", location="Pune"),
        make_posting("a:1", "Data Analyst", company="Other", location="Pune"),
        make_posting("b:9", " data  analyst ", company="ACME", location="pune"),
        make_posting("c:3", "Data Analyst", company="Acme", location="Mumbai"),
    ]

    unique = deduplicate_postings(postings)

    assert [posting.posting_id for posting in unique] == ["a:1", "c:3"]


def test_title_relevance_requires_all_core_tokens_of_a_target() -> None:
    matcher = TitleRelevanceMatcher(["Data Analyst", "BI Analyst"])

    assert matcher.is_relevant(make_posting("1", "Senior Data Analyst (SQL)"))
    assert matcher.is_relevant(make_posting("2", "BI Analyst - Retail"))
    assert not matcher.is_relevant(make_posting("3", "Data Engineer"))
    assert not matcher.is_relevant(make_posting("4", "Financial Analyst"))


def test_matcher_without_targets_accepts_everything() -> None:
    assert TitleRelevanceMatcher([]).is_relevant(make_posting("1", "Anything"))


def test_prioritise_puts_relevant_and_recent_postings_first() -> None:
    matcher = TitleRelevanceMatcher(["Data Analyst"])
    postings = [
        make_posting("old", "Data Analyst", age_days=20),
        make_posting("other", "Chef", age_days=0),
        make_posting("new", "Data Analyst", age_days=1),
    ]

    ranked = matcher.prioritise(postings, limit=2)

    assert [posting.posting_id for posting in ranked] == ["new", "old"]


def test_chunk_splits_into_fixed_size_batches() -> None:
    assert chunk(list(range(7)), 3) == [[0, 1, 2], [3, 4, 5], [6]]
    assert chunk([], 3) == []
    with pytest.raises(ValueError):
        chunk([1], 0)
