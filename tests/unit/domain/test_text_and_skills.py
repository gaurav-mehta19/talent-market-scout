import pytest

from talent_scout.domain.services.skills import SkillCanonicalizer, skill_key
from talent_scout.domain.services.text import (
    clean_text,
    core_title_tokens,
    normalize_key,
    slugify,
    tokenize,
)


def test_clean_text_strips_markup_entities_and_whitespace() -> None:
    assert (
        clean_text("<p>Senior&nbsp;<b>Data</b>\n Analyst &amp; BI</p>")
        == "Senior Data Analyst & BI"
    )
    assert clean_text(None) == ""


def test_core_title_tokens_ignore_seniority_and_stop_words() -> None:
    assert core_title_tokens("Senior Lead Data Analyst - Bangalore") >= {"data", "analyst"}
    assert "senior" not in core_title_tokens("Senior Data Analyst")
    assert "of" not in core_title_tokens("Head of Data")


def test_tokenize_and_keys_are_case_and_punctuation_insensitive() -> None:
    assert tokenize("C++ / C# Developer") == ["c++", "c#", "developer"]
    assert normalize_key("  ACME Ltd. ") == normalize_key("acme ltd")
    assert slugify("Data Analyst, Bangalore!") == "data-analyst-bangalore"


@pytest.mark.parametrize(
    ("variants", "canonical"),
    [
        (["Postgres", "PostgreSQL", "postgresql", "psql"], "PostgreSQL"),
        (["PowerBI", "Power BI", "Microsoft Power BI"], "Power BI"),
        (["JS", "Javascript", "ECMAScript"], "JavaScript"),
        (["k8s", "Kubernetes"], "Kubernetes"),
        (["Data Visualisation", "data visualization", "DataViz"], "Data Visualization"),
    ],
)
def test_skill_variants_merge_into_one_canonical_name(variants: list[str], canonical: str) -> None:
    canonicalizer = SkillCanonicalizer()

    assert {canonicalizer.canonical(name) for name in variants} == {canonical}


def test_unknown_skills_keep_the_first_spelling_seen() -> None:
    canonicalizer = SkillCanonicalizer()

    assert canonicalizer.canonical("Financial Modelling") == "Financial Modelling"
    assert canonicalizer.canonical("financial modeling") == "Financial Modelling"


def test_canonical_set_deduplicates_within_a_posting() -> None:
    canonicalizer = SkillCanonicalizer()

    skills = canonicalizer.canonical_set(["SQL", "sql", "Postgres", "PostgreSQL", "", "  "])

    assert skills == ["SQL", "PostgreSQL"]


def test_noise_is_rejected() -> None:
    canonicalizer = SkillCanonicalizer()

    assert canonicalizer.canonical("---") is None
    assert canonicalizer.canonical("x" * 61) is None


def test_skill_key_normalises_british_spelling() -> None:
    assert skill_key("Analyse data") == skill_key("analyze data")
