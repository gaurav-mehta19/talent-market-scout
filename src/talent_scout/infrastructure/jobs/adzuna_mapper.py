from collections.abc import Mapping
from datetime import datetime
from typing import Any

from talent_scout.domain.models import (
    JobPosting,
    PayPeriod,
    PostedSalary,
    SalarySource,
    SearchPage,
)
from talent_scout.domain.services.text import clean_text

SOURCE_NAME = "adzuna"


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _as_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _nested_text(container: Any, key: str) -> str | None:
    if isinstance(container, Mapping):
        text = clean_text(str(container.get(key) or ""))
        return text or None
    return None


def _salary(result: Mapping[str, Any], currency: str) -> PostedSalary | None:
    minimum = _as_float(result.get("salary_min"))
    maximum = _as_float(result.get("salary_max"))
    if minimum is None and maximum is None:
        return None
    if minimum is not None and maximum is not None and minimum > maximum:
        minimum, maximum = maximum, minimum
    return PostedSalary(
        minimum=minimum,
        maximum=maximum,
        currency=currency,
        period=PayPeriod.UNKNOWN,
        is_estimate=str(result.get("salary_is_predicted", "0")) == "1",
        source=SalarySource.ADVERTISED,
    )


def map_posting(result: Mapping[str, Any], *, currency: str, query: str) -> JobPosting | None:
    raw_id = result.get("id")
    title = clean_text(str(result.get("title") or ""))
    if raw_id is None or not title:
        return None
    location = result.get("location")
    area = location.get("area") if isinstance(location, Mapping) else None
    return JobPosting(
        posting_id=f"{SOURCE_NAME}:{raw_id}",
        source=SOURCE_NAME,
        title=title,
        company=_nested_text(result.get("company"), "display_name"),
        location=_nested_text(location, "display_name"),
        location_area=[clean_text(str(part)) for part in area] if isinstance(area, list) else [],
        description=clean_text(str(result.get("description") or "")),
        created_at=_as_datetime(result.get("created")),
        url=str(result["redirect_url"]) if result.get("redirect_url") else None,
        salary=_salary(result, currency),
        contract_type=result.get("contract_type") or None,
        contract_time=result.get("contract_time") or None,
        category=_nested_text(result.get("category"), "label"),
        matched_query=query,
    )


def map_page(payload: Mapping[str, Any], *, currency: str, query: str) -> SearchPage:
    results = payload.get("results")
    postings = [
        posting
        for posting in (
            map_posting(item, currency=currency, query=query)
            for item in (results if isinstance(results, list) else [])
            if isinstance(item, Mapping)
        )
        if posting is not None
    ]
    count = payload.get("count")
    return SearchPage(
        postings=postings,
        total_available=int(count) if isinstance(count, int | float) else None,
    )
