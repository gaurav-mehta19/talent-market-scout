from enum import StrEnum


class Node(StrEnum):
    LOAD_PREFERENCES = "load_preferences"
    ASSESS_REQUEST = "assess_request"
    ASK_CLARIFICATION = "ask_clarification"
    PLAN_SEARCH = "plan_search"
    REVIEW_PLAN = "review_plan"
    SEARCH_AGENT = "search_agent"
    EXECUTE_SEARCHES = "execute_searches"
    COLLECT_POSTINGS = "collect_postings"
    BROADEN_SEARCH = "broaden_search"
    PREPARE_ANALYSIS = "prepare_analysis"
    ANALYSE_BATCH = "analyse_batch"
    AGGREGATE_MARKET = "aggregate_market"
    WRITE_BRIEF = "write_brief"
    REMEMBER_PREFERENCES = "remember_preferences"


class SearchMode(StrEnum):
    AGENT = "agent"
    PLANNED = "planned"


class HaltReason(StrEnum):
    UNSUPPORTED_MARKET = "unsupported_market"
    JOB_SOURCE_AUTH = "job_source_auth"
