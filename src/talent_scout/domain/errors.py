class ScoutError(Exception):
    pass


class ConfigurationError(ScoutError):
    pass


class JobSearchError(ScoutError):
    retryable: bool = False

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class JobSearchAuthError(JobSearchError):
    pass


class JobSearchRateLimitError(JobSearchError):
    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


class JobSearchUnavailableError(JobSearchError):
    retryable = True


class JobSearchInvalidQueryError(JobSearchError):
    pass


class LLMError(ScoutError):
    pass


class LLMAuthenticationError(LLMError):
    pass


class LLMGenerationError(LLMError):
    pass


class FxRateUnavailableError(ScoutError):
    pass


class RunNotFoundError(ScoutError):
    pass
