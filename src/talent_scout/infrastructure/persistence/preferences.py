import logging

from langgraph.store.base import BaseStore
from pydantic import ValidationError

from talent_scout.domain.models import UserPreferences

logger = logging.getLogger(__name__)

_PREFERENCES_KEY = "preferences"


class PreferenceRepository:
    def __init__(self, store: BaseStore | None) -> None:
        self._store = store

    @staticmethod
    def _namespace(user_id: str) -> tuple[str, ...]:
        return ("users", user_id)

    def load(self, user_id: str) -> UserPreferences:
        if self._store is None:
            return UserPreferences()
        item = self._store.get(self._namespace(user_id), _PREFERENCES_KEY)
        if item is None:
            return UserPreferences()
        try:
            return UserPreferences.model_validate(item.value)
        except ValidationError:
            logger.warning("Ignoring malformed preferences for user %s", user_id)
            return UserPreferences()

    def save(self, user_id: str, preferences: UserPreferences) -> None:
        if self._store is None:
            return
        self._store.put(
            self._namespace(user_id),
            _PREFERENCES_KEY,
            preferences.model_dump(mode="json", exclude_none=True),
        )
