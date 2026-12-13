import inspect
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import ModuleType

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel

from talent_scout.config.settings import Settings
from talent_scout.domain.models import MODEL_MODULES


@dataclass
class Persistence:
    checkpointer: BaseCheckpointSaver
    store: BaseStore
    _closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for closer in self._closers:
            closer()
        self._closers.clear()


def serializable_types(modules: Iterable[ModuleType]) -> list[tuple[str, str]]:
    allowed: list[tuple[str, str]] = []
    for module in modules:
        for name, value in vars(module).items():
            if (
                inspect.isclass(value)
                and value.__module__ == module.__name__
                and issubclass(value, BaseModel | Enum)
            ):
                allowed.append((module.__name__, name))
    return allowed


def build_serializer(extra_modules: Iterable[ModuleType] = ()) -> JsonPlusSerializer:
    return JsonPlusSerializer(
        allowed_msgpack_modules=serializable_types([*MODEL_MODULES, *extra_modules])
    )


def build_persistence(settings: Settings, extra_modules: Iterable[ModuleType] = ()) -> Persistence:
    serializer = build_serializer(extra_modules)
    if settings.persistence == "memory":
        return Persistence(checkpointer=InMemorySaver(serde=serializer), store=InMemoryStore())
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_connection = sqlite3.connect(
        data_dir / "checkpoints.sqlite", check_same_thread=False
    )
    store_connection = sqlite3.connect(
        data_dir / "store.sqlite", check_same_thread=False, isolation_level=None
    )
    store = SqliteStore(store_connection)
    store.setup()
    return Persistence(
        checkpointer=SqliteSaver(checkpoint_connection, serde=serializer),
        store=store,
        _closers=[checkpoint_connection.close, store_connection.close],
    )
