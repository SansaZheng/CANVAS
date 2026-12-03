"""Tiny name -> factory registry, shared by datasets / models / baselines.

Kept deliberately dependency-free so that `import canvasad.registry` works on a
machine without torch (the data + metric code paths are torch-free by design).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List


class Registry:
    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: Dict[str, Callable[..., Any]] = {}

    def register(self, key: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            if key in self._entries:
                raise KeyError("{} already registered in {}".format(key, self.name))
            self._entries[key] = fn
            return fn

        return _wrap

    def build(self, key: str, *args: Any, **kwargs: Any) -> Any:
        if key not in self._entries:
            raise KeyError(
                "unknown {} '{}'. available: {}".format(self.name, key, sorted(self._entries))
            )
        return self._entries[key](*args, **kwargs)

    def get(self, key: str) -> Callable[..., Any]:
        return self._entries[key]

    def keys(self) -> List[str]:
        return sorted(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._entries))

    def __len__(self) -> int:
        return len(self._entries)


DATASETS = Registry("dataset")
RENDERERS = Registry("renderer")
MODELS = Registry("model")
BASELINES = Registry("baseline")
