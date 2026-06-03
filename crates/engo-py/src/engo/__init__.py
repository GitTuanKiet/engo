"""Python API for engo."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ._engo import EngoEngine, __version__

Engo = EngoEngine

def eq(field: str, value: Any) -> dict[str, Any]:
    """Build an equality filter."""
    return {"eq": {"field": field, "value": value}}


def one_of(field: str, values: Iterable[Any]) -> dict[str, Any]:
    """Build an inclusion filter."""
    return {"in": {"field": field, "values": list(values)}}


def range_filter(
    field: str,
    *,
    gte: Any | None = None,
    lte: Any | None = None,
) -> dict[str, Any]:
    """Build an inclusive range filter."""
    payload: dict[str, Any] = {"field": field}
    if gte is not None:
        payload["gte"] = gte
    if lte is not None:
        payload["lte"] = lte
    return {"range": payload}


def all_of(*filters: dict[str, Any] | Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build an AND filter."""
    return {"and": _flatten_filters(filters)}


def any_of(*filters: dict[str, Any] | Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Build an OR filter."""
    return {"or": _flatten_filters(filters)}


def not_(filter_expr: dict[str, Any]) -> dict[str, Any]:
    """Build a NOT filter."""
    return {"not": filter_expr}


def _flatten_filters(
    filters: tuple[dict[str, Any] | Iterable[dict[str, Any]], ...],
) -> list[dict[str, Any]]:
    if len(filters) == 1 and not isinstance(filters[0], dict):
        return list(filters[0])
    return list(filters)


__all__ = [
    "Engo",
    "EngoEngine"
    "__version__",
    "all_of",
    "any_of",
    "eq",
    "not_",
    "one_of",
    "range_filter",
]
