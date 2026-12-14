"""Sub-neighbourhoods (API extension) introduced in `training-school`
branch that adds the operation `SupportsSubNeighbourhoods`
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, TypeVar

_TSubNeighbourhoods = TypeVar(
    "_TSubNeighbourhoods", covariant=True, bound=Iterable[object]
)


class SupportsSubNeighbourhoods(Protocol[_TSubNeighbourhoods]):
    def sub_neighbourhoods(self) -> _TSubNeighbourhoods: ...
