"""Feasibility checker for SALBP-1 solutions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class InstanceData(Protocol):
    """The instance data every model's problem class provides."""

    @property
    def n(self) -> int: ...
    @property
    def cycle(self) -> int: ...
    @property
    def times(self) -> Sequence[int]: ...
    @property
    def succ(self) -> Sequence[Sequence[int]]: ...


def feasibility_errors(
    problem: InstanceData, stations: Sequence[Sequence[int]]
) -> list[str]:
    """Return a list of violated constraints (empty if the solution is feasible)."""
    errors: list[str] = []
    station_of: dict[int, int] = {}
    for k, tasks in enumerate(stations):
        for j in tasks:
            if not 0 <= j < problem.n:
                errors.append(f"station {k}: unknown task {j}")
            elif j in station_of:
                errors.append(
                    f"task {j} assigned twice (stations {station_of[j]} and {k})"
                )
            else:
                station_of[j] = k
        load = sum(problem.times[j] for j in tasks if 0 <= j < problem.n)
        if load > problem.cycle:
            errors.append(f"station {k}: load {load} exceeds cycle {problem.cycle}")

    missing = [j for j in range(problem.n) if j not in station_of]
    if missing:
        errors.append(f"unassigned tasks: {missing}")

    for i, succs in enumerate(problem.succ):
        for j in succs:
            if i in station_of and j in station_of and station_of[i] > station_of[j]:
                errors.append(
                    f"precedence ({i},{j}) violated: "
                    f"station {station_of[i]} > station {station_of[j]}"
                )
    return errors
