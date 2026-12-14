# SPDX-FileCopyrightText: © 2025 Authors of the roar-net-api-py project <https://github.com/roar-net/roar-net-api-py/blob/main/AUTHORS>
#
# SPDX-License-Identifier: Apache-2.0
"""Simulated annealing that chooses among sub-neighbourhoods (API extension).

`sa_sub` is the `roar_net_api.algorithms.sa` (roar-net-api 0.1.1) with
one change: moves are proposed from the sub-neighbourhoods of the local
neighbourhood (`SupportsSubNeighbourhoods`), not from its own random stream.
Every proposal first picks a sub-neighbourhood with equal probability among
those that still have moves at the current solution, then takes that one's
next move (its stream is uniform over its own moves). So each kind of move
gets the same share of proposals however many moves it has: with model C,
half shifts and half swaps, where the joint stream gives mostly swaps.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator
from logging import getLogger
from time import perf_counter
from typing import Protocol, TypeVar

from roar_net_api.algorithms.sa import ExponentialAcceptance, LinearDecay
from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsCopySolution,
    SupportsLocalNeighbourhood,
    SupportsObjectiveValue,
    SupportsObjectiveValueIncrement,
    SupportsRandomMovesWithoutReplacement,
)

from salbp.algorithms.neighbourhoods import SupportsSubNeighbourhoods

log = getLogger(__name__)


class _Solution(SupportsCopySolution, SupportsObjectiveValue, Protocol): ...


_TSolution = TypeVar("_TSolution", bound=_Solution)


class _Move(
    SupportsApplyMove[_TSolution],
    SupportsObjectiveValueIncrement[_TSolution],
    Protocol[_TSolution],
): ...


class _SubNeighbourhood(
    SupportsRandomMovesWithoutReplacement[_TSolution, _Move[_TSolution]],
    Protocol[_TSolution],
): ...


class _Neighbourhood(
    SupportsSubNeighbourhoods[Iterable[_SubNeighbourhood[_TSolution]]],
    Protocol[_TSolution],
): ...


class _Problem(
    SupportsLocalNeighbourhood[_Neighbourhood[_TSolution]], Protocol[_TSolution]
): ...


def _proposals(
    parts: tuple[_SubNeighbourhood[_TSolution], ...], solution: _TSolution
) -> Iterator[_Move[_TSolution]]:
    """Moves at `solution`, each from a uniformly random sub-neighbourhood among
    those not exhausted; no move twice."""
    streams = [iter(part.random_moves_without_replacement(solution)) for part in parts]
    while streams:
        i = random.randrange(len(streams))
        move = next(streams[i], None)
        if move is None:
            del streams[i]
        else:
            yield move


def sa_sub(
    problem: _Problem[_TSolution],
    solution: _TSolution,
    budget: float,
    init_temp: float,
    temperature: Callable[[float], float] | None = None,
    acceptance: Callable[[float, float], float] | None = None,
) -> _TSolution:
    if temperature is None:
        temperature = LinearDecay(init_temp)

    if acceptance is None:
        acceptance = ExponentialAcceptance()

    start = perf_counter()
    parts = tuple(problem.local_neighbourhood().sub_neighbourhoods())
    best = solution.copy_solution()
    bestobj = best.objective_value()
    while perf_counter() - start < budget:
        for move in _proposals(parts, solution):
            t = temperature(1 - (perf_counter() - start) / budget)
            if t <= 0:
                break
            incr = move.objective_value_increment(solution)
            assert incr is not None

            if acceptance(incr, t) >= random.random():
                solution = move.apply_move(solution)
                obj = solution.objective_value()
                assert obj is not None

                if bestobj is None or obj < bestobj:
                    log.info(f"Best solution: {obj}")
                    best = solution.copy_solution()
                    bestobj = obj
                break
    return best
