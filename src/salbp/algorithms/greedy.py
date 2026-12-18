"""Greedy construction and iterated greedy that stop at a zero increment."""

from __future__ import annotations

import random
from typing import Protocol, TypeVar

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsConstructionNeighbourhood,
    SupportsCopySolution,
    SupportsDestructionNeighbourhood,
    SupportsEmptySolution,
    SupportsLowerBoundIncrement,
    SupportsMoves,
    SupportsObjectiveValue,
    SupportsRandomMove,
)

_TSolution = TypeVar("_TSolution")


class _Solution(SupportsCopySolution, SupportsObjectiveValue, Protocol): ...


_TCopySolution = TypeVar("_TCopySolution", bound=_Solution)


class _Move(
    SupportsApplyMove[_TSolution], SupportsLowerBoundIncrement[_TSolution], Protocol
): ...


class _Construction(SupportsMoves[_TSolution, _Move[_TSolution]], Protocol): ...


class _Problem(
    SupportsEmptySolution[_TSolution],
    SupportsConstructionNeighbourhood[_Construction[_TSolution]],
    Protocol,
): ...


class _Destruction(
    SupportsRandomMove[_TSolution, SupportsApplyMove[_TSolution]], Protocol
): ...


class _RuinProblem(
    _Problem[_TSolution],
    SupportsDestructionNeighbourhood[_Destruction[_TSolution]],
    Protocol,
): ...


def _greedy_steps(
    neigh: _Construction[_TSolution], solution: _TSolution, random_ties: bool
) -> tuple[_TSolution, int]:
    """Apply greedy moves until there are none; return the solution and steps.
    Ties go to the first move read, or to a uniformly random one of the tied
    moves read (reservoir sampling) if `random_ties`."""
    steps = 0
    while True:
        best_move: _Move[_TSolution] | None = None
        best_incr: float = 0.0
        n_best = 0
        for move in neigh.moves(solution):
            incr = move.lower_bound_increment(solution)
            if incr is None:
                continue
            if best_move is None or incr < best_incr:
                best_move, best_incr, n_best = move, incr, 1
                if incr == 0:
                    break
            elif random_ties and incr == best_incr:
                n_best += 1
                if random.random() < 1 / n_best:
                    best_move = move
        if best_move is None:
            return solution, steps
        solution = best_move.apply_move(solution)
        steps += 1


def greedy_construction(problem: _Problem[_TSolution]) -> _TSolution:
    """Greedy construction from the empty solution."""
    solution, _ = _greedy_steps(
        problem.construction_neighbourhood(), problem.empty_solution(), False
    )
    return solution


def iterated_greedy(
    problem: _RuinProblem[_TCopySolution], n: int, frac: float = 0.5
) -> _TCopySolution:
    """Iterated greedy as in the course-provided solver: `n` iterations of
    random destruction (`frac` of the construction steps) and greedy
    reconstruction with random tie-breaking, keeping a solution unless it is
    worse than the best. The initial solution is the deterministic greedy."""
    construction = problem.construction_neighbourhood()
    destruction = problem.destruction_neighbourhood()
    solution, size = _greedy_steps(construction, problem.empty_solution(), False)
    best = solution.copy_solution()
    best_value = solution.objective_value()
    assert best_value is not None
    for _ in range(n):
        steps = 0
        while steps < frac * size:
            ruin = destruction.random_move(solution)
            if ruin is None:
                break
            solution = ruin.apply_move(solution)
            steps += 1
        solution, rebuilt = _greedy_steps(construction, solution, True)
        size += rebuilt - steps
        value = solution.objective_value()
        assert value is not None
        if value < best_value:
            best, best_value = solution.copy_solution(), value
        elif value > best_value:
            solution = best.copy_solution()
    return best
