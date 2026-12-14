"""Greedy construction and iterated greedy that stop at a zero increment.

Both read the moves of a construction neighbourhood and apply the one with the
smallest lower-bound increment, the first one read on ties. They stop reading
as soon as a move has a zero increment, since none can beat it. This is the
only difference from the solvers they replace:

- the shipped `roar_net_api.algorithms.greedy_construction` stops only when a
  zero increment improves on the best so far, so a zero-increment *first*
  move makes it read every remaining move;
- the course-provided `iterated_greedy` (C. M. Fonseca) breaks ties at
  random, so it always reads every move.

With model B, reading every move means enumerating every maximal load of a
station: millions on some Scholl (1993) instances (BARTHOLD), against a few
when the scan stops at the first zero-idle load. The greedy picks the same
move as the shipped one, so it is still Hoffmann's heuristic on model B. The
iterated greedy has no random tie-breaking: its variety comes from the random
destruction only.
"""

from __future__ import annotations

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
    neigh: _Construction[_TSolution], solution: _TSolution
) -> tuple[_TSolution, int]:
    """Apply greedy moves until there are none; return the solution and steps."""
    steps = 0
    while True:
        best_move: _Move[_TSolution] | None = None
        best_incr: float = 0.0
        for move in neigh.moves(solution):
            incr = move.lower_bound_increment(solution)
            if incr is not None and (best_move is None or incr < best_incr):
                best_move, best_incr = move, incr
                if incr == 0:
                    break
        if best_move is None:
            return solution, steps
        solution = best_move.apply_move(solution)
        steps += 1


def greedy_construction(problem: _Problem[_TSolution]) -> _TSolution:
    """Greedy construction from the empty solution."""
    solution, _ = _greedy_steps(
        problem.construction_neighbourhood(), problem.empty_solution()
    )
    return solution


def iterated_greedy(
    problem: _RuinProblem[_TCopySolution], n: int, frac: float = 0.5
) -> _TCopySolution:
    """Iterated greedy as in the course-provided solver: `n` iterations of
    random destruction (`frac` of the construction steps) and greedy
    reconstruction, keeping a solution unless it is worse than the best."""
    construction = problem.construction_neighbourhood()
    destruction = problem.destruction_neighbourhood()
    solution, size = _greedy_steps(construction, problem.empty_solution())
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
        solution, rebuilt = _greedy_steps(construction, solution)
        size += rebuilt - steps
        value = solution.objective_value()
        assert value is not None
        if value < best_value:
            best, best_value = solution.copy_solution(), value
        elif value > best_value:
            solution = best.copy_solution()
    return best
