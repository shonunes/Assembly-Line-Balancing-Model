"""Iterated local search with a time budget.

`ils` follows the course-provided `salbp.hm_solvers.ils` step by
step: first improvement from the start; then, repeatedly, a kick of int(1 +
kick) random moves, first improvement, and simple acceptance (keep the result
if it is not worse than the best, else go back to the best).

Changes from the course version:
- a time budget in seconds instead of a number of iterations, to compare with
  the other budgeted solvers (sa, sa_sub, rls); checked once per iteration, so
  the last iteration may run past it;
- the kick size is capped at `max_kick` (e.g. the number of tasks: a kick of
  that many random moves is already a restart). Otherwise it grows without
  bound whenever results tie: with no move to kick with, the solution never
  changes, every result is accepted and int(1 + kick) overflows;
- the kick moves come from `perturbation` (default: the local neighbourhood,
  as in the course version); a neighbourhood with no move ends the kick early
  instead of failing;
"""

from __future__ import annotations

from time import perf_counter
from typing import Protocol, TypeVar

from roar_net_api.algorithms import first_improvement
from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsCopySolution,
    SupportsLocalNeighbourhood,
    SupportsObjectiveValue,
    SupportsObjectiveValueIncrement,
    SupportsRandomMove,
    SupportsRandomMovesWithoutReplacement,
)


class _Solution(SupportsCopySolution, SupportsObjectiveValue, Protocol): ...


_TSolution = TypeVar("_TSolution", bound=_Solution)


class _Move(
    SupportsApplyMove[_TSolution],
    SupportsObjectiveValueIncrement[_TSolution],
    Protocol[_TSolution],
): ...


class _Neighbourhood(
    SupportsRandomMove[_TSolution, _Move[_TSolution]],
    SupportsRandomMovesWithoutReplacement[_TSolution, _Move[_TSolution]],
    Protocol[_TSolution],
): ...


class _Problem(
    SupportsLocalNeighbourhood[_Neighbourhood[_TSolution]], Protocol[_TSolution]
): ...


def ils(
    problem: _Problem[_TSolution],
    solution: _TSolution,
    budget: float,
    max_kick: int,
    alpha: float = 1.2,
    rule: int = 5,
    perturbation: SupportsRandomMove[_TSolution, SupportsApplyMove[_TSolution]]
    | None = None,
) -> _TSolution:
    start = perf_counter()
    p_rule = problem.local_neighbourhood() if perturbation is None else perturbation
    solution = first_improvement(problem, solution)
    best_obj = solution.objective_value()
    assert best_obj is not None
    best_sol = solution.copy_solution()
    beta = alpha ** (-1 / (rule - 1))
    kick = 0.5
    while perf_counter() - start < budget:
        # Perturbation step
        for _ in range(int(1 + kick)):
            move = p_rule.random_move(solution)
            if move is None:
                break
            solution = move.apply_move(solution)
        # Improvement step
        solution = first_improvement(problem, solution)
        # Acceptance step (simple)
        obj_value = solution.objective_value()
        assert obj_value is not None
        if obj_value <= best_obj:
            best_obj = obj_value
            best_sol = solution.copy_solution()
            kick = min(kick * alpha, max_kick)
        else:
            solution = best_sol.copy_solution()
            kick *= beta
    return best_sol
