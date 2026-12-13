"""Model B: station-load construction (Bounded Dynamic Programming as beam search).

A partial solution is a sequence of closed stations. A move fills the next
station with one maximal load: a set of tasks that fits in the cycle time,
respects precedence, and leaves no other available task that still fits
(Bautista & Pereira 2009; Hoffmann's heuristic builds stations the same way).

Every move closes a station, so the lower bound

    lb = (sum of task times + idle time of the stations so far) / cycle

rises by the station's idle time / cycle at every step. It is valid because
m * cycle = sum of task times + total idle time, and it equals m on a complete
solution. Ranking states by total idle time is what makes Bounded DP strong
(Pape 2015); the shipped beam search with this bound reproduces it, each beam
layer holding states with the same number of stations.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Self

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsConstructionNeighbourhood,
    SupportsCopySolution,
    SupportsEmptySolution,
    SupportsLowerBound,
    SupportsLowerBoundIncrement,
    SupportsMoves,
    SupportsObjectiveValue,
)


class Solution(SupportsCopySolution, SupportsLowerBound, SupportsObjectiveValue):
    def __init__(
        self,
        problem: Problem,
        station_loads: list[list[int]],
        remaining_preds: list[int],
        ready_tasks: list[int],
        lb: float,
    ) -> None:
        self.problem = problem

        # station_loads[i] is the list of tasks of station i
        self.station_loads = station_loads

        # Number of unassigned direct predecessors of each task
        self.remaining_preds = remaining_preds

        # Unassigned tasks whose predecessors are all assigned
        self.ready_tasks = ready_tasks

        self.lb = lb

    def __str__(self) -> str:
        return f"Station loads: {self.station_loads}"

    def copy_solution(self) -> Self:
        return self.__class__(
            self.problem,
            [tasks.copy() for tasks in self.station_loads],
            self.remaining_preds.copy(),
            self.ready_tasks.copy(),
            self.lb,
        )

    def objective_value(self) -> int | None:
        # Tasks are topologically numbered, so no ready task means none is left
        if self.ready_tasks:
            return None
        return len(self.station_loads)

    def lower_bound(self) -> float:
        return self.lb


class FillMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    def __init__(self, tasks: tuple[int, ...], idle: int) -> None:
        # Tasks of the new station, in increasing index order, and its idle time
        self.tasks = tasks
        self.idle = idle

    def __str__(self) -> str:
        return f"Fill station with {list(self.tasks)} (idle {self.idle})"

    def lower_bound_increment(self, solution: Solution) -> float:
        return self.idle / solution.problem.cycle

    def apply_move(self, solution: Solution) -> Solution:
        problem = solution.problem
        remaining = solution.remaining_preds
        in_load = set(self.tasks)
        assert self.idle == problem.cycle - sum(problem.times[j] for j in self.tasks)
        assert self.idle >= 0
        unlocked: list[int] = []
        for j in self.tasks:
            # Predecessors are assigned before or earlier in this load
            assert remaining[j] == 0
            for s in problem.succ[j]:
                remaining[s] -= 1
                if remaining[s] == 0 and s not in in_load:
                    unlocked.append(s)
        solution.ready_tasks = [
            j for j in solution.ready_tasks if j not in in_load
        ] + unlocked
        solution.station_loads.append(list(self.tasks))
        solution.lb += self.lower_bound_increment(solution)
        return solution


class LoadNeighbourhood(SupportsMoves[Solution, FillMove]):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[FillMove]:
        """Every maximal load of the next station, each exactly once.

        Depth-first search that adds tasks in increasing index order, so each
        set is built once. This respects precedence because tasks are
        topologically numbered: a task's predecessors in the same station have
        smaller indices. Tasks unlocked by the load can join the same station.
        """
        assert self.problem == solution.problem
        if not solution.ready_tasks:
            return
        # Local copies: the solution is not touched while the generator runs
        remaining = solution.remaining_preds.copy()
        ready = solution.ready_tasks.copy()
        yield from self._extend(remaining, ready, [], -1, self.problem.cycle)

    def _extend(
        self,
        remaining: list[int],
        ready: list[int],
        load: list[int],
        last: int,
        room: int,
    ) -> Iterator[FillMove]:
        times, succ = self.problem.times, self.problem.succ
        fits = [j for j in ready if times[j] <= room]
        higher = sorted(j for j in fits if j > last)
        if not higher:
            if not fits:
                # Nothing else fits: the load is maximal
                yield FillMove(tuple(load), room)
            # Otherwise a smaller-index task still fits: this set is not
            # maximal, and its maximal supersets are built on other branches
            return
        for j in higher:
            ready.remove(j)
            load.append(j)
            unlocked: list[int] = []
            for s in succ[j]:
                remaining[s] -= 1
                if remaining[s] == 0:
                    ready.append(s)
                    unlocked.append(s)
            yield from self._extend(remaining, ready, load, j, room - times[j])
            for s in unlocked:
                ready.remove(s)
            for s in succ[j]:
                remaining[s] += 1
            load.pop()
            ready.append(j)


class Problem(
    SupportsConstructionNeighbourhood[LoadNeighbourhood],
    SupportsEmptySolution[Solution],
):
    def __init__(
        self, cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
    ) -> None:
        self.n = len(times)
        self.cycle = cycle
        self.times = times
        self.succ = succ
        self.c_nbhood: LoadNeighbourhood | None = None

    def construction_neighbourhood(self) -> LoadNeighbourhood:
        if self.c_nbhood is None:
            self.c_nbhood = LoadNeighbourhood(self)
        return self.c_nbhood

    def empty_solution(self) -> Solution:
        remaining_preds = [0] * self.n
        for succs in self.succ:
            for j in succs:
                remaining_preds[j] += 1
        ready = [j for j in range(self.n) if remaining_preds[j] == 0]
        return Solution(self, [], remaining_preds, ready, sum(self.times) / self.cycle)
