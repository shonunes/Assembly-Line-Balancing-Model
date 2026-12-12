"""Model A: task-by-task, station-oriented construction.

A partial solution is a sequence of stations; the last one is open. A move
either appends a ready task to the open station or opens a new station. The
lower bound is the idle-time bound (sum of task times + idle time of closed
stations) / cycle time.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self, TextIO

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

from salbp.instance import Instance

# Task value of the move that opens a new station
OPEN_STATION = -1


class Solution(SupportsCopySolution, SupportsLowerBound, SupportsObjectiveValue):
    def __init__(
        self,
        problem: Problem,
        station_loads: list[list[int]],
        remaining_preds: list[int],
        remaining_times: list[int],
        ready_tasks: list[int],
        lb: float,
    ) -> None:
        self.problem = problem

        # station_loads[i] is the list of tasks assigned to station i
        self.station_loads = station_loads

        # Number of remaining predecessors for each task
        self.remaining_preds = remaining_preds

        # Amount of cycle time available in each station
        self.remaining_times = remaining_times

        # Tasks that are ready to be in a station (for constructive search)
        # Task i must have remaining_preds[i] = 0 and to be ready
        self.ready_tasks = ready_tasks

        self.lb = lb

    def __str__(self) -> str:
        return f"Station loads: {self.station_loads}"

    def copy_solution(self) -> Self:
        return self.__class__(
            self.problem,
            [list(tasks) for tasks in self.station_loads],
            list(self.remaining_preds),
            list(self.remaining_times),
            list(self.ready_tasks),
            self.lb,
        )

    def objective_value(self) -> int | None:
        # Partial solution: not all tasks were assigned to a station
        if self.ready_tasks:
            return None
        return len(self.station_loads)

    def lower_bound(self) -> float:
        return self.lb


class AppendMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    def __init__(self, task: int) -> None:
        self.task = task
        self.inc: float | None = None

    def __str__(self) -> str:
        if self.task == OPEN_STATION:
            return "Add new station"
        return f"Append task {self.task}"

    def apply_move(self, solution: Solution) -> Solution:
        problem = solution.problem
        if self.task == OPEN_STATION:
            # Update lower bound
            solution.lb += self.lower_bound_increment(solution)

            # Update solution
            solution.station_loads.append([])
            solution.remaining_times.append(problem.cycle)
            return solution

        # Update solution (lower bound increment is 0)
        solution.station_loads[-1].append(self.task)
        solution.remaining_times[-1] -= problem.times[self.task]
        solution.ready_tasks.remove(self.task)
        for suc in problem.succ[self.task]:
            solution.remaining_preds[suc] -= 1
            assert solution.remaining_preds[suc] >= 0
            if solution.remaining_preds[suc] == 0:
                solution.ready_tasks.append(suc)
        assert solution.remaining_times[-1] >= 0
        return solution

    def lower_bound_increment(self, solution: Solution) -> float:
        if self.inc is not None:
            return self.inc

        if self.task != OPEN_STATION or len(solution.station_loads) == 0:
            return 0

        problem = solution.problem
        self.inc = solution.remaining_times[-1] / problem.cycle
        return self.inc


class AppendNeighbourhood(SupportsMoves[Solution, AppendMove]):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[AppendMove]:
        assert self.problem == solution.problem
        if not solution.ready_tasks:
            return

        if len(solution.station_loads) == 0:
            yield AppendMove(OPEN_STATION)
            return

        assert solution.remaining_times
        station_time = solution.remaining_times[-1]
        station_loads = solution.station_loads[-1]
        last_task = -1 if len(station_loads) == 0 else station_loads[-1]
        n_moves = 0
        for task in solution.ready_tasks:
            if task >= last_task and self.problem.times[task] <= station_time:
                n_moves += 1
                yield AppendMove(task)

        if n_moves == 0:
            yield AppendMove(OPEN_STATION)


class Problem(
    SupportsConstructionNeighbourhood[AppendNeighbourhood],
    SupportsEmptySolution[Solution],
):
    def __init__(
        self, cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
    ) -> None:
        self.n = len(times)
        self.cycle = cycle
        self.times = times
        self.succ = succ
        self.c_nbhood: AppendNeighbourhood | None = None

    def construction_neighbourhood(self) -> AppendNeighbourhood:
        if self.c_nbhood is None:
            self.c_nbhood = AppendNeighbourhood(self)
        return self.c_nbhood

    @classmethod
    def from_textio(cls, f: TextIO) -> Problem:
        """Read an `.alb` instance (see `Instance.from_textio`)."""
        instance = Instance.from_textio(f)
        return cls(instance.cycle, instance.times, instance.succ)

    def empty_solution(self) -> Solution:
        remaining_preds: list[int] = [0] * self.n
        for i in range(self.n):
            for j in self.succ[i]:
                remaining_preds[j] += 1

        ready_tasks = [i for i, n_preds in enumerate(remaining_preds) if n_preds == 0]

        lb = sum(self.times) / self.cycle

        return Solution(self, [], remaining_preds, [], ready_tasks, lb)
