"""Model A: task-by-task, station-oriented construction.

A partial solution is a sequence of stations; the last one is open. A move
either appends a ready task to the open station or opens a new station, which
closes the previous one. A new station is opened only when no candidate task
fits in the open one (Scholl & Voss 1996; Otto & Otto 2014).

Closing a station fixes its idle time, so the lower bound

    lb = (sum of task times + idle time of the closed stations) / cycle

rises by the closed station's idle time / cycle when a station is opened, and
does not change when a task is appended. It is valid because m * cycle = sum
of task times + total idle time.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self, TextIO

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsConstructionNeighbourhood,
    SupportsCopySolution,
    SupportsEmptySolution,
    SupportsHeuristicSolution,
    SupportsLowerBound,
    SupportsLowerBoundIncrement,
    SupportsMoves,
    SupportsObjectiveValue,
)

from salbp import rules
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

        # station_loads[i] is the list of tasks of station i (the last is open)
        self.station_loads = station_loads

        # Number of unassigned direct predecessors of each task
        self.remaining_preds = remaining_preds

        # Idle time left in each station
        self.remaining_times = remaining_times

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
            self.remaining_times.copy(),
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


class AppendMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    def __init__(self, task: int) -> None:
        # Task appended to the open station, or OPEN_STATION
        self.task = task

    def __str__(self) -> str:
        if self.task == OPEN_STATION:
            return "Open new station"
        return f"Append task {self.task}"

    def lower_bound_increment(self, solution: Solution) -> float:
        # Opening a station closes the previous one and fixes its idle time;
        # appending a task changes nothing
        if self.task != OPEN_STATION or not solution.station_loads:
            return 0
        return solution.remaining_times[-1] / solution.problem.cycle

    def apply_move(self, solution: Solution) -> Solution:
        problem = solution.problem
        if self.task == OPEN_STATION:
            solution.lb += self.lower_bound_increment(solution)
            solution.station_loads.append([])
            solution.remaining_times.append(problem.cycle)
            return solution

        remaining = solution.remaining_preds
        # Its predecessors are all assigned
        assert remaining[self.task] == 0
        solution.station_loads[-1].append(self.task)
        solution.remaining_times[-1] -= problem.times[self.task]
        assert solution.remaining_times[-1] >= 0
        solution.ready_tasks.remove(self.task)
        for s in problem.succ[self.task]:
            remaining[s] -= 1
            assert remaining[s] >= 0
            if remaining[s] == 0:
                solution.ready_tasks.append(s)
        return solution


class AppendNeighbourhood(SupportsMoves[Solution, AppendMove]):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def moves(self, solution: Solution) -> Iterable[AppendMove]:
        """Ready tasks that fit in the open station, or else a new station.

        Only tasks with a larger index than the last one in the open station
        are appended, so each station's set of tasks is built once. This
        respects precedence because tasks are topologically numbered: a task's
        predecessors in the same station have smaller indices.
        """
        assert self.problem == solution.problem
        if not solution.ready_tasks:
            return
        if not solution.station_loads:
            yield AppendMove(OPEN_STATION)
            return
        room = solution.remaining_times[-1]
        load = solution.station_loads[-1]
        last = load[-1] if load else -1
        n_moves = 0
        for task in solution.ready_tasks:
            if task > last and self.problem.times[task] <= room:
                n_moves += 1
                yield AppendMove(task)
        if n_moves == 0:
            # No candidate fits: close the station
            yield AppendMove(OPEN_STATION)


class Problem(
    SupportsConstructionNeighbourhood[AppendNeighbourhood],
    SupportsEmptySolution[Solution],
    SupportsHeuristicSolution[Solution],
):
    def __init__(
        self,
        cycle: int,
        times: tuple[int, ...],
        succ: tuple[tuple[int, ...], ...],
        rule: str = "T*0.2+LP",
        direction: str = "best",
    ) -> None:
        self.n = len(times)
        self.cycle = cycle
        self.times = times
        self.succ = succ
        # Priority rule and direction of heuristic_solution (see salbp.rules);
        # the default is the best composite rule of Otto & Otto (2014)
        rules.check_rule(rule)
        if direction not in rules.DIRECTIONS:
            raise ValueError(f"unknown direction {direction!r}")
        self.rule = rule
        self.direction = direction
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
        remaining_preds = [0] * self.n
        for succs in self.succ:
            for j in succs:
                remaining_preds[j] += 1
        ready = [j for j in range(self.n) if remaining_preds[j] == 0]
        lb = sum(self.times) / self.cycle
        return Solution(self, [], remaining_preds, [], ready, lb)

    def heuristic_solution(self) -> Solution:
        """Complete solution of the priority rule `rule` in `direction`."""
        stations = rules.heuristic_stations(
            self.rule, self.direction, self.cycle, self.times, self.succ
        )
        solution = self.empty_solution()
        for tasks in stations:
            solution = AppendMove(OPEN_STATION).apply_move(solution)
            # Increasing index order: in-station predecessors come first
            for j in tasks:
                solution = AppendMove(j).apply_move(solution)
        assert solution.objective_value() == len(stations)
        return solution
