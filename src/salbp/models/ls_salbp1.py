"""Model C: local search on complete SALBP-1 solutions with shift and swap moves.

A solution assigns every task to a station; stations are numbered 0..m-1 and
none is empty. Based on Scholl & Voss 1996, Pape 2015:

- shift: move one task to another station within its precedence range;
- swap: exchange two tasks of different stations that are not directly related.

The number of stations m is a plateau (it only drops when a station becomes
empty), so the objective is a surrogate that keeps m first and then rewards
uneven, well-filled stations, in the spirit of Falkenauer's grouping fitness:

    f = m * K - sum_k load_k**2,   K = cycle * sum(times) + 1.

Since sum_k load_k**2 <= cycle * sum(times) < K, f orders solutions by m first.
It is an integer, so increments are exact and improving searches cannot cycle on
rounding errors.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from itertools import accumulate
from typing import Self, TextIO

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsCopySolution,
    SupportsHeuristicSolution,
    SupportsLocalNeighbourhood,
    SupportsMoves,
    SupportsObjectiveValue,
    SupportsObjectiveValueIncrement,
    SupportsRandomMovesWithoutReplacement,
    SupportsRandomSolution,
)

from salbp import rules
from salbp.instance import Instance
from salbp.rswor import sparse_fisher_yates_iter


class Solution(SupportsCopySolution, SupportsObjectiveValue):
    def __init__(
        self,
        problem: Problem,
        station_of: list[int],
        loads: list[int],
        counts: list[int],
        sum_sq: int,
    ) -> None:
        self.problem = problem

        # station_of[j] is the station of task j
        self.station_of = station_of

        # Total task time and number of tasks of each station. Tasks may take
        # zero time, so emptiness is detected with counts, not loads.
        self.loads = loads
        self.counts = counts

        # Sum of the squared station loads
        self.sum_sq = sum_sq

    def __str__(self) -> str:
        return f"Station loads: {self.stations()}"

    def stations(self) -> list[list[int]]:
        stations: list[list[int]] = [[] for _ in self.loads]
        for j, k in enumerate(self.station_of):
            stations[k].append(j)
        return stations

    def copy_solution(self) -> Self:
        return self.__class__(
            self.problem,
            self.station_of.copy(),
            self.loads.copy(),
            self.counts.copy(),
            self.sum_sq,
        )

    def objective_value(self) -> int:
        return len(self.loads) * self.problem.K - self.sum_sq

    def station_range(self, task: int) -> tuple[int, int]:
        """Stations where `task` can go without breaking precedence."""
        station_of = self.station_of
        lo = 0
        for p in self.problem.pred[task]:
            if station_of[p] > lo:
                lo = station_of[p]
        hi = len(self.loads) - 1
        for s in self.problem.succ[task]:
            if station_of[s] < hi:
                hi = station_of[s]
        return lo, hi


class ShiftMove(SupportsApplyMove[Solution], SupportsObjectiveValueIncrement[Solution]):
    def __init__(self, task: int, station: int) -> None:
        self.task = task
        self.station = station

    def __str__(self) -> str:
        return f"Shift task {self.task} to station {self.station}"

    def objective_value_increment(self, solution: Solution) -> int:
        t = solution.problem.times[self.task]
        a = solution.station_of[self.task]
        la, lb = solution.loads[a], solution.loads[self.station]
        incr = la * la + lb * lb - (la - t) * (la - t) - (lb + t) * (lb + t)
        if solution.counts[a] == 1:
            incr -= solution.problem.K  # station a empties: one station less
        return incr

    def apply_move(self, solution: Solution) -> Solution:
        j, b = self.task, self.station
        t = solution.problem.times[j]
        station_of, loads = solution.station_of, solution.loads
        a = station_of[j]
        assert a != b and loads[b] + t <= solution.problem.cycle
        solution.sum_sq += (
            (loads[a] - t) ** 2 + (loads[b] + t) ** 2 - loads[a] ** 2 - loads[b] ** 2
        )
        loads[a] -= t
        loads[b] += t
        solution.counts[a] -= 1
        solution.counts[b] += 1
        station_of[j] = b
        if solution.counts[a] == 0:
            # Close the gap left by the empty station
            del loads[a]
            del solution.counts[a]
            for i, k in enumerate(station_of):
                if k > a:
                    station_of[i] = k - 1
        return solution


class SwapMove(SupportsApplyMove[Solution], SupportsObjectiveValueIncrement[Solution]):
    def __init__(self, task1: int, task2: int) -> None:
        self.task1 = task1
        self.task2 = task2

    def __str__(self) -> str:
        return f"Swap tasks {self.task1} and {self.task2}"

    def objective_value_increment(self, solution: Solution) -> int:
        times = solution.problem.times
        d = times[self.task2] - times[self.task1]
        la = solution.loads[solution.station_of[self.task1]]
        lb = solution.loads[solution.station_of[self.task2]]
        # m is unchanged; loads become la + d and lb - d
        return la * la + lb * lb - (la + d) * (la + d) - (lb - d) * (lb - d)

    def apply_move(self, solution: Solution) -> Solution:
        j1, j2 = self.task1, self.task2
        times, station_of, loads = (
            solution.problem.times,
            solution.station_of,
            solution.loads,
        )
        a, b = station_of[j1], station_of[j2]
        d = times[j2] - times[j1]
        assert a != b
        solution.sum_sq += (loads[a] + d) ** 2 + (loads[b] - d) ** 2
        solution.sum_sq -= loads[a] ** 2 + loads[b] ** 2
        loads[a] += d
        loads[b] -= d
        station_of[j1], station_of[j2] = b, a
        assert max(loads[a], loads[b]) <= solution.problem.cycle
        return solution


Move = ShiftMove | SwapMove


class ShiftSwapNeighbourhood(
    SupportsMoves[Solution, Move],
    SupportsRandomMovesWithoutReplacement[Solution, Move],
):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def _shift_fits(self, solution: Solution) -> list[int]:
        """fits[k]: number of tasks (a prefix of `by_time`) that fit in station k."""
        problem = self.problem
        return [
            bisect_right(problem.sorted_times, problem.cycle - load)
            for load in solution.loads
        ]

    def _swap_partners(self, solution: Solution) -> list[int]:
        """partners[p]: number of capacity-feasible heavier partners of the task
        at position p of `by_time` (the positions p+1 .. p+partners[p])."""
        problem, station_of, loads = self.problem, solution.station_of, solution.loads
        sorted_times, cycle = problem.sorted_times, problem.cycle
        partners: list[int] = []
        for p, task in enumerate(problem.by_time):
            limit = sorted_times[p] + cycle - loads[station_of[task]]
            partners.append(bisect_right(sorted_times, limit) - p - 1)
        return partners

    def _can_shift(self, solution: Solution, task: int, station: int) -> bool:
        """Whether a capacity-feasible shift is a valid move."""
        if station == solution.station_of[task]:
            return False
        lo, hi = solution.station_range(task)
        return lo <= station <= hi

    def _can_swap(self, solution: Solution, task1: int, task2: int) -> bool:
        """Whether a capacity-feasible swap of `task1` < `task2` is a valid move."""
        problem, station_of = self.problem, solution.station_of
        a, b = station_of[task1], station_of[task2]
        if a == b:
            return False
        # Tasks are topologically numbered, so only task2 can succeed task1
        if task2 in problem.succ[task1]:
            return False
        lo1, hi1 = solution.station_range(task1)
        if not lo1 <= b <= hi1:
            return False
        lo2, hi2 = solution.station_range(task2)
        return lo2 <= a <= hi2

    def moves(self, solution: Solution) -> Iterable[Move]:
        assert self.problem == solution.problem
        problem, station_of, loads = self.problem, solution.station_of, solution.loads
        n, cycle, times = problem.n, problem.cycle, problem.times
        for task in range(n):
            room = cycle - times[task]
            for station in range(len(loads)):
                if loads[station] <= room and self._can_shift(solution, task, station):
                    yield ShiftMove(task, station)
        for task1 in range(n):
            load1 = loads[station_of[task1]]
            for task2 in range(task1 + 1, n):
                d = times[task2] - times[task1]
                if (
                    load1 + d <= cycle
                    and loads[station_of[task2]] - d <= cycle
                    and self._can_swap(solution, task1, task2)
                ):
                    yield SwapMove(task1, task2)

    def random_moves_without_replacement(self, solution: Solution) -> Iterable[Move]:
        """Each draw picks shifts or swaps with probability 1/2 (or whichever is
        left). Each type's valid moves come in uniformly random order.
        """
        assert self.problem == solution.problem
        streams = [self._random_shifts(solution), self._random_swaps(solution)]
        while streams:
            i = random.randrange(len(streams))
            move = next(streams[i], None)
            if move is None:
                del streams[i]
            else:
                yield move

    def _random_shifts(self, solution: Solution) -> Iterator[Move]:
        # Candidate i is decoded with the prefix sums of fits
        fits = self._shift_fits(solution)
        ends = list(accumulate(fits))
        for i in sparse_fisher_yates_iter(ends[-1]):
            station = bisect_right(ends, i)
            task = self.problem.by_time[i - ends[station] + fits[station]]
            if self._can_shift(solution, task, station):
                yield ShiftMove(task, station)

    def _random_swaps(self, solution: Solution) -> Iterator[Move]:
        # Candidate i is decoded with the prefix sums of partners
        by_time = self.problem.by_time
        partners = self._swap_partners(solution)
        ends = list(accumulate(partners))
        for i in sparse_fisher_yates_iter(ends[-1]):
            p = bisect_right(ends, i)
            q = p + 1 + i - ends[p] + partners[p]
            task1, task2 = by_time[p], by_time[q]
            if task1 > task2:
                task1, task2 = task2, task1
            if self._can_swap(solution, task1, task2):
                yield SwapMove(task1, task2)


class Problem(
    SupportsLocalNeighbourhood[ShiftSwapNeighbourhood],
    SupportsRandomSolution[Solution],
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
        pred: list[list[int]] = [[] for _ in range(self.n)]
        for i, succs in enumerate(succ):
            for j in succs:
                pred[j].append(i)
        self.pred = tuple(tuple(p) for p in pred)
        # Weight of one station in the objective; exceeds any sum of squared loads
        self.K = cycle * sum(times) + 1
        # Tasks sorted by (time, index), to sample only moves that fit in capacity
        self.by_time = tuple(sorted(range(self.n), key=lambda j: (times[j], j)))
        self.sorted_times = tuple(times[j] for j in self.by_time)
        self.l_nbhood: ShiftSwapNeighbourhood | None = None

    def local_neighbourhood(self) -> ShiftSwapNeighbourhood:
        if self.l_nbhood is None:
            self.l_nbhood = ShiftSwapNeighbourhood(self)
        return self.l_nbhood

    @classmethod
    def from_textio(cls, f: TextIO) -> Problem:
        """Read an `.alb` instance (see `Instance.from_textio`)."""
        instance = Instance.from_textio(f)
        return cls(instance.cycle, instance.times, instance.succ)

    def solution_from_stations(self, stations: Sequence[Sequence[int]]) -> Solution:
        """Solution with the given station loads (assumed feasible, none empty)."""
        station_of = [-1] * self.n
        for k, tasks in enumerate(stations):
            assert tasks, f"station {k} is empty"
            for j in tasks:
                station_of[j] = k
        assert -1 not in station_of, "unassigned task"
        loads = [sum(self.times[j] for j in tasks) for tasks in stations]
        counts = [len(tasks) for tasks in stations]
        return Solution(
            self, station_of, loads, counts, sum(load * load for load in loads)
        )

    def heuristic_solution(self) -> Solution:
        """Solution of the priority rule `rule` in `direction`, e.g. as a start
        for local search."""
        return self.solution_from_stations(
            rules.heuristic_stations(
                self.rule, self.direction, self.cycle, self.times, self.succ
            )
        )

    def random_solution(self) -> Solution:
        """Station-oriented random construction with the maximal-load rule.

        Repeatedly add a uniformly random ready task that fits in the open
        station; open a new station only when none fits (Pape 2015).
        """
        remaining_preds = [len(p) for p in self.pred]
        ready = [j for j in range(self.n) if remaining_preds[j] == 0]
        stations: list[list[int]] = [[]]
        room = self.cycle
        while ready:
            fitting = [i for i, j in enumerate(ready) if self.times[j] <= room]
            if not fitting:
                stations.append([])
                room = self.cycle
                continue
            i = random.choice(fitting)
            j = ready[i]
            ready[i] = ready[-1]
            ready.pop()
            stations[-1].append(j)
            room -= self.times[j]
            for s in self.succ[j]:
                remaining_preds[s] -= 1
                if remaining_preds[s] == 0:
                    ready.append(s)
        return self.solution_from_stations(stations)
