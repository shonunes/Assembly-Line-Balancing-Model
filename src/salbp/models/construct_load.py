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

Duplicate states are removed inside `moves()`.
Different station splits can assign the same set of tasks with the
same number of stations; such states have the same future and the same lower
bound, so keeping more than one wastes beam slots (Bautista & Pereira 2009 and
Pape 2015 remove them at every stage). The beam reads the moves of every parent
of a layer before it applies any of them, so the neighbourhood keeps, until the
next move is applied, the set of child states it has already yielded, and skips
moves that lead to one produced by another parent. Solvers that apply a move
between calls (greedy, iterated greedy) therefore see every move.

Destruction (iterated greedy) removes a window of consecutive stations:
first a random station, then stations next to the gap.
The stations after the gap stay in place and new stations are inserted into
the gap, so the rebuild fills it with maximal loads of the window's tasks. Every
partial solution stays feasible: the window's tasks have their predecessors
before the gap or in it, and their successors in it or after it.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from typing import Self, TextIO

from roar_net_api.operations import (
    SupportsApplyMove,
    SupportsConstructionNeighbourhood,
    SupportsCopySolution,
    SupportsDestructionNeighbourhood,
    SupportsEmptySolution,
    SupportsLowerBound,
    SupportsLowerBoundIncrement,
    SupportsMoves,
    SupportsObjectiveValue,
    SupportsRandomMove,
)

from salbp.instance import Instance


class Solution(SupportsCopySolution, SupportsLowerBound, SupportsObjectiveValue):
    def __init__(
        self,
        problem: Problem,
        station_loads: list[list[int]],
        remaining_preds: list[int],
        ready_tasks: list[int],
        assigned: list[bool],
        n_after: int,
        mask: int,
        lb: float,
    ) -> None:
        self.problem = problem

        # station_loads[i] is the list of tasks of station i
        self.station_loads = station_loads

        # Number of unassigned direct predecessors of each task
        self.remaining_preds = remaining_preds

        # Unassigned tasks whose predecessors are all assigned
        self.ready_tasks = ready_tasks

        # Whether each task is in a station
        self.assigned = assigned

        # Number of stations after the gap left by destruction (0 without one):
        # new stations are inserted before them
        self.n_after = n_after

        # Bitset of the assigned tasks (bit j for task j): the state's identity
        # for duplicate removal
        self.mask = mask

        self.lb = lb

    def __str__(self) -> str:
        return f"Station loads: {self.station_loads}"

    def copy_solution(self) -> Self:
        return self.__class__(
            self.problem,
            [tasks.copy() for tasks in self.station_loads],
            self.remaining_preds.copy(),
            self.ready_tasks.copy(),
            self.assigned.copy(),
            self.n_after,
            self.mask,
            self.lb,
        )

    def objective_value(self) -> int | None:
        # Tasks are topologically numbered, so no ready task means none is left:
        # the smallest unassigned task would have all its predecessors assigned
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
        remaining, assigned = solution.remaining_preds, solution.assigned
        in_load = set(self.tasks)
        assert self.idle == problem.cycle - sum(problem.times[j] for j in self.tasks)
        assert self.idle >= 0
        problem.applied += 1
        unlocked: list[int] = []
        for j in self.tasks:
            # Predecessors are assigned before or earlier in this load
            assert remaining[j] == 0 and not assigned[j]
            assigned[j] = True
            solution.mask |= 1 << j
            for s in problem.succ[j]:
                remaining[s] -= 1
                # Tasks after the gap are already assigned
                if remaining[s] == 0 and s not in in_load and not assigned[s]:
                    unlocked.append(s)
        solution.ready_tasks = [
            j for j in solution.ready_tasks if j not in in_load
        ] + unlocked
        stations = solution.station_loads
        stations.insert(len(stations) - solution.n_after, list(self.tasks))
        solution.lb += self.lower_bound_increment(solution)
        return solution


class FillNeighbourhood(SupportsMoves[Solution, FillMove]):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        # Child states yielded since the last applied move: child mask ->
        # mask of the parent that produced it
        self.seen: dict[int, int] = {}
        # Value of problem.applied when `seen` was started
        self.epoch = -1

    def moves(self, solution: Solution) -> Iterable[FillMove]:
        """Every maximal load of the next station, each exactly once, except
        loads leading to a state already yielded for another parent since the
        last applied move (duplicate removal, see the module docstring).

        Depth-first search that adds tasks in increasing index order, so each
        set is built once. This respects precedence because tasks are
        topologically numbered: a task's predecessors in the same station have
        smaller indices. Tasks unlocked by the load can join the same station.
        """
        problem = self.problem
        assert problem == solution.problem
        if not solution.ready_tasks:
            return
        if problem.applied != self.epoch:
            # A move was applied: a new beam layer or another solver's step
            self.seen = {}
            self.epoch = problem.applied
        seen, parent = self.seen, solution.mask
        # Local copies: the solution is not touched while the generator runs
        remaining = solution.remaining_preds.copy()
        ready = solution.ready_tasks.copy()
        for move in self._extend(
            remaining, ready, solution.assigned, [], -1, problem.cycle
        ):
            child = parent
            for j in move.tasks:
                child |= 1 << j
            # Same assigned set and station count: same lower bound and future
            if seen.setdefault(child, parent) == parent:
                yield move

    def _extend(
        self,
        remaining: list[int],
        ready: list[int],
        assigned: list[bool],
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
                # Tasks after the gap are already assigned
                if remaining[s] == 0 and not assigned[s]:
                    ready.append(s)
                    unlocked.append(s)
            yield from self._extend(
                remaining, ready, assigned, load, j, room - times[j]
            )
            for s in unlocked:
                ready.remove(s)
            for s in succ[j]:
                remaining[s] += 1
            load.pop()
            ready.append(j)


class RemoveMove(SupportsApplyMove[Solution], SupportsLowerBoundIncrement[Solution]):
    def __init__(self, station: int) -> None:
        # Index of the station to remove
        self.station = station

    def __str__(self) -> str:
        return f"Remove station {self.station}"

    def lower_bound_increment(self, solution: Solution) -> float:
        problem = solution.problem
        tasks = solution.station_loads[self.station]
        return -(problem.cycle - sum(problem.times[j] for j in tasks)) / problem.cycle

    def apply_move(self, solution: Solution) -> Solution:
        problem = solution.problem
        remaining, assigned = solution.remaining_preds, solution.assigned
        problem.applied += 1
        solution.lb += self.lower_bound_increment(solution)
        stations = solution.station_loads
        # The stations after the removed one are the stations after the gap
        solution.n_after = len(stations) - 1 - self.station
        for j in stations.pop(self.station):
            assigned[j] = False
            solution.mask &= ~(1 << j)
            for s in problem.succ[j]:
                remaining[s] += 1
        solution.ready_tasks = [
            j for j in range(problem.n) if not assigned[j] and remaining[j] == 0
        ]
        return solution


class RemoveNeighbourhood(SupportsRandomMove[Solution, RemoveMove]):
    def __init__(self, problem: Problem) -> None:
        self.problem = problem

    def random_move(self, solution: Solution) -> RemoveMove | None:
        """A random station of a complete solution, which opens a window, or a
        random neighbour of the gap, which widens it."""
        assert self.problem == solution.problem
        m = len(solution.station_loads)
        if m == 0:
            return None
        if not solution.ready_tasks:
            return RemoveMove(random.randrange(m))
        gap = m - solution.n_after
        sides = [k for k in (gap - 1, gap) if 0 <= k < m]
        return RemoveMove(random.choice(sides))


class Problem(
    SupportsConstructionNeighbourhood[FillNeighbourhood],
    SupportsDestructionNeighbourhood[RemoveNeighbourhood],
    SupportsEmptySolution[Solution],
):
    def __init__(
        self, cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
    ) -> None:
        self.n = len(times)
        self.cycle = cycle
        self.times = times
        self.succ = succ
        self.c_nbhood: FillNeighbourhood | None = None
        self.d_nbhood: RemoveNeighbourhood | None = None
        # Number of moves applied to any solution of this problem; the
        # construction neighbourhood restarts duplicate removal when it changes
        self.applied = 0

    def construction_neighbourhood(self) -> FillNeighbourhood:
        if self.c_nbhood is None:
            self.c_nbhood = FillNeighbourhood(self)
        return self.c_nbhood

    def destruction_neighbourhood(self) -> RemoveNeighbourhood:
        if self.d_nbhood is None:
            self.d_nbhood = RemoveNeighbourhood(self)
        return self.d_nbhood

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
        return Solution(self, [], remaining_preds, ready, [False] * self.n, 0, 0, lb)
