"""Priority-rule heuristic for SALBP-1: the composite rule {T, LP, 1/5} of
Otto & Otto (2014), their best rule, run forward and backward.

The line is built station by station: repeatedly add the available task with
the highest priority that fits in the open station, and open a new station when
none fits (station-oriented construction). Ties go to the smallest task number
(Otto & Otto 2014). The priority of task j is

    0.2 * t_j / c + LP_j / n,

a weighted sum of the task time T and the number LP of followers on the longest
path from j to a sink, each scaled as in Otto & Otto (2014, Table 4).

The backward direction applies the rule to the reversed instance (every arc
flipped), which builds the line from its last station; the result is mapped
back by reversing the stations. The better of the two directions is kept, as
recommended by Scholl & Voss (1996) and done by Otto & Otto (2014).
"""

from __future__ import annotations

from collections.abc import Sequence


def reverse(
    times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """The instance with every arc flipped, renumbered j -> n-1-j so that it is
    still topologically numbered."""
    n = len(times)
    rsucc: list[list[int]] = [[] for _ in range(n)]
    for i, succs in enumerate(succ):
        for j in succs:
            rsucc[n - 1 - j].append(n - 1 - i)
    return tuple(reversed(times)), tuple(tuple(sorted(s)) for s in rsucc)


def from_reversed(rstations: Sequence[Sequence[int]], n: int) -> list[list[int]]:
    """Stations of the original instance from a solution of `reverse()`'s
    instance: the stations in reverse order, tasks renumbered back."""
    return [sorted(n - 1 - j for j in tasks) for tasks in reversed(rstations)]


def priorities(
    cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
) -> list[float]:
    """Priority 0.2 * T/c + LP/n of every task (higher is better)."""
    n = len(times)
    # Tasks are topologically numbered, so one backward pass gives LP
    longest = [0] * n
    for i in range(n - 1, -1, -1):
        longest[i] = max((longest[s] + 1 for s in succ[i]), default=0)
    return [0.2 * (times[j] / cycle) + longest[j] / n for j in range(n)]


def build_stations(
    cycle: int,
    times: tuple[int, ...],
    succ: tuple[tuple[int, ...], ...],
    priority: list[float],
) -> list[list[int]]:
    """Station-oriented construction: the available task with the highest
    priority that fits (ties: smallest task number); a new station when none
    fits."""
    n = len(times)
    remaining = [0] * n
    for succs in succ:
        for j in succs:
            remaining[j] += 1
    ready = [j for j in range(n) if remaining[j] == 0]
    stations: list[list[int]] = [[]]
    room = cycle
    while ready:
        best = -1
        for j in ready:
            if times[j] <= room and (
                best < 0
                or priority[j] > priority[best]
                or (priority[j] == priority[best] and j < best)
            ):
                best = j
        if best < 0:
            stations.append([])
            room = cycle
            continue
        ready.remove(best)
        stations[-1].append(best)
        room -= times[best]
        for s in succ[best]:
            remaining[s] -= 1
            if remaining[s] == 0:
                ready.append(s)
    return [sorted(tasks) for tasks in stations]


def heuristic_stations(
    cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
) -> list[list[int]]:
    """Stations of the rule forward or backward, whichever has fewer (forward on
    ties)."""
    forward = build_stations(cycle, times, succ, priorities(cycle, times, succ))
    rtimes, rsucc = reverse(times, succ)
    rstations = build_stations(cycle, rtimes, rsucc, priorities(cycle, rtimes, rsucc))
    backward = from_reversed(rstations, len(times))
    return forward if len(forward) <= len(backward) else backward
