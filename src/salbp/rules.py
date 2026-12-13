"""Priority rules for SALBP-1 (Otto & Otto 2014; Scholl & Voss 1996).

A priority-rule heuristic builds the line station by station: it repeatedly
adds the available task with the highest priority that fits in the open
station, and opens a new station when none fits (station-oriented
construction). Ties go to the smallest task number (Otto & Otto 2014).

Elementary rules (Otto & Otto 2014, Table 1), all maximised:
    T     task time
    TdL   task time / latest station L_j
    TdS   task time / slack (L_j - E_j + 1)
    PWv   task time + times of all followers (positional weight)
    CP    task time + times of the longest time-weighted path to a sink
    L     latest station (minimised, so its priority is -L_j)
    LP    number of followers on the longest path from the task
    F     number of followers |F*|

Composite rules are weighted sums `X*w+Y` = w * scaled(X) + scaled(Y), with the
scaling of Otto & Otto (2014, Table 4), e.g. `T*0.2+LP`, their best rule.

E_j and L_j are the earliest and latest stations of task j (Scholl & Voss 1996),
with L_j relative to the upper bound
    ub = min(n, floor(sum t / (c + 1 - max t)) + 1, floor(2 sum t / (c + 1)) + 1).

The backward direction applies the rule to the reversed instance (every arc
flipped) and reverses the order of the resulting stations.
"""

from __future__ import annotations

from math import sqrt

ELEMENTARY = ("T", "TdL", "TdS", "PWv", "CP", "L", "LP", "F")
DIRECTIONS = ("forward", "backward", "best")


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


def _bits_time(bits: int, times: tuple[int, ...]) -> int:
    total = 0
    while bits:
        low = bits & -bits
        total += times[low.bit_length() - 1]
        bits ^= low
    return total


def elementary_values(
    cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
) -> tuple[dict[str, list[float]], int]:
    """Values of every elementary rule for every task (higher is better), and
    the upper bound ub used by E_j and L_j."""
    n = len(times)
    # Transitive followers and predecessors as bitsets (tasks are topologically
    # numbered, so one backward and one forward pass suffice)
    followers = [0] * n
    for i in range(n - 1, -1, -1):
        for s in succ[i]:
            followers[i] |= (1 << s) | followers[s]
    preds = [0] * n
    for i in range(n):
        for s in succ[i]:
            preds[s] |= (1 << i) | preds[i]
    total = sum(times)
    ub = min(
        n,
        total // (cycle + 1 - max(times)) + 1,
        2 * total // (cycle + 1) + 1,
    )
    lp = [0] * n
    cp = [0] * n
    for i in range(n - 1, -1, -1):
        lp[i] = max((lp[s] + 1 for s in succ[i]), default=0)
        cp[i] = times[i] + max((cp[s] for s in succ[i]), default=0)
    values: dict[str, list[float]] = {name: [] for name in ELEMENTARY}
    for j in range(n):
        t = times[j]
        pw = t + _bits_time(followers[j], times)
        earliest = max(1, -(-(t + _bits_time(preds[j], times)) // cycle))
        # A valid upper bound keeps L_j >= E_j >= 1; the max() only guards
        latest = max(1, ub + 1 - -(-pw // cycle))
        values["T"].append(t)
        values["TdL"].append(t / latest)
        values["TdS"].append(t / max(1, latest - earliest + 1))
        values["PWv"].append(pw)
        values["CP"].append(cp[j])
        values["L"].append(-latest)
        values["LP"].append(lp[j])
        values["F"].append(followers[j].bit_count())
    return values, ub


def _scaled(
    name: str, values: list[float], cycle: int, total: int, n: int, ub: int
) -> list[float]:
    """Scaling of Otto & Otto (2014, Table 4), so that weights are comparable."""
    if name == "T":
        scale = float(cycle)
    elif name in ("TdL", "TdS"):
        # c in the numerator, the upper bound in the denominator
        scale = cycle / ub
    elif name == "CP":
        scale = float(max(1, total))
    elif name in ("LP", "F"):
        scale = float(n)
    elif name == "L":
        scale = float(ub)
    else:  # PWv
        scale = cycle * sqrt(n)
    return [v / scale for v in values]


def check_rule(rule: str) -> None:
    """Raise ValueError unless `rule` is an elementary rule or `X*w+Y`."""
    if rule in ELEMENTARY:
        return
    first, sep, second = rule.partition("+")
    name, star, weight = first.partition("*")
    if not sep or not star or name not in ELEMENTARY or second not in ELEMENTARY:
        raise ValueError(f"unknown priority rule {rule!r}")
    float(weight)


def priorities(
    rule: str, cycle: int, times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
) -> list[float]:
    """Priority of every task under `rule` (higher is better)."""
    check_rule(rule)
    values, ub = elementary_values(cycle, times, succ)
    if rule in ELEMENTARY:
        return values[rule]
    first, _, second = rule.partition("+")
    name, _, weight = first.partition("*")
    n, total = len(times), sum(times)
    x = _scaled(name, values[name], cycle, total, n, ub)
    y = _scaled(second, values[second], cycle, total, n, ub)
    w = float(weight)
    return [w * a + b for a, b in zip(x, y, strict=True)]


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
    rule: str,
    direction: str,
    cycle: int,
    times: tuple[int, ...],
    succ: tuple[tuple[int, ...], ...],
) -> list[list[int]]:
    """Stations built by `rule` forward, backward (on the reversed instance,
    mapped back) or the better of both (forward on ties)."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}")
    forward: list[list[int]] = []
    if direction != "backward":
        forward = build_stations(
            cycle, times, succ, priorities(rule, cycle, times, succ)
        )
        if direction == "forward":
            return forward
    rtimes, rsucc = reverse(times, succ)
    rstations = build_stations(
        cycle, rtimes, rsucc, priorities(rule, cycle, rtimes, rsucc)
    )
    n = len(times)
    backward = [sorted(n - 1 - j for j in tasks) for tasks in reversed(rstations)]
    if direction == "best" and len(forward) <= len(backward):
        return forward
    return backward
