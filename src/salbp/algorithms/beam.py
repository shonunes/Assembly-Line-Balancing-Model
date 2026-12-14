"""Beam search that stops reading moves once no further child can enter the beam.

Same algorithm and result as the shipped `roar_net_api.algorithms.beam_search`:
every layer keeps the `bw` children with the smallest lower bound (parent bound
plus the move's increment), ties going to the child read first (the shipped
`KMin`, reused here). The only difference is how many moves are read.

The shipped beam reads every move of every parent. But increments are never
negative, so a parent's children all have a bound at least the parent's own.
Once the beam is full and a parent's bound is at or above the worst kept key,
none of its remaining children can enter (`KMin` rejects ties with the worst
key), so reading stops there. Parents come sorted by bound (they are the
previous layer's `KMin`), so every later parent is skipped too.

This matters because `moves()` is a generator: on model B, stopping the scan
also stops the enumeration of maximal loads, which can run into millions per
station (Scholl 1993, BARTHOLD) when the beam needs only `bw` of them. The
saving is largest when many zero-increment (zero-idle) moves exist; when no
child reaches the parent's bound, every move is still read, as before.
"""

from __future__ import annotations

from operator import itemgetter
from typing import Protocol, TypeVar

from roar_net_api.algorithms.beam_search import KMin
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


class _Solution(
    SupportsLowerBound, SupportsObjectiveValue, SupportsCopySolution, Protocol
): ...


_TSolution = TypeVar("_TSolution", bound=_Solution)


class _Move(
    SupportsLowerBoundIncrement[_TSolution], SupportsApplyMove[_TSolution], Protocol
): ...


class _Neighbourhood(SupportsMoves[_TSolution, _Move[_TSolution]], Protocol): ...


class _Problem(
    SupportsConstructionNeighbourhood[_Neighbourhood[_TSolution]],
    SupportsEmptySolution[_TSolution],
    Protocol,
): ...


def beam_search(problem: _Problem[_TSolution], bw: int = 10) -> _TSolution:
    """Beam search of width `bw` from the empty solution; returns the best
    complete solution found (the shipped beam's result)."""
    neigh = problem.construction_neighbourhood()
    best = problem.empty_solution()
    best_obj = best.objective_value()
    lb = best.lower_bound()
    if lb is None:
        return best
    layer = [(lb, best)]
    while True:
        candidates = KMin[float, tuple[float, _TSolution, _Move[_TSolution]]](
            bw, key=itemgetter(0)
        )
        keys = candidates.keys
        for lb, parent in layer:
            if len(candidates) == bw and lb >= keys[-1]:
                break  # sorted parents: no child of this or a later one enters
            for move in neigh.moves(parent):
                incr = move.lower_bound_increment(parent)
                if incr is None:
                    continue
                assert incr >= 0, "the early stop needs non-negative increments"
                candidates.insert((lb + incr, parent, move))
                if len(candidates) == bw and lb >= keys[-1]:
                    break  # the parent's remaining children cannot enter
        if len(candidates) == 0:
            return best
        layer = []
        for lb, parent, move in candidates:
            child = move.apply_move(parent.copy_solution())
            layer.append((lb, child))
            obj = child.objective_value()
            if obj is not None and (best_obj is None or obj < best_obj):
                best, best_obj = child, obj
