# Type stub for hm_solvers.py, which is kept as provided (C. M. Fonseca, 2026).
# Only the solvers used by this project are declared.
from typing import Protocol, TypeVar

_S = TypeVar("_S", covariant=True)
_T = TypeVar("_T")

class _Problem(Protocol[_S]):
    def empty_solution(self) -> _S: ...

def iterated_greedy(
    problem: _Problem[_T], n: int, frac: float = ..., verbose: bool = ...
) -> _T: ...
