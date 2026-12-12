"""SALBP-1 instance data and the `.alb` reader.

See: https://assembly-line-balancing.de/wp-content/uploads/2017/01/format-ALB.pdf
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TextIO


@dataclass(frozen=True, slots=True)
class Instance:
    """A SALBP-1 instance with 0-based task indices.

    - `cycle`: cycle time c.
    - `times[j]`: processing time of task j, with 0 <= times[j] <= cycle.
    - `succ[j]`: direct successors of task j. Every arc (i, j) satisfies i < j
      (topological numbering, required by the .alb format and relied on by the
      construction model's symmetry breaking).
    """

    cycle: int
    times: tuple[int, ...]
    succ: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.times)
        if n == 0:
            raise ValueError("an instance needs at least one task")
        if self.cycle <= 0:
            raise ValueError(f"cycle time must be positive, got {self.cycle}")
        if len(self.succ) != n:
            raise ValueError(f"succ has {len(self.succ)} entries, expected {n}")
        for j, t in enumerate(self.times):
            if not 0 <= t <= self.cycle:
                raise ValueError(f"task {j + 1} time {t} outside [0, {self.cycle}]")
        for i, succs in enumerate(self.succ):
            for j in succs:
                if not i < j < n:
                    raise ValueError(
                        f"precedence ({i + 1},{j + 1}) is not topologically "
                        f"numbered (need 1 <= i < j <= {n})"
                    )

    @classmethod
    def from_textio(cls, f: TextIO) -> Instance:
        """Read an instance in `.alb` format.

        The file is first split into blocks (a `<tag>` line followed by its data
        lines), so blocks may appear in any order and unknown blocks are skipped.
        Reading stops at `<end>` or at end of file. Text after the closing `>` of a
        tag is a comment. Task lines may be `j:t` or `j t`.

        Raises ValueError if the instance is malformed, including precedence
        relations that are not topologically numbered (i < j).
        """
        blocks: dict[str, list[str]] = {}
        current: list[str] | None = None
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("<"):
                close = line.find(">")
                if close == -1:
                    raise ValueError(f"malformed tag line: {line!r}")
                tag = line[1:close].strip().lower()
                if tag == "end":
                    break
                current = blocks.setdefault(tag, [])
            elif current is not None:
                current.append(line)

        def single_int(tag: str) -> int:
            lines = blocks.get(tag)
            if not lines:
                raise ValueError(f"missing <{tag}> block")
            return int(lines[0])

        n = single_int("number of tasks")
        cycle = single_int("cycle time")
        if n <= 0 or cycle <= 0:
            raise ValueError(f"invalid number of tasks ({n}) or cycle time ({cycle})")

        task_lines = blocks.get("task times", [])
        if len(task_lines) != n:
            raise ValueError(
                f"<task times> has {len(task_lines)} entries, expected {n}"
            )
        times: list[int] = []
        for expected, line in enumerate(task_lines, start=1):
            fields = line.replace(":", " ").split()
            if len(fields) != 2:
                raise ValueError(f"malformed task time line: {line!r}")
            idx, time = int(fields[0]), int(fields[1])
            if idx != expected:
                raise ValueError(f"task {idx} listed where task {expected} expected")
            times.append(time)

        successors: list[list[int]] = [[] for _ in range(n)]
        for line in blocks.get("precedence relations", []):
            fields = line.split(",")
            if len(fields) != 2:
                raise ValueError(f"malformed precedence line: {line!r}")
            pre, suc = int(fields[0]), int(fields[1])
            if not 1 <= pre <= n or not 1 <= suc <= n:
                raise ValueError(f"precedence ({pre},{suc}) refers to unknown task")
            successors[pre - 1].append(suc - 1)

        # __post_init__ checks time ranges and topological numbering
        return cls(cycle, tuple(times), tuple(tuple(s) for s in successors))
