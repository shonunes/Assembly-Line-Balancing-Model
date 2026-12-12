"""Run one solver configuration over a set of instances.

Writes one JSON line per instance (to stdout, or appended to --out). Every
solution is checked with `salbp.validate`; an infeasible one aborts the run.

Example:
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg beam --bw 10 --jobs 4 --out results/otto20-beam10.jsonl
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import roar_net_api.algorithms as alg

from salbp.models.construct_task import Problem
from salbp.validate import feasibility_errors


def solve(path: str, args: argparse.Namespace) -> dict[str, Any]:
    with open(path) as f:
        problem = Problem.from_textio(f)

    start = time.perf_counter()
    if args.alg == "beam":
        solution = alg.beam_search(problem, bw=args.bw)
    else:
        raise ValueError(f"unknown algorithm {args.alg!r}")
    elapsed = time.perf_counter() - start

    errors = feasibility_errors(problem, solution.station_loads)
    assert not errors, (path, errors)

    return {
        "instance": Path(path).stem,
        "path": path,
        "n": problem.n,
        "cycle": problem.cycle,
        "sum_times": sum(problem.times),
        "alg": args.alg,
        "bw": args.bw,
        "m": solution.objective_value(),
        "time_s": round(elapsed, 6),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
    }


def _solve_star(job: tuple[str, argparse.Namespace]) -> dict[str, Any]:
    return solve(*job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instances", nargs="+", help=".alb instance files")
    parser.add_argument("--alg", choices=["beam"], default="beam")
    parser.add_argument("--bw", type=int, default=10, help="beam width")
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes")
    parser.add_argument("--out", type=Path, help="append JSON lines to this file")
    args = parser.parse_args()

    jobs = [(path, args) for path in args.instances]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    out = open(args.out, "a") if args.out else sys.stdout
    try:
        if args.jobs > 1:
            with Pool(args.jobs) as pool:
                for record in pool.imap(_solve_star, jobs):
                    print(json.dumps(record), file=out, flush=True)
        else:
            for job in jobs:
                print(json.dumps(_solve_star(job)), file=out, flush=True)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
