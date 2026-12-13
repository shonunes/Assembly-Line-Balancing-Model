"""Run one solver configuration over a set of instances.

Writes one JSON line per instance (to stdout, or appended to --out). Every
solution is checked with `salbp.validate`; an infeasible one aborts the run.

Algorithms:
    beam            model A (task-by-task construction), shipped beam_search
    bi, fi, rls, sa model C (shift/swap local search), shipped best_improvement,
                    first_improvement, rls and sa, from a model A beam solution
                    (--init beam --init-bw N) or a random one (--init random)

Examples:
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg beam --bw 10 --jobs 4 --out results/otto20-beam10.jsonl
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg sa --init beam --init-bw 1 --budget 1 --temp-scale 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import roar_net_api.algorithms as alg

from salbp.instance import Instance
from salbp.models import construct_task, ls_salbp1
from salbp.validate import feasibility_errors

LOCAL_SEARCH = ("bi", "fi", "rls", "sa")


def config(args: argparse.Namespace) -> str:
    """Label of the configuration (one table row in summarize.py)."""
    if args.alg == "beam":
        return f"beam bw={args.bw}"
    init = f"beam{args.init_bw}" if args.init == "beam" else "random"
    label = f"{args.alg} init={init}"
    if args.alg in ("rls", "sa"):
        label += f" budget={args.budget}"
    if args.alg == "sa":
        label += f" T={args.temp_scale}"
    return label


def solve(path: str, args: argparse.Namespace) -> dict[str, Any]:
    with open(path) as f:
        instance = Instance.from_textio(f)
    data = (instance.cycle, instance.times, instance.succ)
    # Seeded per instance, so results do not depend on --jobs or file order
    random.seed(f"{args.seed}:{Path(path).stem}")
    record: dict[str, Any] = {
        "instance": Path(path).stem,
        "path": path,
        "n": len(instance.times),
        "cycle": instance.cycle,
        "sum_times": sum(instance.times),
        "alg": args.alg,
        "config": config(args),
    }

    if args.alg == "beam":
        problem_a = construct_task.Problem(*data)
        start = time.perf_counter()
        beam = alg.beam_search(problem_a, bw=args.bw)
        elapsed = time.perf_counter() - start
        stations = beam.station_loads
        m = beam.objective_value()
        record["bw"] = args.bw
    else:
        problem = ls_salbp1.Problem(*data)
        start = time.perf_counter()
        if args.init == "beam":
            beam = alg.beam_search(construct_task.Problem(*data), bw=args.init_bw)
            solution = problem.solution_from_stations(beam.station_loads)
        else:
            solution = problem.random_solution()
        record["init_time_s"] = round(time.perf_counter() - start, 6)
        init_m = len(solution.loads)
        errors = feasibility_errors(problem, solution.stations())
        assert not errors, (path, "initial solution", errors)

        start = time.perf_counter()
        if args.alg == "bi":
            solution = alg.best_improvement(problem, solution)
        elif args.alg == "fi":
            solution = alg.first_improvement(problem, solution)
        elif args.alg == "rls":
            solution = alg.rls(problem, solution, args.budget)
        else:
            init_temp = args.temp_scale * instance.cycle**2
            solution = alg.sa(problem, solution, args.budget, init_temp)
        elapsed = time.perf_counter() - start
        stations = solution.stations()
        m = len(solution.loads)
        assert m <= init_m, (path, m, init_m)
        record["init_m"] = init_m

    errors = feasibility_errors(construct_task.Problem(*data), stations)
    assert not errors, (path, errors)
    record["m"] = m
    record["time_s"] = round(elapsed, 6)
    record["python"] = f"{platform.python_implementation()} {platform.python_version()}"
    return record


def _solve_star(job: tuple[str, argparse.Namespace]) -> dict[str, Any]:
    return solve(*job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instances", nargs="+", help=".alb instance files")
    parser.add_argument("--alg", choices=["beam", *LOCAL_SEARCH], default="beam")
    parser.add_argument("--bw", type=int, default=10, help="beam width (beam)")
    parser.add_argument(
        "--init",
        choices=["beam", "random"],
        default="beam",
        help="start of the local search: model A beam or random construction",
    )
    parser.add_argument(
        "--init-bw", type=int, default=1, help="beam width of the start (--init beam)"
    )
    parser.add_argument(
        "--budget", type=float, default=1.0, help="seconds per instance (rls, sa)"
    )
    parser.add_argument(
        "--temp-scale",
        type=float,
        default=0.05,
        help="sa initial temperature as a fraction of cycle**2",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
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
