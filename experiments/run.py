"""Run one solver configuration over a set of instances.

Writes one JSON line per instance (to stdout, or appended to --out). Every
solution is checked with `salbp.validate`; an infeasible one aborts the run.
With --best FILE, the best solution found for each instance (fewest stations,
over all runs that use the same file) is kept in FILE as JSON: instance name ->
m, stations (1-based task numbers, as in the .alb files), config, seed, date.

Algorithms:
    beam, greedy    shipped beam_search / greedy_construction on model A
                    (task-by-task construction, --model A) or model B (one
                    maximal station load per move, --model B; greedy is
                    Hoffmann's heuristic, the same result as beam with bw=1)
    heuristic       Problem.heuristic_solution() of model A: priority rule
                    --rule (e.g. TdL, T*0.2+LP) in --direction forward,
                    backward or best (Otto & Otto 2014)
    ig              course-provided iterated greedy (hm_solvers) on model B:
                    destroy a window of consecutive stations, rebuild greedily
    bi, fi, rls, sa model C (shift/swap local search), shipped best_improvement,
                    first_improvement, rls and sa, from a model A beam solution
                    (--init beam --init-bw N), a random one (--init random) or
                    model C's heuristic_solution (--init heuristic, --rule, --direction)

Examples:
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg beam --bw 10 --jobs 4 --out results/otto20-beam10.jsonl
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg beam --model B --bw 10 --jobs 4 --out results/otto20-beamB10.jsonl
    uv run python experiments/run.py instances/SALBP_otto/small/*.alb \
        --alg sa --init beam --init-bw 1 --budget 1 --temp-scale 0.05 --seed 1
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import roar_net_api.algorithms as alg

from salbp import hm_solvers, rules
from salbp.instance import Instance
from salbp.models import construct_load, construct_task, ls_salbp1
from salbp.validate import feasibility_errors

CONSTRUCTION = ("beam", "greedy")
RUIN_RECREATE = ("ig",)
HEURISTIC = ("heuristic",)
LOCAL_SEARCH = ("bi", "fi", "rls", "sa")


def config(args: argparse.Namespace) -> str:
    """Label of the configuration (one table row in summarize.py)."""
    if args.alg == "ig":
        return f"ig model=B iters={args.iters} frac={args.frac}"
    if args.alg == "heuristic":
        return f"heuristic rule={args.rule} dir={args.direction}"
    if args.alg in CONSTRUCTION:
        label = "beam" if args.alg == "beam" else "greedy"
        if args.model == "B":
            label += " model=B"
        if args.alg == "beam":
            label += f" bw={args.bw}"
        return label
    if args.init == "beam":
        init = f"beam{args.init_bw}"
    elif args.init == "heuristic":
        init = f"heuristic({args.rule},{args.direction})"
    else:
        init = "random"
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

    if args.alg == "heuristic":
        problem_h = construct_task.Problem(*data, args.rule, args.direction)
        start = time.perf_counter()
        built_h = problem_h.heuristic_solution()
        elapsed = time.perf_counter() - start
        stations = built_h.station_loads
        m = built_h.objective_value()
        record.update(model="A", rule=args.rule, direction=args.direction)
    elif args.alg == "ig":
        if args.model != "B":
            raise ValueError("--alg ig needs --model B (window destruction)")
        problem_ig = construct_load.Problem(*data)
        start = time.perf_counter()
        best = hm_solvers.iterated_greedy(problem_ig, args.iters, args.frac)
        elapsed = time.perf_counter() - start
        stations = best.station_loads
        m = best.objective_value()
        record.update(model="B", iters=args.iters, frac=args.frac)
    elif args.alg in CONSTRUCTION and args.model == "B":
        problem_b = construct_load.Problem(*data)
        start = time.perf_counter()
        if args.alg == "greedy":
            built_b = alg.greedy_construction(problem_b)
        else:
            built_b = alg.beam_search(problem_b, bw=args.bw)
        elapsed = time.perf_counter() - start
        stations = built_b.station_loads
        m = built_b.objective_value()
        record["model"] = "B"
    elif args.alg in CONSTRUCTION:
        problem_a = construct_task.Problem(*data)
        start = time.perf_counter()
        if args.alg == "greedy":
            built_a = alg.greedy_construction(problem_a)
        else:
            built_a = alg.beam_search(problem_a, bw=args.bw)
        elapsed = time.perf_counter() - start
        stations = built_a.station_loads
        m = built_a.objective_value()
        record["model"] = "A"
    else:
        problem = ls_salbp1.Problem(*data, args.rule, args.direction)
        start = time.perf_counter()
        if args.init == "beam":
            beam = alg.beam_search(construct_task.Problem(*data), bw=args.init_bw)
            solution = problem.solution_from_stations(beam.station_loads)
        elif args.init == "heuristic":
            solution = problem.heuristic_solution()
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

    if args.alg == "beam":
        record["bw"] = args.bw
    errors = feasibility_errors(construct_task.Problem(*data), stations)
    assert not errors, (path, errors)
    record["m"] = m
    # 1-based task numbers, as in the .alb files; only kept with --best
    record["stations"] = [[j + 1 for j in tasks] for tasks in stations]
    record["time_s"] = round(elapsed, 6)
    record["python"] = f"{platform.python_implementation()} {platform.python_version()}"
    return record


def _solve_star(job: tuple[str, argparse.Namespace]) -> dict[str, Any]:
    return solve(*job)


def update_best(
    best: dict[str, dict[str, Any]],
    record: dict[str, Any],
    stations: list[list[int]],
    args: argparse.Namespace,
) -> bool:
    """Keep `stations` if they beat the stored solution; return whether they did."""
    old = best.get(record["instance"])
    if old is not None and old["m"] <= record["m"]:
        return False
    best[record["instance"]] = {
        "m": record["m"],
        "stations": stations,
        "path": record["path"],
        "config": record["config"],
        "seed": args.seed,
        "date": datetime.date.today().isoformat(),
    }
    return True


def write_best(path: Path, best: dict[str, dict[str, Any]]) -> None:
    # Write to a temporary file first, so an interrupted run cannot corrupt it
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(best, f, indent=1, sort_keys=True)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instances", nargs="+", help=".alb instance files")
    parser.add_argument(
        "--alg",
        choices=[*CONSTRUCTION, *HEURISTIC, *RUIN_RECREATE, *LOCAL_SEARCH],
        default="beam",
    )
    parser.add_argument("--bw", type=int, default=10, help="beam width (beam)")
    parser.add_argument(
        "--model",
        choices=["A", "B"],
        default="A",
        help="model of --alg beam/greedy: A task by task, B station loads",
    )
    parser.add_argument(
        "--iters", type=int, default=100, help="iterated greedy iterations (ig)"
    )
    parser.add_argument(
        "--rule",
        default="T*0.2+LP",
        help="priority rule of heuristic_solution: one of "
        f"{', '.join(rules.ELEMENTARY)} or X*w+Y (heuristic, --init heuristic)",
    )
    parser.add_argument(
        "--direction",
        choices=rules.DIRECTIONS,
        default="best",
        help="direction of heuristic_solution",
    )
    parser.add_argument(
        "--frac",
        type=float,
        default=0.5,
        help="fraction of the stations destroyed per iteration (ig)",
    )
    parser.add_argument(
        "--init",
        choices=["beam", "random", "heuristic"],
        default="beam",
        help="start of the local search: model A beam, random construction or "
        "model C's priority-rule heuristic_solution",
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
    parser.add_argument(
        "--best",
        type=Path,
        help="keep the best solution of each instance in this JSON file",
    )
    args = parser.parse_args()
    rules.check_rule(args.rule)

    best: dict[str, dict[str, Any]] = {}
    if args.best and args.best.exists():
        with open(args.best) as f:
            best = json.load(f)

    def emit(record: dict[str, Any]) -> None:
        stations = record.pop("stations")
        print(json.dumps(record), file=out, flush=True)
        if args.best and update_best(best, record, stations, args):
            write_best(args.best, best)

    jobs = [(path, args) for path in args.instances]
    for path in (args.out, args.best):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    out = open(args.out, "a") if args.out else sys.stdout
    try:
        if args.jobs > 1:
            with Pool(args.jobs) as pool:
                for record in pool.imap(_solve_star, jobs):
                    emit(record)
        else:
            for job in jobs:
                emit(_solve_star(job))
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
