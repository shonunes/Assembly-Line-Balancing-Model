"""Run one solver configuration over a set of instances.

Writes one JSON line per instance (to stdout, or appended to --out). Every
solution is checked with `salbp.validate`; an infeasible one aborts the run.
With --best FILE, the best solution found for each instance (fewest stations,
over all runs that use the same file) is kept in FILE as JSON: instance name ->
m, stations (1-based task numbers, as in the .alb files), config, seed, date.

Algorithms:
    beam, greedy    salbp.algorithms.beam (the shipped beam's result, but stops
                    reading a parent's moves once none can enter the beam) or
                    salbp.algorithms.greedy (stops at a zero increment), on model A
                    (task-by-task construction, --model A) or model B (one
                    maximal station load per move, --model B; greedy is
                    Hoffmann's heuristic, the same result as beam with bw=1);
                    --backward (model B, also for its start below): also run on
                    the reversed instance and keep the better direction
    grasp           shipped grasp on model A for --budget seconds: random
                    maximal-load constructions (all appends tie, so alpha has no
                    effect), optionally each improved by model C (--ls fi|vnd)
    ig              iterated greedy of salbp.algorithms.greedy on model B:
                    destroy a window of consecutive stations, rebuild greedily
    bi, fi, rls, sa model C (shift/swap local search), shipped best_improvement,
                    first_improvement, rls and sa on the joint neighbourhood (random
                    moves uniform over all valid moves, so mostly swaps)
    sa-sub          model C, salbp.algorithms.sa.sa_sub: the shipped sa, but each
                    proposal picks shift or swap with probability 1/2 through
                    sub_neighbourhoods() (the shift/swap mix used before 2026-12-14)
    ils             model C, salbp.algorithms.ils.ils: the course's iterated local
                    search (first improvement, adaptive kick of random moves,
                    accept if not worse) with a time budget; --kick all|shift
    vnd             model C, variable neighbourhood descent over the sub-neighbourhoods
                    shift then swap (salbp.algorithms.vns.vns_fi); same starts as
                    below. Starts for all of them: from a beam solution of model A
                    or B (--init beam --init-bw N --init-model A|B; model B with
                    bw=1 is Hoffmann's heuristic), a random one (--init random) or
                    model C's heuristic_solution (--init heuristic: priority rule
                    {T, LP, 1/5} of Otto & Otto 2014, best of forward and backward)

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
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import roar_net_api.algorithms as alg

from salbp import rules
from salbp.algorithms import beam, greedy, ils, sa, vns
from salbp.instance import Instance
from salbp.models import construct_load, construct_task, ls_salbp1
from salbp.validate import feasibility_errors

CONSTRUCTION = ("beam", "greedy")
RUIN_RECREATE = ("ig",)
MULTI_START = ("grasp",)
LOCAL_SEARCH = ("bi", "fi", "rls", "sa", "sa-sub", "ils", "vnd")


def model_c_descent(
    name: str, problem_a: construct_task.Problem
) -> Callable[[object, construct_task.Solution], construct_task.Solution]:
    """GRASP's local search on model A solutions: convert to model C, run first
    improvement or variable neighbourhood descent, convert back."""
    problem_c = ls_salbp1.Problem(problem_a.cycle, problem_a.times, problem_a.succ)

    # grasp passes its problem (problem_a) first; the closure already has it
    def improve(_: object, built: construct_task.Solution) -> construct_task.Solution:
        solution = problem_c.solution_from_stations(built.station_loads)
        if name == "fi":
            solution = alg.first_improvement(problem_c, solution)
        else:
            solution = vns.vns_fi(problem_c, solution)
        return problem_a.solution_from_stations(solution.stations())

    return improve


def config(args: argparse.Namespace) -> str:
    """Label of the configuration (one table row in summarize.py)."""
    if args.alg == "grasp":
        return f"grasp model=A budget={args.budget} ls={args.ls}"
    if args.alg == "ig":
        return f"ig model=B iters={args.iters} frac={args.frac}"
    if args.alg in CONSTRUCTION:
        label = "beam" if args.alg == "beam" else "greedy"
        if args.model == "B":
            label += " model=B"
        if args.alg == "beam":
            label += f" bw={args.bw}"
        if args.backward:
            label += " fb"
        return label
    if args.init == "beam":
        model = "B" if args.init_model == "B" else ""
        init = f"beam{model}{args.init_bw}" + ("fb" if args.backward else "")
    elif args.init == "heuristic":
        init = "heuristic"
    else:
        init = "random"
    label = f"{args.alg} init={init}"
    if args.alg in ("rls", "sa", "sa-sub", "ils"):
        label += f" budget={args.budget}"
    if args.alg == "ils":
        label += f" kick={args.kick}"
    if args.alg in ("sa", "sa-sub"):
        label += f" T={args.temp_scale}"
    return label


def model_b_stations(
    data: tuple[int, tuple[int, ...], tuple[tuple[int, ...], ...]],
    bw: int | None,
    backward: bool,
    record: dict[str, Any],
) -> list[list[int]]:
    """Model B's greedy (bw None) or beam of width bw. With `backward`, also on
    the reversed instance (Scholl & Voss 1996; Bautista & Pereira 2009): the
    stations of the direction with fewer are kept (forward on ties), and both
    counts are stored in `record`."""

    cycle, times, succ = data

    def build(
        times: tuple[int, ...], succ: tuple[tuple[int, ...], ...]
    ) -> list[list[int]]:
        problem = construct_load.Problem(cycle, times, succ)
        if bw is None:
            return greedy.greedy_construction(problem).station_loads
        return beam.beam_search(problem, bw=bw).station_loads

    forward = build(times, succ)
    if not backward:
        return forward
    rtimes, rsucc = rules.reverse(times, succ)
    stations = rules.from_reversed(build(rtimes, rsucc), len(times))
    record.update(m_forward=len(forward), m_backward=len(stations))
    return forward if len(forward) <= len(stations) else stations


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

    model_b = args.model == "B" if args.alg in CONSTRUCTION else None
    if args.alg in LOCAL_SEARCH:
        model_b = args.init == "beam" and args.init_model == "B"
    if args.backward and not model_b:
        raise ValueError(
            "--backward needs model B: --alg greedy|beam --model B, or "
            "--init beam --init-model B"
        )

    if args.alg == "grasp":
        if args.model != "A":
            raise ValueError("--alg grasp runs on model A")
        problem_a = construct_task.Problem(*data)
        improve = None if args.ls == "none" else model_c_descent(args.ls, problem_a)
        start = time.perf_counter()
        # Every append ties at increment 0, so the candidate list is every
        # fitting task whatever alpha is: random maximal-load construction
        built_a = alg.grasp(problem_a, args.budget, local_search=improve)
        elapsed = time.perf_counter() - start
        stations = built_a.station_loads
        m = built_a.objective_value()
        record["model"] = "A"
    elif args.alg == "ig":
        if args.model != "B":
            raise ValueError("--alg ig needs --model B (window destruction)")
        problem_ig = construct_load.Problem(*data)
        start = time.perf_counter()
        best = greedy.iterated_greedy(problem_ig, args.iters, args.frac)
        elapsed = time.perf_counter() - start
        stations = best.station_loads
        m = best.objective_value()
        record.update(model="B", iters=args.iters, frac=args.frac)
    elif args.alg in CONSTRUCTION and args.model == "B":
        start = time.perf_counter()
        bw = None if args.alg == "greedy" else args.bw
        stations = model_b_stations(data, bw, args.backward, record)
        elapsed = time.perf_counter() - start
        m = len(stations)
        record["model"] = "B"
    elif args.alg in CONSTRUCTION:
        problem_a = construct_task.Problem(*data)
        start = time.perf_counter()
        if args.alg == "greedy":
            built_a = greedy.greedy_construction(problem_a)
        else:
            built_a = beam.beam_search(problem_a, bw=args.bw)
        elapsed = time.perf_counter() - start
        stations = built_a.station_loads
        m = built_a.objective_value()
        record["model"] = "A"
    else:
        problem = ls_salbp1.Problem(*data)
        start = time.perf_counter()
        if args.init == "beam" and args.init_model == "B":
            # bw=1: the greedy, same solution as the beam without its copies
            bw = None if args.init_bw == 1 else args.init_bw
            start_b = model_b_stations(data, bw, args.backward, record)
            solution = problem.solution_from_stations(start_b)
        elif args.init == "beam":
            start_a = beam.beam_search(construct_task.Problem(*data), bw=args.init_bw)
            solution = problem.solution_from_stations(start_a.station_loads)
        elif args.init == "heuristic":
            solution = problem.heuristic_solution()
        else:
            solution = problem.random_solution()
        record["init_time_s"] = round(time.perf_counter() - start, 6)
        init_m = len(solution.loads)
        errors = feasibility_errors(problem, solution.stations())
        assert not errors, (path, "initial solution", errors)

        start = time.perf_counter()
        init_temp = args.temp_scale * instance.cycle**2
        if args.alg == "vnd":
            solution = vns.vns_fi(problem, solution)
        elif args.alg == "sa-sub":
            solution = sa.sa_sub(problem, solution, args.budget, init_temp)
        elif args.alg == "ils":
            # Kicks from all moves (uniform, mostly swaps) or from shifts only
            shift = problem.local_neighbourhood().shift
            kicks = shift if args.kick == "shift" else None
            solution = ils.ils(
                problem, solution, args.budget, problem.n, perturbation=kicks
            )
        elif args.alg == "bi":
            solution = alg.best_improvement(problem, solution)
        elif args.alg == "fi":
            solution = alg.first_improvement(problem, solution)
        elif args.alg == "rls":
            solution = alg.rls(problem, solution, args.budget)
        else:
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
        choices=[*CONSTRUCTION, *RUIN_RECREATE, *MULTI_START, *LOCAL_SEARCH],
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
        "--frac",
        type=float,
        default=0.5,
        help="fraction of the stations destroyed per iteration (ig)",
    )
    parser.add_argument(
        "--init",
        choices=["beam", "random", "heuristic"],
        default="beam",
        help="start of the local search: beam of model A or B (--init-model), "
        "random construction or model C's priority-rule heuristic_solution",
    )
    parser.add_argument(
        "--init-model",
        choices=["A", "B"],
        default="A",
        help="model of the beam start (--init beam); B with --init-bw 1 is Hoffmann",
    )
    parser.add_argument(
        "--init-bw", type=int, default=1, help="beam width of the start (--init beam)"
    )
    parser.add_argument(
        "--backward",
        action="store_true",
        help="model B (greedy, beam or start): also run on the reversed instance "
        "and keep the better direction; config label gets 'fb'",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=1.0,
        help="seconds per instance (grasp, rls, sa, sa-sub, ils)",
    )
    parser.add_argument(
        "--temp-scale",
        type=float,
        default=0.05,
        help="sa/sa-sub initial temperature as a fraction of cycle**2",
    )
    parser.add_argument(
        "--ls",
        choices=["none", "fi", "vnd"],
        default="none",
        help="grasp: model C local search after each construction (first "
        "improvement or variable neighbourhood descent)",
    )
    parser.add_argument(
        "--kick",
        choices=["all", "shift"],
        default="all",
        help="ils perturbation moves: uniform over all moves (mostly swaps) or "
        "shifts only",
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
