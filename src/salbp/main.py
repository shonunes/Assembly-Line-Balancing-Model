"""Command-line entry point (`uv run salbp1 <instance.alb>`).

Runs one example of each model with the algorithms it targets, checks every
solution and prints the number of stations found by each:

- model A (task-by-task construction): greedy construction, beam search and
  GRASP (random maximal-load constructions for --budget seconds);
- model B (station-load construction): greedy construction, beam search
  forward and backward (on the reversed instance), and iterated greedy with
  window destruction;
- model C (shift/swap local search): its random solution and its heuristic
  solution (priority rule {T, LP, 1/5} of Otto & Otto 2014, forward and
  backward), then, from the random one, best and first improvement, randomised
  local search, simulated annealing (all on the joint neighbourhood), simulated
  annealing with shift or swap chosen with probability 1/2 per proposal,
  iterated local search and variable neighbourhood descent (shift, then swap).
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections.abc import Sequence

import roar_net_api.algorithms as alg

from salbp import rules
from salbp.algorithms import beam, greedy, ils, sa, vns
from salbp.instance import Instance
from salbp.models import construct_load, construct_task, ls_salbp1
from salbp.validate import InstanceData, feasibility_errors


def report(
    problem: InstanceData,
    label: str,
    stations: Sequence[Sequence[int]],
    start: float,
) -> None:
    """Check a solution and print its number of stations and the time taken."""
    elapsed = time.perf_counter() - start
    errors = feasibility_errors(problem, stations)
    assert not errors, (label, errors)
    print(f"{label}: m = {len(stations)}  ({elapsed:.3f} s)")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        stream=sys.stderr, level="INFO", format="%(levelname)s;%(asctime)s;%(message)s"
    )

    argparser = argparse.ArgumentParser(description="Solve a SALBP-1 instance")
    argparser.add_argument("input_file", help="path to the .alb instance file")
    argparser.add_argument("--bw", type=int, default=10, help="beam width")
    argparser.add_argument(
        "--iters", type=int, default=100, help="iterated greedy iterations"
    )
    argparser.add_argument(
        "--frac",
        type=float,
        default=0.5,
        help="fraction of the stations destroyed per iterated greedy iteration",
    )
    argparser.add_argument(
        "--budget",
        type=float,
        default=1.0,
        help="seconds for grasp, rls, sa, sa-sub and ils",
    )
    argparser.add_argument(
        "--temp-scale",
        type=float,
        default=0.05,
        help="sa/sa-sub initial temperature as a fraction of cycle**2",
    )
    argparser.add_argument("--seed", type=int, default=0, help="random seed")
    args = argparser.parse_args(argv)

    with open(args.input_file) as f:
        instance = Instance.from_textio(f)
    data = (instance.cycle, instance.times, instance.succ)
    random.seed(args.seed)
    best: list[list[int]] = []

    def keep(stations: list[list[int]]) -> None:
        nonlocal best
        if not best or len(stations) < len(best):
            best = stations

    problem_a = construct_task.Problem(*data)
    start = time.perf_counter()
    greedy_a = greedy.greedy_construction(problem_a)
    report(problem_a, "model A greedy", greedy_a.station_loads, start)
    keep(greedy_a.station_loads)
    start = time.perf_counter()
    beam_a = beam.beam_search(problem_a, bw=args.bw)
    report(problem_a, f"model A beam bw={args.bw}", beam_a.station_loads, start)
    keep(beam_a.station_loads)
    start = time.perf_counter()
    grasp_a = alg.grasp(problem_a, args.budget)
    report(problem_a, "model A grasp", grasp_a.station_loads, start)
    keep(grasp_a.station_loads)

    problem_b = construct_load.Problem(*data)
    start = time.perf_counter()
    greedy_b = greedy.greedy_construction(problem_b)
    report(problem_b, "model B greedy", greedy_b.station_loads, start)
    keep(greedy_b.station_loads)
    start = time.perf_counter()
    beam_b = beam.beam_search(problem_b, bw=args.bw)
    report(problem_b, f"model B beam bw={args.bw}", beam_b.station_loads, start)
    keep(beam_b.station_loads)
    start = time.perf_counter()
    rtimes, rsucc = rules.reverse(instance.times, instance.succ)
    rbeam = beam.beam_search(
        construct_load.Problem(instance.cycle, rtimes, rsucc), bw=args.bw
    )
    backward_b = rules.from_reversed(rbeam.station_loads, len(instance.times))
    report(problem_b, f"model B beam bw={args.bw} backward", backward_b, start)
    keep(backward_b)
    start = time.perf_counter()
    ig_b = greedy.iterated_greedy(problem_b, args.iters, args.frac)
    label = f"model B iterated greedy iters={args.iters} frac={args.frac}"
    report(problem_b, label, ig_b.station_loads, start)
    keep(ig_b.station_loads)

    problem_c = ls_salbp1.Problem(*data)
    start_c = problem_c.random_solution()
    print(f"model C random start: m = {len(start_c.loads)}")
    start = time.perf_counter()
    heuristic_c = problem_c.heuristic_solution()
    report(problem_c, "model C heuristic start", heuristic_c.stations(), start)
    keep(heuristic_c.stations())
    for name in ("bi", "fi", "rls", "sa", "sa-sub", "ils", "vnd"):
        solution = start_c.copy_solution()
        start = time.perf_counter()
        if name == "bi":
            solution = alg.best_improvement(problem_c, solution)
        elif name == "fi":
            solution = alg.first_improvement(problem_c, solution)
        elif name == "rls":
            solution = alg.rls(problem_c, solution, args.budget)
        elif name == "sa-sub":
            init_temp = args.temp_scale * instance.cycle**2
            solution = sa.sa_sub(problem_c, solution, args.budget, init_temp)
        elif name == "ils":
            solution = ils.ils(problem_c, solution, args.budget, problem_c.n)
        elif name == "vnd":
            solution = vns.vns_fi(problem_c, solution)
        else:
            init_temp = args.temp_scale * instance.cycle**2
            solution = alg.sa(problem_c, solution, args.budget, init_temp)
        report(problem_c, f"model C {name}", solution.stations(), start)
        keep(solution.stations())

    print(f"best: m = {len(best)}, stations (0-based tasks): {best}")


if __name__ == "__main__":
    main()
