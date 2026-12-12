"""Command-line entry point (`uv run salbp1 <instance.alb>`)."""

from __future__ import annotations

import argparse
import logging
import sys

import roar_net_api.algorithms as alg

from salbp.models.construct_task import Problem
from salbp.validate import feasibility_errors


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        stream=sys.stderr, level="INFO", format="%(levelname)s;%(asctime)s;%(message)s"
    )

    argparser = argparse.ArgumentParser(description="Solve SALBP-1 Instance")
    argparser.add_argument(
        "input_file", type=str, help="Path to the input instance file"
    )
    argparser.add_argument("--bw", type=int, default=1000, help="Beam width")
    args = argparser.parse_args(argv)

    with open(args.input_file) as f:
        problem = Problem.from_textio(f)

    solution = problem.empty_solution()
    print(solution)

    beam_solution = alg.beam_search(problem, solution, bw=args.bw)
    errors = feasibility_errors(problem, beam_solution.station_loads)
    assert not errors, errors
    print(beam_solution)
    print(beam_solution.objective_value())


if __name__ == "__main__":
    main()
