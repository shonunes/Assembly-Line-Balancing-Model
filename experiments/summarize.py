"""Summarise runner output as a Markdown table, one row per configuration.

Reference bounds come from the supplementary results of Morrison, Sewell and
Jacobson (2014), who ran BB&R on all Otto et al. (2013) data sets (sheets Small,
Medium, Large and Huge). Reading them needs openpyxl, which is not a project
dependency:

    uv run --with openpyxl python experiments/summarize.py results/*.jsonl \
        --bounds instances/SALBP_otto/BBR-results-MSJ2014.xlsx

For the Scholl (1993) set, --bounds takes instead the CSV written by
instances/SALBP_scholl/convert.py from Scholl's `SALBP data sets.xlsx`
(no openpyxl needed):

    uv run python experiments/summarize.py results/scholl-*.jsonl \
        --bounds instances/SALBP_scholl/scholl-salome.csv

Columns with --bounds (UB = best known solution, LB = best known lower bound;
LB == UB when the optimum is proven):
    =Opt        m equals a proven optimum (out of the instances with one)
    <=UB, <UB   m at or below the best known solution / strictly better
    m-UB, m-LB  average and maximum deviation in stations
    dm avg      stations removed by local search (init_m - m); "-" for
                constructive configurations
Without --bounds only LB1 = ceil(sum(t) / c) is used as the reference.
A configuration whose runs span several sizes n also gets a row "all".
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

BBR_SHEETS = ("Small", "Medium", "Large", "Huge")


def read_bbr_bounds(path: Path) -> dict[str, tuple[int, int]]:
    """Map instance name -> (LB, UB) from the BB&R results workbook.

    Column `Optimal?` is 2 when the Hoffmann heuristic already met the lower
    bound, 1 when BB&R proved optimality and 0 when the instance is unsolved.
    For unsolved instances LB is the best of the previous (SALOME) bound, LB1-3
    and the bin-packing bound. Some instances appear twice (two runs); their
    bounds are combined.
    """
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True)
    bounds: dict[str, tuple[int, int]] = {}
    for sheet in BBR_SHEETS:
        rows = workbook[sheet].iter_rows(values_only=True)
        header = [str(c).strip() if c else "" for c in next(rows)]
        col = {name: i for i, name in enumerate(header) if name}
        old_lb = col["Salome LB"] if "Salome LB" in col else col["Previous LB"]
        lb_cols = [old_lb, col["LB1,2,3"], col["BPLB"]]
        for row in rows:
            name = str(row[0] or "").strip()
            if not name.startswith("instance"):
                continue
            ub = int(row[col["UB"]])
            if row[col["Optimal?"]]:
                lb = ub
            else:
                lb = max(int(row[c]) for c in lb_cols if row[c] is not None)
            if name in bounds:
                lb, ub = max(lb, bounds[name][0]), min(ub, bounds[name][1])
            assert lb <= ub, (name, lb, ub)
            bounds[name] = (lb, ub)
    return bounds


def read_scholl_bounds(path: Path) -> dict[str, tuple[int, int]]:
    """Map instance name -> (LB, UB) from the Scholl reference CSV.

    `m_star` is the known optimum from the workbook, used as LB = UB; it is
    missing only where no optimum is known there (Wee-mag c=47, given as
    [32,33]), and then LB, UB are SALOME's bounds after 3600 s.
    """
    bounds: dict[str, tuple[int, int]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            lb, ub = int(row["lb"]), int(row["ub"])
            if row["m_star"]:
                m_star = int(row["m_star"])
                assert lb <= m_star <= ub, (row["file"], lb, m_star, ub)
                lb = ub = m_star
            bounds[Path(row["file"]).stem] = (lb, ub)
    return bounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", nargs="+", type=Path, help="runner .jsonl files")
    parser.add_argument(
        "--bounds",
        type=Path,
        help="BB&R results workbook (.xlsx) or Scholl reference CSV (.csv)",
    )
    args = parser.parse_args()

    bounds: dict[str, tuple[int, int]] = {}
    if args.bounds and args.bounds.suffix == ".csv":
        bounds = read_scholl_bounds(args.bounds)
    elif args.bounds:
        bounds = read_bbr_bounds(args.bounds)

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for path in args.results:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                # Lines written before the runner had "config" are beam runs
                label = r.get("config") or f"{r['alg']} bw={r['bw']}"
                groups[(r["n"], label, r["python"])].append(r)

    if bounds:
        print(
            "| n | config | python | inst | =Opt | <=UB | <UB | m-UB avg | m-UB max "
            "| m-LB avg | m-LB max | dm avg | time avg | time total |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    else:
        print(
            "| n | config | python | inst | =LB1 | m-LB1 avg | m-LB1 max "
            "| dm avg | time avg | time total |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|")

    # One row per (n, config, python), then a row "all" per (config, python)
    # whose runs span several sizes (e.g. the Scholl set as a whole)
    rows = sorted(groups.items())
    totals: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    sizes: dict[tuple[str, str], int] = defaultdict(int)
    for (n, label, python), runs in rows:
        totals[(label, python)].extend(runs)
        sizes[(label, python)] += 1
    for (n, label, python), runs in rows:
        print(row(str(n), label, python, runs, bounds))
    for (label, python), runs in sorted(totals.items()):
        if sizes[(label, python)] > 1:
            print(row("all", label, python, runs, bounds))


def row(
    n: str,
    label: str,
    python: str,
    runs: list[dict[str, Any]],
    bounds: dict[str, tuple[int, int]],
) -> str:
    times = [r["time_s"] for r in runs]
    timing = f"{mean(times) * 1000:.1f} ms | {sum(times):.1f} s"
    if "init_m" in runs[0]:
        timing = f"{mean(r['init_m'] - r['m'] for r in runs):.3f} | {timing}"
    else:
        timing = f"- | {timing}"
    config = f"| {n} | {label} | {python} | {len(runs)}"
    if bounds:
        missing = [r["instance"] for r in runs if r["instance"] not in bounds]
        assert not missing, f"no reference bounds for {missing[:5]}"
        ref = [(r["m"], *bounds[r["instance"]]) for r in runs]
        proven = [m for m, lb, ub in ref if lb == ub]
        opt = sum(m == lb for m, lb, ub in ref if lb == ub)
        dev_ub = [m - ub for m, _, ub in ref]
        dev_lb = [m - lb for m, lb, _ in ref]
        assert min(dev_lb) >= 0, "a solution beats a lower bound"
        return (
            f"{config} | {opt}/{len(proven)} | {sum(d <= 0 for d in dev_ub)} "
            f"| {sum(d < 0 for d in dev_ub)} | {mean(dev_ub):.3f} "
            f"| {max(dev_ub)} | {mean(dev_lb):.3f} | {max(dev_lb)} | {timing} |"
        )
    gap = [r["m"] - math.ceil(r["sum_times"] / r["cycle"]) for r in runs]
    return f"{config} | {gap.count(0)} | {mean(gap):.3f} | {max(gap)} | {timing} |"


if __name__ == "__main__":
    main()
