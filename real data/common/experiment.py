"""Full Monte Carlo and paper-row formatting for the two reproduced tables."""

import argparse
import math
from pathlib import Path

import numpy as np

from algorithm import baselines, hoci

from .sampling import count_design, followup_law, gain, primary_count

METHODS = ("Pooled", "Armwise", "VarAdapt", "HOCI")
ALPHA = 0.05


def measure(groups, reps, rng):
    """Return the gain and each method's coverage, shortfall and Monte Carlo SEs."""
    n = sum(size for size, _, _ in groups)
    t = math.ceil(math.sqrt(n))
    theta = gain(groups)
    primary = primary_count(groups)
    values, probs = followup_law(groups)
    h, g, q = values.T
    budget, f1, f0 = count_design(groups, t)
    pooled_endpoints = 2 * baselines.monotone_lower(2 * budget, ALPHA) - 1
    arm_endpoints = baselines.monotone_lower(budget, ALPHA / 2)

    s = rng.choice(len(primary), size=reps, p=primary) - n
    jitter = rng.uniform(-0.5, 0.5, size=reps)
    counts = rng.multinomial(t, probs, size=reps).astype(float)
    hoci_lower = hoci.lower_bound(s, jitter, counts, h, g, n, t, ALPHA)
    var_adapt = baselines.variance_adaptive(s, counts, q, n, t, ALPHA)
    x1 = rng.choice(len(f1), size=reps, p=f1)
    x0 = rng.choice(len(f0), size=reps, p=f0)
    pooled = pooled_endpoints[x1 + x0]
    armwise = arm_endpoints[x1] + arm_endpoints[x0] - 1

    result = {}
    for method, lower in zip(METHODS, (pooled, armwise, var_adapt, hoci_lower)):
        cover = float((lower <= theta + 1e-12).mean())
        result[method] = (
            cover,
            math.sqrt(cover * (1 - cover) / reps),
            theta - lower.mean(),
            lower.std(ddof=1) / math.sqrt(reps),
        )
    return theta, result


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--reps", type=int, default=10_000, help="Monte Carlo replications (default: 10000)")
    parser.add_argument("--seed", type=int, default=0, help="Monte Carlo seed (default: 0)")
    parser.add_argument("--out", type=Path, help="optionally save the LaTeX table rows to this directory")
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("--reps must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def write_table(label, rows, out, filename):
    lines = [
        f"% {label}; methods in each block: " + ", ".join(METHODS),
        "% LaTeX rows: label & coverage (%) x4 & shortfall (pp) x4 & true value (pp)",
        *rows,
    ]
    text = "\n".join(lines) + "\n"
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / filename).write_text(text, encoding="utf-8")
    print(text, end="")


def latex_row(label, true_value, result):
    shortfalls = [result[method][2] for method in METHODS]
    best, second = sorted(range(len(METHODS)), key=shortfalls.__getitem__)[:2]
    cells = [f"{label}"]
    for method in METHODS:
        value, se, _, _ = result[method]
        cells.append(fr"\({100 * value:.2f}_{{{100 * se:.2f}}}\)")
    for i, method in enumerate(METHODS):
        _, _, value, se = result[method]
        body = f"{100 * value:.2f}"
        if i == best:
            body = fr"\mathbf{{{body}}}"
        elif i == second:
            body = fr"\underline{{{body}}}"
        cells.append(fr"\({body}_{{{100 * se:.2f}}}\)")
    cells.append(f"{100 * true_value:.2f}")
    return " & ".join(cells) + r" \\"
