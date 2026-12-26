"""Reproduce the two-model simulation results in Table 1."""

import numpy as np

from common.experiment import latex_row, measure, options, write_table
from dataset.settings import SETTINGS


def main():
    args = options(__doc__)
    rng = np.random.default_rng(args.seed)
    rows = []
    for label, groups in SETTINGS:
        gain, result = measure(groups, args.reps, rng)
        rows.append(latex_row(label, gain, result))
    write_table("Table 1: one-sided lower bounds on the gain of the stronger model",
                rows, args.out, "table1.tex")


if __name__ == "__main__":
    main()
