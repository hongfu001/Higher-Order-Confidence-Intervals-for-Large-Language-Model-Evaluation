"""Reproduce the GSM8K quantization row in Table 2."""

import numpy as np

from common.experiment import latex_row, measure, options, write_table
from dataset.gsm8k import load_groups


def main():
    args = options(__doc__)
    quantized_gain, result = measure(load_groups(), args.reps, np.random.default_rng(args.seed))
    # U = -L and loss = -gain; the upper bound has the same coverage and shortfall.
    row = latex_row("GSM8K", -quantized_gain, result)
    write_table("Table 2: one-sided upper bounds on the GSM8K quantization loss",
                [row], args.out, "table2_gsm8k.tex")


if __name__ == "__main__":
    main()
