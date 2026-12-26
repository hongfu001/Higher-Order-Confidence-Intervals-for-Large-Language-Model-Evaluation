# Real-data application: Table 2, GSM8K

Install the requirements from `../requirements.txt`. From this directory,
run:

```sh
python3 main.py --out results
```

The script prints the LaTeX row and writes `results/table2_gsm8k.tex`. It
needs no model inference, other benchmark data, or code from `simulation/`.

`dataset/` contains the data and profile loader, `algorithm/` implements HOCI
and the baselines, and `common/` runs the Monte Carlo experiment.

## Data provenance

`dataset/gsm8k_strict_match.json` contains 1,319 rows of
`[doc_id, full_precision_correct_count, quantized_correct_count]`. Counts
come from `strict-match` exact-match scores for seeds 1–14 of Qwen3.5-9B and
Qwen3.5-9B-quantized.w4a16. Dividing by 14 gives the per-problem Bernoulli
probabilities. The model outputs and question text are not included.

This configuration matches the printed GSM8K row (e.g., 4.39 pp fitted loss
and 94.89% HOCI coverage). Appendix C.4 instead describes `flexible-extract`
and using ten runs to fit the profiles with four held out for interval
matrices. This package reproduces the printed row; it does not reproduce
the held-out interval matrices.
