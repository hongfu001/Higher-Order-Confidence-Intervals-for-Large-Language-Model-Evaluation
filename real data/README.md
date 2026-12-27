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

`dataset/Qwen3.5-9B.jsonl` and `dataset/Qwen3.5-9B-quantized.w4a16.jsonl`
each have 1,319 lines, one GSM8K problem per line:
`{"doc_id": 0, "correct": [1, 0, ...]}`. `correct` holds the 14
strict-match exact-match bits for seeds 1–14, in that order. The loader
turns each problem's bit counts into the Bernoulli probabilities used by
the Monte Carlo experiment.
