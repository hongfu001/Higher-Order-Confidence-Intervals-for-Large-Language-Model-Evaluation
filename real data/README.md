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
