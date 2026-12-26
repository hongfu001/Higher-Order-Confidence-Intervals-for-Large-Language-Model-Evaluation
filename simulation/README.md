# Synthetic studies: Table 1

Install the requirements from `../requirements.txt`. From this directory,
run:

```sh
python3 main.py --out results
```

The script prints the four LaTeX rows and writes `results/table1.tex`. No
real-data files or code are needed.

`dataset/` defines the four synthetic settings, `algorithm/` implements
HOCI and the baselines, and `common/` runs the Monte Carlo experiment.
