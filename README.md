# Higher-Order Confidence Intervals for Large Language Model Evaluation

Code for [Higher-Order Confidence Intervals for Large Language Model Evaluation](https://arxiv.org/abs/2612.40927)
by Hongfu Gao, Yiming Liu, and Wang Zhou.

Reproduces [Table 1](simulation/README.md) and the [GSM8K row of Table 2](real%20data/README.md)
using `strict-match` scores. No model inference or dataset download is required.

## Reproduce

```sh
python3 -m pip install -r requirements.txt
(cd simulation && python3 main.py --out results)
(cd "real data" && python3 main.py --out results)
```

## Citation

```bibtex
@misc{gao2026higherorderconfidenceintervalslarge,
  title={Higher-Order Confidence Intervals for Large Language Model Evaluation},
  author={Hongfu Gao and Yiming Liu and Wang Zhou},
  year={2026},
  eprint={2612.40927},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.40927},
}
```
