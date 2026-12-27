"""Load the GSM8K profiles used to reproduce the published Table 2 row.

Each model file has one JSON object per GSM8K problem:

    {"doc_id": 0, "correct": [1, 0, 1, ...]}

`correct` is the strict-match exact-match bit for seeds 1 through 14, in
that order. The raw dumps are named seed1.jsonl … seed14.jsonl; there is
no seed0 file.
"""

import json
from collections import Counter
from pathlib import Path

DIR = Path(__file__).parent
FULL = DIR / "Qwen3.5-9B.jsonl"
QUANT = DIR / "Qwen3.5-9B-quantized.w4a16.jsonl"
SEEDS = tuple(range(1, 15))
N_PROBLEMS = 1319


def _load(path):
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            bits = record["correct"]
            if (
                record["doc_id"] != len(rows)
                or len(bits) != len(SEEDS)
                or any(bit not in (0, 1) for bit in bits)
            ):
                raise ValueError(f"{path}: invalid row on line {line_no}")
            rows.append(bits)
    if len(rows) != N_PROBLEMS:
        raise ValueError(f"{path}: expected {N_PROBLEMS} problems, found {len(rows)}")
    return rows


def load_groups():
    full = _load(FULL)
    quant = _load(QUANT)
    counts = Counter((sum(full_bits), sum(quant_bits)) for full_bits, quant_bits in zip(full, quant))
    n_seeds = len(SEEDS)
    return tuple(
        (size, round(full_count / n_seeds, 12), round(quant_count / n_seeds, 12))
        for (full_count, quant_count), size in sorted(counts.items())
    )
