"""Load the GSM8K profiles used to reproduce the published Table 2 row."""

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).with_name("gsm8k_strict_match.json")


def load_groups():
    with DATA.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if (dataset["benchmark"], dataset["filter"], dataset["metric"]) != (
        "GSM8K", "strict-match", "exact_match"
    ):
        raise ValueError(f"{DATA}: expected GSM8K strict-match exact-match scores")
    rows = dataset["rows"]
    seeds = dataset["seeds"]
    if len(rows) != 1319 or seeds != list(range(1, 15)):
        raise ValueError(f"{DATA}: expected 1,319 problems and seeds 1–14")
    counts = Counter()
    for expected_id, (doc_id, full, quant) in enumerate(rows):
        if doc_id != expected_id or not (0 <= full <= len(seeds) and 0 <= quant <= len(seeds)):
            raise ValueError(f"{DATA}: invalid row for problem {expected_id}")
        counts[full, quant] += 1
    return tuple(
        (size, round(full / len(seeds), 12), round(quant / len(seeds), 12))
        for (full, quant), size in sorted(counts.items())
    )
