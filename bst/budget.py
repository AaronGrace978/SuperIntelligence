"""Back-of-envelope arithmetic. This is NOT a VRAM or throughput benchmark."""
from __future__ import annotations

from .stats import wilson_interval

GIB = 2**30


def budget(n_families=500, ratios=(0.64, 0.16, 0.20), k=4, tokens_per_response=1200) -> dict:
    n_train = round(n_families * ratios[0])
    out = {
        "task_split_total": n_families,
        "split": {"train": n_train, "dev": round(n_families * ratios[1]),
                  "test": n_families - n_train - round(n_families * ratios[1])},
        "candidates_per_round": n_train * k,
        "output_tokens_per_round": n_train * k * tokens_per_response,
        "original_400_by_8_candidates": 400 * 8,
        "raw_weight_gib": {f"{p}B": {"4bit": round(p * 1e9 * 0.5 / GIB, 2), "bf16": round(p * 1e9 * 2 / GIB, 2)}
                           for p in (3, 7, 14)},
        "wilson95_50_of_100": [round(x * 100, 1) for x in wilson_interval(50, 100)],
        "smallest_score_increment_on_100_tasks_pct": 1,
        "raw_storage_ten_7B_bf16_snapshots_gib": round(10 * 7e9 * 2 / GIB, 2),
        "note": "raw weight size excludes activations, logits, optimizer/adapter state, KV cache, fragmentation",
    }
    return out
