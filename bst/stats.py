"""Small-sample statistics for evaluation gating (stdlib only)."""
from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value against p=0.5."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2**n for i in range(n + 1)]
    observed = pmf[k]
    return min(1.0, sum(x for x in pmf if x <= observed * (1 + 1e-12)))


def mcnemar_exact(wins: int, losses: int) -> float:
    """Exact McNemar test on discordant pairs (candidate-only vs incumbent-only passes)."""
    return binom_two_sided_p(wins, wins + losses)


def paired_compare(incumbent: dict[str, bool], candidate: dict[str, bool]) -> dict:
    """Per-task paired comparison. Both dicts must cover the same task ids."""
    if set(incumbent) != set(candidate):
        raise ValueError("paired comparison requires identical task sets")
    wins = sorted(t for t in incumbent if candidate[t] and not incumbent[t])
    losses = sorted(t for t in incumbent if incumbent[t] and not candidate[t])
    n = len(incumbent)
    inc_pass = sum(incumbent.values())
    cand_pass = sum(candidate.values())
    return {
        "n_tasks": n,
        "incumbent_pass": inc_pass,
        "candidate_pass": cand_pass,
        "wins": len(wins),
        "losses": len(losses),
        "ties": n - len(wins) - len(losses),
        "win_tasks": wins,
        "loss_tasks": losses,
        "p_value": mcnemar_exact(len(wins), len(losses)),
        "incumbent_wilson95": wilson_interval(inc_pass, n),
        "candidate_wilson95": wilson_interval(cand_pass, n),
    }
