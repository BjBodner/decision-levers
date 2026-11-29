"""Estimands from the plan: accuracy, Brier, grid ECE (+ null), flip rate, McNemar, paired bootstrap."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats

Probs = dict[str, float]


def average_probs(prob_list: Sequence[Probs]) -> Probs:
    """Arm-level p-bar_i: mean over paraphrases and permutations (probs are keyed by name already)."""
    keys = prob_list[0].keys()
    return {k: float(np.mean([p[k] for p in prob_list])) for k in keys}


def argmax(p: Probs) -> str:
    return max(p, key=p.get)


def gold_prob(p: Probs, gold: str) -> float:
    return p.get(gold, 0.0)


def accuracy(ps: Sequence[Probs], golds: Sequence[str]) -> float:
    return float(np.mean([argmax(p) == g for p, g in zip(ps, golds)]))


def brier(p: Probs, gold: str) -> float:
    return float(sum((v - (1.0 if k == gold else 0.0)) ** 2 for k, v in p.items()))


def mean_brier(ps: Sequence[Probs], golds: Sequence[str]) -> float:
    return float(np.mean([brier(p, g) for p, g in zip(ps, golds)]))


def flip_rate(a: Sequence[Probs], b: Sequence[Probs]) -> float:
    """Share of items whose argmax differs between two arms (A/A: control sent twice)."""
    return float(np.mean([argmax(x) != argmax(y) for x, y in zip(a, b)]))


def ece_grid(ps: Sequence[Probs], golds: Sequence[str], bins: int = 100) -> float:
    """Grid-aware ECE: 100 equal-width bins aligned with Jev's 0.01 grid (bin = round(conf*100)).

    bins=15 gives the conventional version for comparison with other papers.
    """
    conf = np.array([max(p.values()) for p in ps])
    hit = np.array([argmax(p) == g for p, g in zip(ps, golds)], dtype=float)
    if bins == 100:
        b = np.clip(np.rint(conf * 100).astype(int), 0, 100)
    else:
        b = np.minimum((conf * bins).astype(int), bins - 1)
    n = len(ps)
    total = 0.0
    for k in np.unique(b):
        m = b == k
        total += m.sum() / n * abs(hit[m].mean() - conf[m].mean())
    return float(total)


def ece_null(ps: Sequence[Probs], bins: int = 100, draws: int = 1000, seed: int = 0) -> float:
    """Mean ECE when each label is redrawn from the model's own probabilities (TypedBench null)."""
    rng = np.random.default_rng(seed)
    names = [list(p) for p in ps]
    cum = [np.cumsum([p[k] for k in n]) / max(sum(p.values()), 1e-12) for p, n in zip(ps, names)]
    vals = []
    for _ in range(draws):
        golds = [n[min(int(np.searchsorted(c, rng.random())), len(n) - 1)] for n, c in zip(names, cum)]
        vals.append(ece_grid(ps, golds, bins))
    return float(np.mean(vals))


def ece_excess(ps: Sequence[Probs], golds: Sequence[str], bins: int = 100, draws: int = 200) -> float:
    """ECE minus the mean null ECE: what the plan reports as a technique's calibration result."""
    return ece_grid(ps, golds, bins) - ece_null(ps, bins, draws)


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[int, int, float]:
    """Exact McNemar on discordant pairs. Returns (b = A right/B wrong, c = A wrong/B right, p)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    if n10 + n01 == 0:
        return n10, n01, 1.0
    return n10, n01, float(stats.binomtest(n10, n10 + n01, 0.5).pvalue)


def paired_bootstrap(diffs: Sequence[float], level: float = 0.95, resamples: int = 10_000,
                     seed: int = 0) -> tuple[float, float, float]:
    """Mean paired difference with a percentile bootstrap CI over items."""
    d = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(resamples, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def mcnemar_n(delta: float, p_disc: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Plan's power formula: n ~ (z_{1-a/2} + z_power)^2 * p_disc / delta^2."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return math.ceil(z * z * p_disc / (delta * delta))
