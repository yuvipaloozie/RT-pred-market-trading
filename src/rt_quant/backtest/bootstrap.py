"""Statistical inference: movie-clustered block bootstrap and logistic calibration MLE."""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence, Tuple, TypeVar

T = TypeVar("T")


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_logistic_calibration(
    probs: Sequence[float],
    outcomes: Sequence[int],
    max_iter: int = 50,
) -> Tuple[float, float]:
    """Fit logit(P(Y=1)) = alpha + beta * logit(p_mkt) via Newton-Raphson MLE."""
    xs = [logit(p) for p in probs]
    a, b = 0.0, 1.0
    for _ in range(max_iter):
        g0 = g1 = h00 = h01 = h11 = 0.0
        for x, y in zip(xs, outcomes):
            q = sigmoid(a + b * x)
            w = max(q * (1.0 - q), 1e-9)
            r = y - q
            g0 += r
            g1 += r * x
            h00 += w
            h01 += w * x
            h11 += w * x * x
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if abs(da) < 1e-7 and abs(db) < 1e-7:
            break
    return a, b


def movie_clustered_bootstrap(
    event_groups: Dict[str, List[T]],
    stat_fn: Callable[[Dict[str, List[T]]], float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Resample entire movie events with replacement to respect comonotonic strike ladders."""
    rng = random.Random(seed)
    keys = list(event_groups.keys())
    n = len(keys)
    point = stat_fn(event_groups)
    if n < 3:
        return {"point": point, "ci_low": point, "ci_high": point, "p_val": 1.0}

    boots: List[float] = []
    for _ in range(n_boot):
        sampled = {f"{k}__{i}": event_groups[k] for i, k in enumerate(rng.choices(keys, k=n))}
        boots.append(stat_fn(sampled))
    boots.sort()

    def _q(q: float) -> float:
        pos = q * (len(boots) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return boots[lo] if lo == hi else boots[lo] + (pos - lo) * (boots[hi] - boots[lo])

    frac_neg = sum(1 for v in boots if v <= 0.0) / len(boots)
    frac_pos = sum(1 for v in boots if v >= 0.0) / len(boots)
    return {
        "point": point,
        "ci_low": _q(0.025),
        "ci_high": _q(0.975),
        "p_val": min(1.0, 2.0 * min(frac_neg, frac_pos)),
    }
