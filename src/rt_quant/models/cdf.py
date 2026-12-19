"""Market-implied survival function and expected RT score extraction from strike ladders."""

from __future__ import annotations

from typing import Sequence, Tuple


def count_monotonicity_violations(
    ladder: Sequence[Tuple[float, float]],
    tolerance: float = 0.02,
) -> Tuple[int, int]:
    """Count adjacent strike pairs where P(S > K_{i+1}) > P(S > K_i) + tolerance."""
    ordered = sorted(ladder, key=lambda x: x[0])
    violations = 0
    pairs = max(0, len(ordered) - 1)
    for i in range(pairs):
        if ordered[i + 1][1] > ordered[i][1] + tolerance:
            violations += 1
    return violations, pairs


def implied_expected_score(ladder: Sequence[Tuple[float, float]]) -> float:
    """Integrate survival function E[S] = integral_0^100 P(S > s) ds via trapezoidal rule."""
    if not ladder:
        raise ValueError("Strike ladder cannot be empty")
    ordered = sorted(ladder, key=lambda x: x[0])
    pts = [(0.0, 1.0)] + [(float(k), min(max(float(p), 0.0), 1.0)) for k, p in ordered] + [(100.0, 0.0)]
    total = 0.0
    for i in range(len(pts) - 1):
        dk = pts[i + 1][0] - pts[i][0]
        total += 0.5 * (pts[i][1] + pts[i + 1][1]) * dk
    return total
