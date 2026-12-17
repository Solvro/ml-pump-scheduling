"""Statystyka benchmarku: przedziały ufności bootstrap i porównania parami na tych samych dobach.

Zalecenia jak w Agarwal i in. (2021), *Deep RL at the Edge of the Statistical Precipice*: zamiast
samych średnich podajemy przedziały ufności, a metody porównujemy parami na wspólnych dobach.
"""

from __future__ import annotations

import numpy as np

N_BOOTSTRAP = 10_000
SEED = 0


def bootstrap_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """95% przedział ufności średniej metodą percentylową (losowanie dób ze zwracaniem)."""
    x = np.asarray(values, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1 or np.all(x == x[0]):
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, x.size, (N_BOOTSTRAP, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_comparison(a: np.ndarray, b: np.ndarray, lower_is_better: bool = True) -> dict[str, float]:
    """Porównanie metody A z B na tych samych dobach.

    Zwraca średnią różnicę A − B z 95% przedziałem ufności i prawdopodobieństwo poprawy:
    odsetek dób, na których A jest lepsza od B (remis liczy się jako pół).
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    diff = a - b
    better = diff < 0 if lower_is_better else diff > 0
    lo, hi = bootstrap_ci(diff)
    return {
        "mean_diff": float(diff.mean()) if diff.size else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
        "p_better": float((better.sum() + 0.5 * (diff == 0).sum()) / diff.size) if diff.size else float("nan"),
        "days": int(diff.size),
    }
