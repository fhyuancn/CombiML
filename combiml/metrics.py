from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

# True = larger is better; False = smaller is better. PBIAS and alpha are
# judged by closeness to their ideal (0 and 1) — see score_for_ranking.
HIGHER_IS_BETTER = {"R2": True, "NSE": True, "KGE": True, "r": True,
                    "RMSE": False, "MAE": False, "MAPE": False,
                    "PBIAS": False, "alpha": False}
IDEAL = {"PBIAS": 0.0, "alpha": 1.0}

DESCRIPTIONS = {
    "R2":    "Coefficient of determination (1 = perfect; can be negative)",
    "RMSE":  "Root mean squared error, target units (0 = perfect)",
    "MAE":   "Mean absolute error, target units (0 = perfect)",
    "NSE":   "Nash-Sutcliffe efficiency (1 = perfect; 0 = as good as the mean)",
    "KGE":   "Kling-Gupta efficiency (1 = perfect; > -0.41 beats the mean)",
    "r":     "Pearson correlation (1 = perfect)",
    "PBIAS": "Percent bias of the total, % (0 = unbiased; + = over-prediction)",
    "alpha": "Variability ratio sd(pred)/sd(obs) (1 = ideal; >1 too variable)",
    "MAPE":  "Mean absolute percentage error, % (unstable when obs near 0)",
}


def _clean(o, p):
    o = np.asarray(o, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    m = np.isfinite(o) & np.isfinite(p)
    return o[m], p[m]


def rmse(o, p): o, p = _clean(o, p); return float(np.sqrt(np.mean((o - p) ** 2)))
def mae(o, p): o, p = _clean(o, p); return float(np.mean(np.abs(o - p)))


def r2(o, p):
    o, p = _clean(o, p)
    ss = np.sum((o - o.mean()) ** 2)
    return float(1 - np.sum((o - p) ** 2) / ss) if ss > 0 else np.nan


nse = r2   # identical formula; reported under both names by convention


def pearson(o, p):
    o, p = _clean(o, p)
    if o.std() == 0 or p.std() == 0:
        return np.nan
    return float(np.corrcoef(o, p)[0, 1])


def alpha(o, p):
    o, p = _clean(o, p)
    return float(p.std() / o.std()) if o.std() > 0 else np.nan


def kge(o, p):
    o, p = _clean(o, p)
    r = pearson(o, p)
    a = alpha(o, p)
    b = p.mean() / o.mean() if o.mean() != 0 else np.nan
    if not np.isfinite([r, a, b]).all():
        return np.nan
    return float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


def pbias(o, p):
    o, p = _clean(o, p)
    s = np.sum(o)
    return float(100 * np.sum(p - o) / s) if s != 0 else np.nan


def mape(o, p):
    o, p = _clean(o, p)
    m = np.abs(o) > 1e-9
    return float(100 * np.mean(np.abs((o[m] - p[m]) / o[m]))) if m.any() else np.nan


FUNCS = {"R2": r2, "RMSE": rmse, "MAE": mae, "NSE": nse, "KGE": kge,
         "r": pearson, "PBIAS": pbias, "alpha": alpha, "MAPE": mape}


def compute(o, p, names: Iterable[str]) -> Dict[str, float]:
    return {n: FUNCS[n](o, p) for n in names if n in FUNCS}


def score_for_ranking(value: float, metric: str) -> float:
    """Convert a metric value into 'larger is better' for sorting/tuning."""
    if value is None or not np.isfinite(value):
        return -np.inf
    if metric in IDEAL:
        return -abs(value - IDEAL[metric])
    return value if HIGHER_IS_BETTER[metric] else -value
