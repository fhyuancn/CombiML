from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np
import pandas as pd


def vif_values(X: np.ndarray) -> np.ndarray:
    n, p = X.shape
    out = np.empty(p)
    Xc = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    for j in range(p):
        y = Xc[:, j]
        others = np.delete(Xc, j, axis=1)
        if others.shape[1] == 0:
            out[j] = 1.0
            continue
        A = np.column_stack([np.ones(n), others])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1.0 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 0.0
        out[j] = np.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
    return out


def vif_filter(df: pd.DataFrame, features: List[str], threshold: float = 10.0,
               protected: List[str] | None = None, min_features: int = 2,
               log: Callable = lambda *_: None) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
    """Return (kept_features, removal_steps, initial_and_final_vif)."""
    protected = set(protected or [])
    kept = list(features)
    X = df[kept].to_numpy(dtype=float)
    initial = pd.Series(vif_values(X), index=kept)
    steps = []
    it = 0
    while len(kept) > min_features:
        v = pd.Series(vif_values(df[kept].to_numpy(dtype=float)), index=kept)
        cand = v[[f for f in kept if f not in protected]]
        if cand.empty or cand.max() <= threshold:
            break
        worst = cand.idxmax()
        it += 1
        steps.append(dict(step=it, removed=worst, vif=float(cand.max()),
                          remaining=len(kept) - 1))
        log(f"  VIF step {it}: removed '{worst}' (VIF={cand.max():.1f})")
        kept.remove(worst)
    final = pd.Series(vif_values(df[kept].to_numpy(dtype=float)), index=kept)
    table = pd.DataFrame({"feature": features,
                          "vif_initial": [initial[f] for f in features],
                          "vif_final": [final.get(f, np.nan) for f in features],
                          "kept": [f in kept for f in features],
                          "protected": [f in protected for f in features]})
    return kept, pd.DataFrame(steps, columns=["step", "removed", "vif", "remaining"]), table
