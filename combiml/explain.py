from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import metrics as M
from .models import TREE_MODELS


def permutation_importance(model, arr, rows: np.ndarray, repeats: int = 5,
                           seed: int = 42) -> pd.DataFrame:
    """Increase in RMSE when one driver is shuffled (all its lags/time steps
    together, with the same permutation so the window stays consistent)."""
    rng = np.random.default_rng(seed)
    Xt, Xs, y = arr.X_tab[rows], arr.X_seq[rows], arr.y_raw[rows]
    base = M.rmse(y, model.predict(Xt, Xs))
    owner = np.asarray(arr.tab_feature_of)
    out = []
    for j, f in enumerate(arr.features):
        cols = np.where(owner == j)[0]
        incs = []
        for _ in range(repeats):
            perm = rng.permutation(len(rows))
            Xt2, Xs2 = Xt.copy(), Xs.copy()
            Xt2[:, cols] = Xt[perm][:, cols]
            Xs2[:, :, j] = Xs[perm, :, j]
            incs.append(M.rmse(y, model.predict(Xt2, Xs2)) - base)
        out.append(dict(model=model.name, feature=f, importance=float(np.mean(incs)),
                        importance_sd=float(np.std(incs)), base_rmse=base))
    df = pd.DataFrame(out)
    tot = df["importance"].clip(lower=0).sum()
    df["importance_share"] = df["importance"].clip(lower=0) / tot if tot > 0 else 0.0
    return df


def shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except Exception:
        return False


def shap_values(model, arr, rows: np.ndarray, max_samples: int = 100, background: int = 50,
                seed: int = 42, log: Callable = lambda *_: None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (grouped_shap [n, F], current_feature_values [n, F]) in target units.
    Tree models use the exact TreeExplainer; everything else uses the
    model-agnostic permutation explainer on the model's flattened inputs."""
    import shap

    rng = np.random.default_rng(seed)
    test = rows if len(rows) <= max_samples else np.sort(rng.choice(rows, max_samples, replace=False))
    tr = arr.part("train")
    bg = tr if len(tr) <= background else rng.choice(tr, background, replace=False)
    F = len(arr.features)
    owner_tab = np.asarray(arr.tab_feature_of)
    L = arr.X_seq.shape[1]
    owner_seq = np.tile(np.arange(F), L)            # (L*F,) flattened time-major
    ntab = arr.X_tab.shape[1]
    feat_now = arr.X_seq[test][:, -1, :]            # current-step (scaled) values

    def group(values, owner):
        g = np.zeros((values.shape[0], F))
        for j in range(F):
            g[:, j] = values[:, owner == j].sum(axis=1)   # SHAP is additive
        return g

    kind = getattr(model, "kind", "tabular")
    est = getattr(model, "final", None)
    if kind == "tabular" and model.spec_name in TREE_MODELS:
        try:
            sv = shap.TreeExplainer(est).shap_values(arr.X_tab[test], check_additivity=False)
            sv = np.asarray(sv).reshape(len(test), -1) * model.y_std   # -> target units
            return group(sv, owner_tab), feat_now
        except Exception as e:
            log(f"    TreeExplainer unavailable for {model.name} ({type(e).__name__}); "
                f"using permutation explainer")

    if kind == "tabular":
        Z, Zbg, owner = arr.X_tab[test], arr.X_tab[bg], owner_tab

        def f(z):
            return model.predict(z, None)
    elif kind == "sequence":
        Z = arr.X_seq[test].reshape(len(test), -1)
        Zbg, owner = arr.X_seq[bg].reshape(len(bg), -1), owner_seq

        def f(z):
            return model.predict(None, z.reshape(z.shape[0], L, F))
    else:  # hybrid: concatenate both input forms
        Z = np.hstack([arr.X_tab[test], arr.X_seq[test].reshape(len(test), -1)])
        Zbg = np.hstack([arr.X_tab[bg], arr.X_seq[bg].reshape(len(bg), -1)])
        owner = np.concatenate([owner_tab, owner_seq])

        def f(z):
            return model.predict(z[:, :ntab], z[:, ntab:].reshape(z.shape[0], L, F))

    masker = shap.maskers.Independent(Zbg, max_samples=len(Zbg))
    explainer = shap.explainers.Permutation(f, masker, seed=seed)
    sv = explainer(Z, max_evals=2 * Z.shape[1] + 1, silent=True).values
    return group(np.asarray(sv).reshape(len(test), -1), owner), feat_now


def shap_summary(results: Dict[str, Tuple[np.ndarray, np.ndarray]], features: List[str]) -> pd.DataFrame:
    rows = []
    for name, (sv, _) in results.items():
        mabs = np.abs(sv).mean(axis=0)
        tot = mabs.sum()
        for f, v in zip(features, mabs):
            rows.append(dict(model=name, feature=f, mean_abs_shap=float(v),
                             share=float(v / tot) if tot > 0 else 0.0))
    return pd.DataFrame(rows)
