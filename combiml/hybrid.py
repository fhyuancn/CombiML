from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class TrainedModel:
    def __init__(self, name, family, kind, params, final, holdout, y_mean, y_std,
                 history=None, spec_name=None):
        self.name, self.family, self.kind = name, family, kind
        self.params, self.final, self.holdout = params, final, holdout
        self.y_mean, self.y_std = y_mean, y_std
        self.history = history or {}
        self.spec_name = spec_name or name
        self.is_hybrid = False

    def _x(self, X_tab, X_seq):
        return X_seq if self.kind == "sequence" else X_tab

    def predict_scaled(self, X_tab, X_seq, which="final"):
        est = self.final if which == "final" else self.holdout
        return np.asarray(est.predict(self._x(X_tab, X_seq)), dtype=float)

    def predict(self, X_tab, X_seq, which="final"):
        return self.predict_scaled(X_tab, X_seq, which) * self.y_std + self.y_mean

    def val_predictions(self, arr):
        va = arr.part("val")
        return self.predict(arr.X_tab[va], arr.X_seq[va], "holdout")


class WeightedEnsemble(TrainedModel):
    def __init__(self, members: List[TrainedModel], weights: np.ndarray):
        self.members, self.weights = members, np.asarray(weights, dtype=float)
        self.name = "Ens_Weighted"
        self.family, self.kind, self.is_hybrid = "Hybrid", "hybrid", True
        self.params = {m.name: round(float(w), 4) for m, w in zip(members, self.weights)}
        self.history = {}

    def predict(self, X_tab, X_seq, which="final"):
        P = np.column_stack([m.predict(X_tab, X_seq, which) for m in self.members])
        return P @ self.weights


class StackingEnsemble(TrainedModel):
    def __init__(self, members: List[TrainedModel], meta, cv_val_pred: np.ndarray):
        self.members, self.meta, self._cv_val = members, meta, cv_val_pred
        self.name = "Ens_Stacking"
        self.family, self.kind, self.is_hybrid = "Hybrid", "hybrid", True
        self.params = {"members": [m.name for m in members],
                       "coef": [round(float(c), 4) for c in meta.coef_],
                       "intercept": round(float(meta.intercept_), 4)}
        self.history = {}

    def predict(self, X_tab, X_seq, which="final"):
        P = np.column_stack([m.predict(X_tab, X_seq, which) for m in self.members])
        return self.meta.predict(P)

    def val_predictions(self, arr):
        return self._cv_val


class ResidualHybrid(TrainedModel):
    def __init__(self, base: TrainedModel, learner_name: str, learner_kind: str, learner,
                 y_mean, y_std):
        self.base, self.learner, self.learner_kind = base, learner, learner_kind
        self.name = f"Res[{base.name}+{learner_name}]"
        self.family, self.kind, self.is_hybrid = "Hybrid", "hybrid", True
        self.y_mean, self.y_std = y_mean, y_std
        self.params = {"base": base.name, "residual_learner": learner_name}
        self.history = getattr(learner, "history_", {}) or {}

    def predict(self, X_tab, X_seq, which="final"):
        b = self.base.predict_scaled(X_tab, X_seq, which)
        x = X_seq if self.learner_kind == "sequence" else X_tab
        r = np.asarray(self.learner.predict(x), dtype=float)
        return (b + r) * self.y_std + self.y_mean


# ------------------------------------------------------------ builders
def _rank(models, arr, metric, M):
    va = arr.part("val")
    scored = []
    for m in models:
        try:
            s = M.score_for_ranking(M.FUNCS[metric](arr.y_raw[va], m.val_predictions(arr)), metric)
        except Exception:
            s = -np.inf
        scored.append((s, m))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [m for s, m in scored if np.isfinite(s)]


def build_weighted(models, arr, top_k, metric, M, log):
    from scipy.optimize import nnls
    top = _rank(models, arr, metric, M)[:max(2, top_k)]
    if len(top) < 2:
        return None
    va = arr.part("val")
    P = np.column_stack([m.val_predictions(arr) for m in top])
    w, _ = nnls(P, arr.y_raw[va])
    w = w / w.sum() if w.sum() > 0 else np.full(len(top), 1 / len(top))
    log("  Weighted ensemble: " + ", ".join(f"{m.name}={x:.2f}" for m, x in zip(top, w)))
    return WeightedEnsemble(top, w)


def build_stacking(models, arr, top_k, metric, M, log, seed=42):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    top = _rank(models, arr, metric, M)[:max(2, top_k)]
    if len(top) < 2:
        return None
    va = arr.part("val")
    P = np.column_stack([m.val_predictions(arr) for m in top])
    meta = RidgeCV(alphas=np.logspace(-3, 3, 13))
    cv = KFold(n_splits=min(5, len(va)), shuffle=True, random_state=seed)
    cv_pred = cross_val_predict(meta, P, arr.y_raw[va], cv=cv)
    meta.fit(P, arr.y_raw[va])
    log("  Stacking ensemble on: " + ", ".join(m.name for m in top))
    return StackingEnsemble(top, meta, cv_pred)


def build_residual(models: Dict[str, TrainedModel], specs, arr, ctx, base_name: str,
                   learner_name: str, metric, M, log, stop_flag=None) -> Optional[ResidualHybrid]:
    from sklearn.model_selection import KFold
    base_models = [m for m in models.values() if not m.is_hybrid]
    ranked = _rank(base_models, arr, metric, M)
    if base_name == "auto":
        tab = [m for m in ranked if m.kind == "tabular"]
        if not tab:
            return None
        base = tab[0]
    else:
        base = models.get(base_name)
        if base is None:
            log(f"  [warn] residual base '{base_name}' was not trained; skipping")
            return None
    if learner_name == "auto":
        seq = [m for m in ranked if m.kind == "sequence" and m.name != base.name]
        other = [m for m in ranked if m.name != base.name and m.kind != base.kind]
        pick = seq[0] if seq else (other[0] if other else None)
        learner_name = pick.name if pick else ("HistGB" if base.name != "HistGB" else "RF")
    if learner_name not in specs:
        log(f"  [warn] residual learner '{learner_name}' unknown; skipping")
        return None
    lspec = specs[learner_name]
    lparams = models[learner_name].params if learner_name in models else dict(lspec.defaults)
    bspec = specs[base.spec_name]

    tr, va = arr.part("train"), arr.part("val")
    Xb = arr.X_seq if base.kind == "sequence" else arr.X_tab
    # out-of-fold base predictions on training rows -> honest residual targets
    oof = np.zeros(len(tr))
    for k, (fi, pi) in enumerate(KFold(n_splits=5, shuffle=False).split(tr)):
        if stop_flag is not None and stop_flag.is_set():
            return None
        est = bspec.build(base.params, ctx)
        if base.kind == "sequence":
            est.fit(Xb[tr[fi]], arr.y[tr[fi]], arr.X_seq[va], arr.y[va])
        else:
            est.fit(Xb[tr[fi]], arr.y[tr[fi]])
        oof[pi] = est.predict(Xb[tr[pi]])
    r_tr = arr.y[tr] - oof
    r_va = arr.y[va] - base.predict_scaled(arr.X_tab[va], arr.X_seq[va], "holdout")
    Xl = arr.X_seq if lspec.kind == "sequence" else arr.X_tab
    learner = lspec.build(lparams, ctx)
    if lspec.kind == "sequence":
        learner.fit(Xl[tr], r_tr.astype(np.float32), Xl[va], r_va.astype(np.float32),
                    stop_flag=stop_flag)
    else:
        learner.fit(Xl[tr], r_tr)
    log(f"  Residual hybrid: base={base.name}, residual learner={learner_name}")
    return ResidualHybrid(base, learner_name, lspec.kind, learner, arr.y_mean, arr.y_std)
