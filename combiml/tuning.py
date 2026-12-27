from __future__ import annotations

import time
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from . import metrics as M


class Cancelled(Exception):
    pass


def _sample_random(space: Dict, rng: np.random.Generator) -> Dict:
    p = {}
    for k, spec in space.items():
        kind = spec[0]
        if kind == "int":
            p[k] = int(rng.integers(spec[1], spec[2] + 1))
        elif kind == "float":
            lo, hi = spec[1], spec[2]
            if len(spec) > 3 and spec[3] == "log":
                p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            else:
                p[k] = float(rng.uniform(lo, hi))
        elif kind == "cat":
            p[k] = spec[1][int(rng.integers(len(spec[1])))]
    return p


def _suggest(trial, space: Dict) -> Dict:
    p = {}
    for k, spec in space.items():
        kind = spec[0]
        if kind == "int":
            p[k] = trial.suggest_int(k, spec[1], spec[2])
        elif kind == "float":
            p[k] = trial.suggest_float(k, spec[1], spec[2],
                                       log=len(spec) > 3 and spec[3] == "log")
        elif kind == "cat":
            p[k] = trial.suggest_categorical(k, spec[1])
    return p


def fit_and_score(spec, params, arr, ctx, metric: str, stop_flag=None):
    """Train on train rows, score on val rows (original units)."""
    tr, va = arr.part("train"), arr.part("val")
    model = spec.build(params, ctx)
    if spec.kind == "sequence":
        model.fit(arr.X_seq[tr], arr.y[tr], arr.X_seq[va], arr.y[va], stop_flag=stop_flag)
        pred = model.predict(arr.X_seq[va])
    else:
        model.fit(arr.X_tab[tr], arr.y[tr])
        pred = model.predict(arr.X_tab[va])
    val = M.FUNCS[metric](arr.y_raw[va], arr.y_inverse(pred))
    return model, val


def tune(spec, arr, ctx: Dict, n_trials: int, metric: str, timeout: int = 0,
         seed: int = 42, log: Callable = lambda *_: None, stop_flag=None,
         report: Callable = None) -> Tuple[Dict, pd.DataFrame]:
    """Return (best_params, trials_table).
    report(done, total, val, best_val, seconds, status) is called after EVERY trial."""
    records = []
    t0 = time.time()
    total = max(n_trials, 1)

    def _best():
        vals = [r[f"val_{metric}"] for r in records if np.isfinite(r.get(f"val_{metric}", np.nan))]
        return max(vals, key=lambda v: M.score_for_ranking(v, metric)) if vals else np.nan

    def evaluate(params, number):
        if stop_flag is not None and stop_flag.is_set():
            raise Cancelled()
        if report:
            report(len(records), total, None, _best(), None, "start")
        t = time.time()
        try:
            model, val = fit_and_score(spec, params, arr, ctx, metric, stop_flag)
            extra = {"best_epoch": getattr(model, "best_epoch_", None)}
            status = "ok"
        except Cancelled:
            raise
        except Exception as e:                       # a bad trial must not stop the run
            val, extra, status = np.nan, {}, f"failed: {type(e).__name__}: {e}"[:200]
        rec = dict(trial=number, **{f"param_{k}": v for k, v in params.items()},
                   **{f"val_{metric}": val}, seconds=round(time.time() - t, 2),
                   status=status, **extra)
        records.append(rec)
        if report:
            report(len(records), total, val, _best(), rec["seconds"], status)
        return M.score_for_ranking(val, metric)

    if n_trials <= 0:
        evaluate(dict(spec.defaults), 0)
        return dict(spec.defaults), pd.DataFrame(records)

    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.enqueue_trial(dict(spec.defaults))

        def objective(trial):
            s = evaluate(_suggest(trial, spec.space), trial.number)
            return s if np.isfinite(s) else -1e30

        def cb(st, _tr):
            if stop_flag is not None and stop_flag.is_set():
                st.stop()

        study.optimize(objective, n_trials=n_trials, timeout=timeout or None, callbacks=[cb])
        engine = "optuna"
    except ImportError:
        engine = "random"
        rng = np.random.default_rng(seed)
        for i in range(n_trials):
            if timeout and time.time() - t0 > timeout:
                log(f"    {spec.name}: time limit reached after {i} trials")
                break
            params = dict(spec.defaults) if i == 0 else _sample_random(spec.space, rng)
            evaluate(params, i)

    tab = pd.DataFrame(records)
    col = f"val_{metric}"
    ok = tab[tab["status"] == "ok"].copy() if len(tab) else tab
    if ok.empty:
        log(f"    [warn] all trials failed for {spec.name}; using defaults")
        return dict(spec.defaults), tab
    ok["_score"] = ok[col].apply(lambda v: M.score_for_ranking(v, metric))
    best_row = ok.sort_values("_score", ascending=False).iloc[0]
    best = {k[len("param_"):]: best_row[k] for k in ok.columns if k.startswith("param_")}
    # restore python/int types lost in the DataFrame
    for k, v in list(best.items()):
        if isinstance(v, (np.integer,)):
            best[k] = int(v)
        elif isinstance(v, (np.floating,)):
            best[k] = int(v) if spec.space.get(k, ("float",))[0] == "int" else float(v)
        if isinstance(v, float) and np.isnan(v):
            best[k] = spec.defaults.get(k)
    tab["engine"] = engine
    return best, tab
