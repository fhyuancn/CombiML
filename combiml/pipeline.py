from __future__ import annotations

import datetime as _dt
import json
import os
import random
import threading
import time
import traceback
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from . import __version__
from . import metrics as M
from . import plots as P
from .config import Config, TUNING_PRESETS
from .data import build_arrays, prepare_dataset
from .explain import permutation_importance, shap_available, shap_summary, shap_values
from .hybrid import TrainedModel, build_residual, build_stacking, build_weighted
from .models import REGISTRY, model_status
from .models_deep import resolve_device, torch_available
from .tuning import Cancelled, tune
from .vif import vif_filter, vif_values

SUBDIRS = {"data": "1_data", "tuning": "2_tuning", "models": "3_models",
           "pred": "4_predictions", "metrics": "5_metrics", "imp": "6_importance",
           "fig": "7_figures"}


class Pipeline:
    def __init__(self, cfg: Config, log: Callable = print,
                 progress: Optional[Callable] = None, stop_event: Optional[threading.Event] = None):
        self.cfg = cfg
        self._ext_log = log
        self._progress = progress or (lambda pct, msg="": None)
        self.stop = stop_event or threading.Event()
        self._logfile = None
        self._lock = threading.Lock()
        self._last_log = time.time()
        self._t0 = time.time()
        # what is happening right now (read by the heartbeat)
        self.state = dict(step="starting", detail="", t_step=time.time(), eta=None)
        self.heartbeat_s = 60          # silent period after which a "still running" line is written

    # ---------------------------------------------------------------- utils
    def log(self, msg: str):
        line = f"[{_dt.datetime.now():%H:%M:%S}] {msg}"
        with self._lock:
            self._last_log = time.time()
            if self._logfile:
                try:
                    self._logfile.write(line + "\n")
                    self._logfile.flush()
                except Exception:
                    pass
        try:
            self._ext_log(line)
        except Exception:
            pass

    def progress(self, pct, msg=""):
        try:
            self._progress(float(min(max(pct, 0), 100)), msg)
        except Exception:
            pass

    def set_step(self, step, detail=""):
        self.state.update(step=step, detail=detail, t_step=time.time(), eta=None)

    @staticmethod
    def fmt_dur(sec):
        if sec is None or not np.isfinite(sec):
            return "?"
        sec = int(sec)
        h, r = divmod(sec, 3600)
        m, s = divmod(r, 60)
        return f"{h}h {m:02d}m" if h else (f"{m}m {s:02d}s" if m else f"{s}s")

    def _heartbeat(self, done: threading.Event):
        """Write a 'still running' line whenever the log has been silent for a while,
        so a long single fit never looks like a frozen program."""
        while not done.wait(5):
            if time.time() - self._last_log >= self.heartbeat_s:
                st = self.state
                eta = f", about {self.fmt_dur(st['eta'])} left for this model" if st.get("eta") else ""
                self.log(f"... still running: {st['step']}"
                         f"{' - ' + st['detail'] if st['detail'] else ''} "
                         f"(this step {self.fmt_dur(time.time() - st['t_step'])}, "
                         f"total {self.fmt_dur(time.time() - self._t0)}{eta})")

    def check_stop(self):
        if self.stop.is_set():
            raise Cancelled()

    def path(self, key, name):
        return os.path.join(self.run_dir, SUBDIRS[key], name)

    # ---------------------------------------------------------------- run
    def run(self) -> Dict:
        cfg = self.cfg
        if cfg.tuning_preset in TUNING_PRESETS:
            cfg.apply_tuning_preset()
        errs = cfg.validate()
        if errs:
            raise ValueError("Settings problems:\n - " + "\n - ".join(errs))

        name = cfg.run_name.strip() or f"run_{_dt.datetime.now():%Y%m%d_%H%M%S}"
        self.run_dir = os.path.join(cfg.output_dir, name)
        for d in SUBDIRS.values():
            os.makedirs(os.path.join(self.run_dir, d), exist_ok=True)
        self._logfile = open(os.path.join(self.run_dir, "run_log.txt"), "w", encoding="utf-8")
        t_start = self._t0 = time.time()
        done = threading.Event()
        hb = threading.Thread(target=self._heartbeat, args=(done,), daemon=True)
        hb.start()
        try:
            return self._run(t_start)
        except Cancelled:
            self.log("Run stopped by the user.")
            raise
        except Exception as e:
            self.log(f"RUN FAILED: {type(e).__name__}: {e}")
            with self._lock:
                if self._logfile:
                    self._logfile.write(traceback.format_exc() + "\n")
            raise
        finally:
            done.set()
            with self._lock:
                self._logfile.close()
                self._logfile = None

    def _run(self, t_start) -> Dict:
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        try:
            from sklearn.exceptions import ConvergenceWarning
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        except Exception:
            pass
        cfg = self.cfg
        cfg.save(os.path.join(self.run_dir, "settings_used.json"))
        self.log(f"CombiML {__version__} — output folder: {self.run_dir}")
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        device = resolve_device(cfg.device)
        if torch_available():
            import torch
            torch.manual_seed(cfg.seed)
        if cfg.device == "gpu" and device == "cpu":
            self.log("[warn] GPU requested but no CUDA GPU is visible to PyTorch; using CPU.")
        self.log(f"Compute device for deep models / XGBoost: {device}")
        ctx = dict(n_jobs=cfg.n_jobs, seed=cfg.seed, device=device, batch_size=cfg.batch_size,
                   max_epochs=cfg.max_epochs, patience=cfg.patience, loss=cfg.deep_loss,
                   epoch_cb=self._epoch_cb)
        self._trial_detail = ""

        # ------------------------------------------------------------ data
        self._step(1, "Loading and cleaning data", 2)
        ds = prepare_dataset(cfg, self.log)
        tr = ds.idx("train")
        self.check_stop()

        # ------------------------------------------------------------ VIF
        self._step(2, "VIF feature screening", 5)
        if cfg.vif_enabled and len(ds.features) > 2:
            self.log(f"VIF filter (threshold {cfg.vif_threshold:g}) on {len(ds.features)} features")
            kept, steps, vtab = vif_filter(ds.df.iloc[tr], ds.features, cfg.vif_threshold,
                                           cfg.vif_protected, log=self.log)
        else:
            kept = list(ds.features)
            v = vif_values(ds.df.iloc[tr][kept].to_numpy(dtype=float)) if len(kept) > 1 else [1.0]
            vtab = pd.DataFrame({"feature": kept, "vif_initial": v, "vif_final": v,
                                 "kept": True, "protected": False})
            steps = pd.DataFrame(columns=["step", "removed", "vif", "remaining"])
            self.log("VIF filter off — all features kept")
        self.log(f"Features used ({len(kept)}): {', '.join(kept)}")
        self._save_data_outputs(ds, kept, vtab, steps)
        try:
            P.plot_vif(vtab, cfg.vif_threshold, self.path("fig", ""), cfg)
            P.plot_correlation(ds.df.iloc[tr], ds.features, self.path("fig", ""), cfg)
        except Exception as e:
            self.log(f"[warn] data figures failed: {e}")
        arr = build_arrays(ds, kept, cfg)
        if cfg.save_models:
            import joblib
            joblib.dump(dict(features=kept, x_scaler=arr.x_scaler, y_mean=arr.y_mean,
                             y_std=arr.y_std, lookback=cfg.lookback, tabular_lags=cfg.tabular_lags,
                             missing_values=cfg.missing_values, target=cfg.target_col),
                        self.path("models", "preprocessing.joblib"))

        # ------------------------------------------------------------ models
        status = model_status()
        wanted = cfg.models or [n for n, s in status.items() if not s]
        names = []
        for n in wanted:
            if n not in REGISTRY:
                self.log(f"[warn] unknown model '{n}' skipped")
            elif status[n]:
                self.log(f"[warn] {n} skipped: {status[n]}")
            else:
                names.append(n)
        names = self._workload_check(names, arr, device)
        if not names:
            raise ValueError("No selected model can run (check installed packages).")
        self._step(3, f"Tuning and training {len(names)} models", 8)
        self.log(f"Models to train ({len(names)}): {', '.join(names)}")
        models: Dict[str, TrainedModel] = {}
        best_params = {}
        span = 60.0 / len(names)
        for i, n in enumerate(names):
            self.check_stop()
            base_pct = 8 + i * span
            self.progress(base_pct, f"Tuning {n} ({i + 1}/{len(names)})")
            self.set_step(f"model {i + 1}/{len(names)}: {n}")
            self.log(f"--- Model {i + 1}/{len(names)}: {n} ---")
            try:
                m, bp = self._train_one(n, arr, ctx, base_pct, span)
                models[n], best_params[n] = m, bp
            except Cancelled:
                raise
            except Exception as e:
                self.log(f"[error] {n} failed and was skipped: {type(e).__name__}: {e}")
                with self._lock:
                    self._logfile.write(traceback.format_exc() + "\n")
        if not models:
            raise RuntimeError("All models failed — see run_log.txt.")
        with open(self.path("tuning", "best_hyperparameters.json"), "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2, default=str)

        # ------------------------------------------------------------ hybrids
        self._step(4, "Building hybrid models", 70)
        hybrids = self._build_hybrids(models, arr, ctx)
        allm = dict(models)
        allm.update(hybrids)

        # ------------------------------------------------------------ predictions
        self._step(5, "Predicting and evaluating all models", 74)
        preds = {}
        va = arr.part("val")
        for n, m in allm.items():
            p = m.predict(arr.X_tab, arr.X_seq, "final")
            p = np.asarray(p, dtype=float).copy()
            p[va] = m.val_predictions(arr)
            preds[n] = p
        ptab = pd.DataFrame({"date": ds.dates.dt.strftime("%Y-%m-%d %H:%M") if ds.dates is not None
                             else np.arange(len(arr.y_raw)),
                             "split": arr.split, "observed": arr.y_raw})
        for n, p in preds.items():
            ptab[n] = p
        ptab.to_csv(self.path("pred", "predictions_all_models.csv"), index=False)

        long = []
        for n, p in preds.items():
            for part in ("train", "val", "test"):
                idx = arr.part(part)
                for k, v in M.compute(arr.y_raw[idx], p[idx], cfg.metrics).items():
                    long.append(dict(model=n, family=allm[n].family, split=part, metric=k, value=v))
        long = pd.DataFrame(long)
        long.to_csv(self.path("metrics", "metrics_all_splits_long.csv"), index=False)
        wide = {}
        for part in ("train", "val", "test"):
            w = long[long["split"] == part].pivot_table(index="model", columns="metric", values="value")
            w = w[[c for c in cfg.metrics if c in w.columns]]
            w.to_csv(self.path("metrics", f"metrics_{part}.csv"))
            wide[part] = w
        rm = cfg.ranking_metric if cfg.ranking_metric in wide["test"].columns else "RMSE"
        rank = pd.DataFrame({
            "model": wide["test"].index,
            "family": [allm[n].family for n in wide["test"].index],
            f"test_{rm}": wide["test"][rm].values,
            f"val_{rm}": wide["val"][rm].reindex(wide["test"].index).values,
        })
        rank["_s"] = rank[f"test_{rm}"].apply(lambda v: M.score_for_ranking(v, rm))
        rank = rank.sort_values("_s", ascending=False).drop(columns="_s").reset_index(drop=True)
        rank.insert(0, "rank", np.arange(1, len(rank) + 1))
        rank.to_csv(self.path("metrics", "model_ranking.csv"), index=False)
        self.log(f"Ranking by test {rm}: " + ", ".join(
            f"{r.model} ({r[f'test_{rm}']:.3g})" for _, r in rank.head(5).iterrows()))
        self.check_stop()

        # ------------------------------------------------------------ explanation
        te = arr.part("test")
        imp = None
        if cfg.plots.get("feature_importance", True):
            self._step(6, "Permutation feature importance", 78)
            frames = []
            for k, (n, m) in enumerate(allm.items(), 1):
                self.check_stop()
                self.state["detail"] = f"{n} ({k}/{len(allm)})"
                self.log(f"  importance: {n} ({k}/{len(allm)})")
                try:
                    frames.append(permutation_importance(m, arr, te, cfg.importance_repeats, cfg.seed))
                except Exception as e:
                    self.log(f"[warn] importance failed for {n}: {e}")
            if frames:
                imp = pd.concat(frames, ignore_index=True)
                imp.to_csv(self.path("imp", "permutation_importance.csv"), index=False)
        shap_res = {}
        if cfg.plots.get("shap", True):
            if not shap_available():
                self.log("[warn] SHAP skipped: the 'shap' package is not installed "
                         "(pip install shap).")
            else:
                self._step(6, "SHAP analysis", 84)
                for k, (n, m) in enumerate(allm.items(), 1):
                    self.check_stop()
                    self.state["detail"] = f"{n} ({k}/{len(allm)})"
                    self.log(f"  SHAP: computing {n} ({k}/{len(allm)}) ...")
                    try:
                        shap_res[n] = shap_values(m, arr, te, cfg.shap_max_samples, 50,
                                                  cfg.seed, self.log)
                        self.log(f"  SHAP done: {n}")
                    except Exception as e:
                        self.log(f"[warn] SHAP failed for {n}: {type(e).__name__}: {e}")
                if shap_res:
                    shap_summary(shap_res, arr.features).to_csv(
                        self.path("imp", "shap_mean_abs.csv"), index=False)

        # ------------------------------------------------------------ figures
        self._step(7, "Drawing figures and writing the report", 90)
        figs = self._make_figures(arr, ds, preds, rank, long, wide, imp, shap_res, allm, hybrids)

        # ------------------------------------------------------------ report
        elapsed = time.time() - t_start
        self._write_report(ds, kept, rank, wide, figs, elapsed, rm, allm)
        self.progress(100, "Done")
        self.log(f"Finished in {elapsed / 60:.1f} min. Report: {os.path.join(self.run_dir, 'report.html')}")
        return dict(run_dir=self.run_dir, ranking=rank, metrics=wide, figures=figs)

    # ------------------------------------------------------------- helpers
    def _step(self, k, title, pct, total=7):
        self.set_step(f"step {k}/{total}: {title}")
        self.log(f"===== STEP {k}/{total}: {title} =====")
        self.progress(pct, f"Step {k}/{total}: {title}")

    def _epoch_cb(self, ep, n_ep):
        self.state["detail"] = (f"{self._trial_detail}, epoch {ep}/{n_ep}"
                                if self._trial_detail else f"epoch {ep}/{n_ep}")

    def _workload_check(self, names, arr, device):
        """Warn about settings that will take a very long time, before starting."""
        cfg = self.cfg
        n_tr = len(arr.part("train"))
        n_feat = len(arr.features)
        seq = [n for n in names if REGISTRY[n].kind == "sequence"]
        tab = [n for n in names if REGISTRY[n].kind != "sequence"]
        fits = len(tab) * (cfg.n_trials_tabular + 2) + len(seq) * (cfg.n_trials_deep + 2)
        self.log(f"Workload: {n_tr:,} training rows x {n_feat} features, {len(names)} models, "
                 f"about {fits} model fits in total.")
        if "SVR" in names and n_tr > cfg.svr_max_rows:
            names = [n for n in names if n != "SVR"]
            self.log(f"[warn] SVR skipped: {n_tr:,} training rows is too many for SVR (its run time "
                     f"grows with the square of the rows; limit {cfg.svr_max_rows:,}). "
                     f"Raise 'svr_max_rows' in the settings file to force it.")
        if seq and device == "cpu":
            self.log(f"[warn] {len(seq)} deep-learning model(s) will run on the CPU: up to "
                     f"{cfg.n_trials_deep} trials x {cfg.max_epochs} epochs each over {n_tr:,} rows. "
                     f"This is usually the slowest part. To speed up: GPU, the Fast preset, "
                     f"fewer deep models, or a shorter look-back window.")
        if n_tr > 50000:
            self.log(f"[warn] Large dataset ({n_tr:,} training rows). If it is sub-daily data, "
                     f"consider aggregating to daily values, or start with the Fast preset.")
        self.log("Progress: one line per trial below; '... still running' lines appear "
                 f"every {self.heartbeat_s} s during long steps.")
        return names

    def _save_data_outputs(self, ds, kept, vtab, steps):
        cols = ds.features + [ds.target]
        ds.df[cols].describe().T.to_csv(self.path("data", "data_summary.csv"))
        sp = pd.DataFrame({"row": np.arange(len(ds.df)), "split": ds.split,
                           "target": ds.df[ds.target].to_numpy()})
        if ds.dates is not None:
            sp.insert(1, "date", ds.dates.dt.strftime("%Y-%m-%d %H:%M"))
        sp.to_csv(self.path("data", "split_assignment.csv"), index=False)
        vtab.to_csv(self.path("data", "vif_report.csv"), index=False)
        steps.to_csv(self.path("data", "vif_removal_steps.csv"), index=False)
        with open(self.path("data", "selected_features.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + "\n")

    def _train_one(self, n, arr, ctx, base_pct=0.0, span=0.0):
        cfg = self.cfg
        spec = REGISTRY[n]
        n_trials = cfg.n_trials_deep if spec.kind == "sequence" else cfg.n_trials_tabular
        t0 = time.time()
        metric = cfg.tuning_metric
        self.log(f"{n}: hyperparameter search with {n_trials} trials ({spec.kind} model)")

        def report(done, total, val, best, secs, status):
            if status == "start":                       # a trial is beginning
                self._trial_detail = f"trial {done + 1}/{total}"
                self.state["detail"] = self._trial_detail
                self.progress(base_pct + span * 0.9 * done / total,
                              f"{n}: trial {done + 1}/{total}")
                return
            per = (time.time() - t0) / max(done, 1)
            self.state["eta"] = per * (total - done)
            vtxt = f"{val:.4g}" if val is not None and np.isfinite(val) else "FAILED"
            btxt = f"{best:.4g}" if best is not None and np.isfinite(best) else "-"
            extra = f" ({status})" if status != "ok" else ""
            self.log(f"  {n} trial {done}/{total}: validation {metric} = {vtxt}{extra} | "
                     f"best so far {btxt} | {self.fmt_dur(secs)} | "
                     f"about {self.fmt_dur(self.state['eta'])} left for {n}")

        best, trials = tune(spec, arr, ctx, n_trials, metric, cfg.timeout_per_model,
                            cfg.seed, self.log, self.stop, report=report)
        self.state["eta"] = None
        self._trial_detail = "final training with the best settings"
        self.state["detail"] = self._trial_detail
        self.log(f"  {n}: training the final model with the best settings ...")
        trials.to_csv(self.path("tuning", f"trials_{n}.csv"), index=False)
        self.check_stop()

        tr, va = arr.part("train"), arr.part("val")
        tv = np.sort(np.concatenate([tr, va]))
        X = arr.X_seq if spec.kind == "sequence" else arr.X_tab
        holdout = spec.build(best, ctx)
        if spec.kind == "sequence":
            holdout.fit(X[tr], arr.y[tr], X[va], arr.y[va], stop_flag=self.stop)
        else:
            holdout.fit(X[tr], arr.y[tr])
        history = getattr(holdout, "history_", {}) if spec.kind == "sequence" else {}
        if cfg.refit_on_trainval:
            final = spec.build(best, ctx)
            if spec.kind == "sequence":
                final.fit(X[tv], arr.y[tv], epochs=max(int(holdout.best_epoch_ or 5), 5),
                          stop_flag=self.stop)
            else:
                final.fit(X[tv], arr.y[tv])
        else:
            final = holdout
        m = TrainedModel(n, spec.family, spec.kind, best, final, holdout, arr.y_mean, arr.y_std,
                         history=history, spec_name=n)
        vscore = M.FUNCS[cfg.tuning_metric](arr.y_raw[va], m.val_predictions(arr))
        self.log(f"{n}: done in {time.time() - t0:.0f}s — validation {cfg.tuning_metric} = {vscore:.4g}")
        if cfg.save_models:
            try:
                if spec.kind == "sequence":
                    final.save(self.path("models", f"{n}.pt"))
                else:
                    import joblib
                    joblib.dump(final, self.path("models", f"{n}.joblib"))
            except Exception as e:
                self.log(f"[warn] could not save {n}: {e}")
        return m, best

    def _build_hybrids(self, models, arr, ctx):
        cfg = self.cfg
        out = {}
        if len(models) < 2:
            self.log("Hybrids skipped (need at least 2 trained models).")
            return out
        rm = cfg.tuning_metric
        for flag, fn in ((cfg.hybrid_weighted, build_weighted), (cfg.hybrid_stacking, build_stacking)):
            if not flag:
                continue
            self.check_stop()
            try:
                h = fn(list(models.values()), arr, cfg.hybrid_top_k, rm, M, self.log)
                if h is not None:
                    out[h.name] = h
            except Exception as e:
                self.log(f"[warn] {fn.__name__} failed: {e}")
        if cfg.hybrid_residual:
            self.check_stop()
            try:
                h = build_residual(models, REGISTRY, arr, ctx, cfg.residual_base,
                                   cfg.residual_learner, rm, M, self.log, self.stop)
                if h is not None:
                    out[h.name] = h
            except Cancelled:
                raise
            except Exception as e:
                self.log(f"[warn] residual hybrid failed: {e}")
        with open(self.path("models", "hybrid_definitions.json"), "w", encoding="utf-8") as f:
            json.dump({n: h.params for n, h in out.items()}, f, indent=2, default=str)
        if cfg.save_models:
            import joblib
            for n, h in out.items():
                if h.kind == "hybrid" and n.startswith("Ens_"):
                    try:
                        joblib.dump(h.meta if hasattr(h, "meta") else h.weights,
                                    self.path("models", f"{n}_combiner.joblib"))
                    except Exception:
                        pass
        return out

    def _make_figures(self, arr, ds, preds, rank, long, wide, imp, shap_res, allm, hybrids):
        cfg, fd = self.cfg, self.path("fig", "")
        figs = []
        te = arr.part("test")
        obs_te = arr.y_raw[te]
        hyb = set(hybrids)
        top = list(rank["model"].head(max(1, min(cfg.top_n_timeseries, 6))))
        pal = P.Palette(top)
        x = ds.dates if ds.dates is not None else None

        def safe(label, fn, *a):
            if not cfg.plots.get(label, True):
                return
            self.state["detail"] = label
            self.log(f"  figure: {label}")
            try:
                r = fn(*a)
                if r:
                    figs.extend(r if isinstance(r, list) else [r])
            except Exception as e:
                self.log(f"[warn] figure '{label}' failed: {type(e).__name__}: {e}")

        ranked_preds_te = {n: preds[n][te] for n in rank["model"]}
        safe("metrics_comparison", P.plot_metrics_comparison, wide["test"], cfg.metrics, hyb, fd, cfg)
        safe("scatter", P.plot_scatter, obs_te, ranked_preds_te, fd, cfg)
        safe("timeseries", P.plot_timeseries, x, arr.y_raw, {n: preds[n] for n in top},
             arr.split, pal, fd, cfg)
        if imp is not None:
            safe("feature_importance", P.plot_importance, imp, fd, cfg)
        if shap_res:
            order = [n for n in rank["model"] if n in shap_res]
            safe("shap", P.plot_shap,
                 pd.read_csv(self.path("imp", "shap_mean_abs.csv")),
                 {n: shap_res[n] for n in order}, arr.features, fd, cfg)
        for met in dict.fromkeys(["RMSE", cfg.ranking_metric]):
            if met in long["metric"].unique():
                safe("overfitting", P.plot_overfitting, long, met, fd, cfg)
        safe("learning_curves", P.plot_learning_curves,
             {n: m.history for n, m in allm.items() if m.history}, fd, cfg)
        if ds.dates is not None:
            safe("temporal_patterns", P.plot_temporal, ds.dates, arr.y_raw,
                 {n: preds[n] for n in top}, arr.split, pal, fd, cfg)
            safe("cumulative", P.plot_cumulative, ds.dates, arr.y_raw,
                 {n: preds[n] for n in top}, arr.split, pal, fd, cfg)
        safe("taylor", P.plot_taylor, obs_te, ranked_preds_te, hyb, fd, cfg)
        safe("residuals", P.plot_residuals, obs_te, {n: preds[n][te] for n in top}, pal, fd, cfg)
        self.log(f"Saved {len(figs)} figures to {fd}")
        return figs

    def _write_report(self, ds, kept, rank, wide, figs, elapsed, rm, allm):
        cfg = self.cfg
        rel = [os.path.relpath(f, self.run_dir).replace("\\", "/") for f in figs]
        tbl = wide["test"].copy()
        tbl = tbl.loc[[m for m in rank["model"] if m in tbl.index]]
        tbl.insert(0, "family", [allm[m].family for m in tbl.index])
        html_tbl = tbl.to_html(float_format=lambda v: f"{v:.4g}", classes="t", border=0)
        imgs = "\n".join(
            f'<figure><img src="{r}" alt="{os.path.basename(r)}"><figcaption>{os.path.basename(r)}'
            f'</figcaption></figure>' for r in rel if r.lower().endswith((".png", ".svg")))
        best = rank.iloc[0]
        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>CombiML report — {os.path.basename(self.run_dir)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:32px auto;max-width:1150px;color:#191919}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:32px;border-bottom:1px solid #e0e0e0}}
table.t{{border-collapse:collapse;font-size:13px}} table.t td,table.t th{{padding:4px 10px;
border-bottom:1px solid #eee;text-align:right}} table.t th{{background:#f5f5f5}}
.kv td{{padding:2px 12px 2px 0;font-size:13px}} img{{max-width:100%;border:1px solid #eee}}
figure{{margin:18px 0}} figcaption{{font-size:12px;color:#666}}
</style></head><body>
<h1>CombiML report</h1>
<p>Best model by test {rm}: <b>{best['model']}</b> ({best[f'test_{rm}']:.4g}).
Run time {elapsed / 60:.1f} min.</p>
<table class="kv">
<tr><td>Input file</td><td>{cfg.input_path}</td></tr>
<tr><td>Target</td><td>{cfg.target_col}</td></tr>
<tr><td>Rows used</td><td>{ds.info['n_used']:,} (train {int((ds.split == 'train').sum()):,} /
 validation {int((ds.split == 'val').sum()):,} / test {int((ds.split == 'test').sum()):,}, split = {cfg.split_mode})</td></tr>
<tr><td>Features after VIF</td><td>{', '.join(kept)}</td></tr>
<tr><td>Tuning</td><td>{cfg.tuning_preset}: {cfg.n_trials_tabular} trials (tabular),
 {cfg.n_trials_deep} trials (deep), objective = validation {cfg.tuning_metric}</td></tr>
</table>
<h2>Test-set metrics (sorted by {rm})</h2>{html_tbl}
<h2>Figures</h2>{imgs}
<p style="font-size:12px;color:#666">Generated by CombiML {__version__}.
Validation scores come from models trained on the training rows only; test rows were never
used for tuning or model selection.</p></body></html>"""
        with open(os.path.join(self.run_dir, "report.html"), "w", encoding="utf-8") as f:
            f.write(html)


def run_from_config(cfg: Config, log: Callable = print) -> Dict:
    return Pipeline(cfg, log=log).run()
