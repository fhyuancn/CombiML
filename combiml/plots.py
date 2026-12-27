from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import metrics as M  # noqa: E402

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#bdbdbd"
OBS = "#191919"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                 "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#1b64be", "#efefef", "#dc3c3d"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


class Palette:
    """Stable model -> colour mapping for one run (assigned in ranking order of
    the models that appear in top-N figures, so it never exceeds 8 hues)."""

    def __init__(self, names: List[str]):
        self.map = {n: SERIES[i % len(SERIES)] for i, n in enumerate(names[:len(SERIES)])}

    def __call__(self, name):
        return self.map.get(name, TEXT2)


def _save(fig, outdir, name, cfg) -> str:
    path = os.path.join(outdir, f"{name}.{cfg.fig_format}")
    fig.savefig(path, dpi=cfg.fig_dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _grid(n, ncol=4, w=3.2, h=2.9):
    ncol = min(ncol, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def _gap_break(x, y):
    """Insert NaN where the time step jumps (data gaps) so lines don't bridge them."""
    x = pd.Series(x).reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    if not np.issubdtype(np.asarray(x).dtype, np.datetime64) or len(x) < 3:
        return np.asarray(x), y
    dt = x.diff().dt.total_seconds().to_numpy()
    med = np.nanmedian(dt[1:]) if len(dt) > 1 else 0
    if not med or not np.isfinite(med):
        return np.asarray(x), y
    xs, ys = [], []
    for i in range(len(x)):
        if i and dt[i] > 1.5 * med:
            xs.append(x[i - 1] + pd.Timedelta(seconds=med / 2))
            ys.append(np.nan)
        xs.append(x[i])
        ys.append(y[i])
    return np.asarray(xs), np.asarray(ys)


# --------------------------------------------------------------- data / VIF
def plot_vif(vif_table: pd.DataFrame, threshold: float, outdir, cfg) -> str:
    t = vif_table.sort_values("vif_initial")
    v = t["vif_initial"].replace(np.inf, np.nan)
    cap = np.nanmax(v.to_numpy()) * 1.1 if v.notna().any() else threshold * 2
    v = v.fillna(cap)
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.32 * len(t) + 1)))
    colors = [SERIES[0] if k else SERIES[1] for k in t["kept"]]
    ax.barh(t["feature"], v.clip(lower=1.0), color=colors, height=0.7, left=0)
    ax.set_xscale("log")
    ax.set_xlim(left=0.9)
    ax.axvline(threshold, color=TEXT2, ls="--", lw=1)
    ax.text(threshold, len(t) - 0.4, f" threshold {threshold:g}", color=TEXT2, va="bottom")
    ax.set_xlabel("Initial VIF before filtering (log scale)")
    ax.set_title("Variance inflation factor screening")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="kept"),
                       Patch(color=SERIES[1], label="removed")], loc="lower right")
    return _save(fig, outdir, "00_vif_screening", cfg)


def plot_correlation(df: pd.DataFrame, features: List[str], outdir, cfg) -> str:
    c = df[features].corr().to_numpy()
    n = len(features)
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * n + 2), max(3.5, 0.45 * n + 1.5)))
    im = ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(features, rotation=60, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(features)
    ax.grid(False)
    if n <= 14:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color=TEXT if abs(c[i, j]) < 0.6 else "white")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Feature correlation (training rows)")
    return _save(fig, outdir, "00_feature_correlation", cfg)


# --------------------------------------------------------------- metrics
def plot_metrics_comparison(test_metrics: pd.DataFrame, metrics: List[str],
                            hybrids: set, outdir, cfg) -> str:
    ms = [m for m in metrics if m in test_metrics.columns]
    fig, axes = _grid(len(ms), ncol=3, w=3.6, h=max(2.6, 0.22 * len(test_metrics) + 1.2))
    for ax, m in zip(axes, ms):
        s = test_metrics[m].dropna()
        order = sorted(s.index, key=lambda n: M.score_for_ranking(s[n], m))
        vals = s[order]
        cols = [SERIES[1] if n in hybrids else SERIES[0] for n in order]
        ax.barh(order, vals, color=cols, height=0.7)
        if len(order):                         # label only the winning value
            best = order[-1]
            ax.text(vals[best], len(order) - 1, f" {vals[best]:.3g}", va="center",
                    ha="left" if vals[best] >= 0 else "right", fontsize=7.5, color=TEXT)
        ideal = {"PBIAS": 0, "alpha": 1, "KGE": 1, "NSE": 1, "R2": 1, "r": 1}.get(m)
        if ideal is not None:
            ax.axvline(ideal, color=TEXT2, ls="--", lw=1)
        ax.axvline(0, color=AXIS, lw=0.8)
        arrow = "higher is better" if M.HIGHER_IS_BETTER.get(m) else (
            "closer to ideal is better" if m in M.IDEAL else "lower is better")
        ax.set_title(f"{m}  ({arrow})")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7.5)
    from matplotlib.patches import Patch
    handles = [Patch(color=SERIES[0], label="single model")]
    if hybrids:
        handles.append(Patch(color=SERIES[1], label="hybrid model"))
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Test-set evaluation metrics (best model at the top of each panel)", y=1.06)
    fig.tight_layout()
    return _save(fig, outdir, "01_metrics_comparison", cfg)


def plot_scatter(obs: np.ndarray, preds: Dict[str, np.ndarray], outdir, cfg) -> str:
    names = list(preds)
    fig, axes = _grid(len(names), ncol=4)
    lo = np.nanmin([np.nanmin(obs)] + [np.nanmin(p) for p in preds.values()])
    hi = np.nanmax([np.nanmax(obs)] + [np.nanmax(p) for p in preds.values()])
    pad = 0.04 * (hi - lo)
    for ax, n in zip(axes, names):
        p = preds[n]
        ax.scatter(obs, p, s=10, color=SERIES[0], alpha=0.55, edgecolors="none")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=TEXT2, ls="--", lw=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(n)
        ax.text(0.04, 0.96, f"R² = {M.r2(obs, p):.2f}\nRMSE = {M.rmse(obs, p):.3g}\n"
                            f"KGE = {M.kge(obs, p):.2f}",
                transform=ax.transAxes, va="top", fontsize=7.5, color=TEXT)
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
    fig.suptitle("Observed vs predicted, test set (dashed = 1:1 line)", y=1.01)
    fig.tight_layout()
    return _save(fig, outdir, "02_scatter_observed_vs_predicted", cfg)


def plot_timeseries(x, obs, preds: Dict[str, np.ndarray], split, pal, outdir, cfg,
                    title="Observed vs predicted time series") -> str:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    sel = np.isin(split, ["val", "test"])
    xs = pd.Series(x)[sel].reset_index(drop=True) if x is not None else pd.Series(np.where(sel)[0])
    if x is not None:
        tx = pd.Series(x)[split == "test"]
        if len(tx):
            ax.axvspan(tx.iloc[0], tx.iloc[-1], color="#f3f3f3", zorder=0, lw=0)
            ax.text(tx.iloc[0], 1.0, " test period", transform=ax.get_xaxis_transform(),
                    va="top", color=TEXT2, fontsize=8)
    xx, yy = _gap_break(xs, np.asarray(obs)[sel])
    ax.plot(xx, yy, color=OBS, lw=2, label="Observed", zorder=5)
    for n, p in preds.items():
        xx, yy = _gap_break(xs, np.asarray(p)[sel])
        ax.plot(xx, yy, color=pal(n), lw=1.4, label=n, alpha=0.95)
    ax.set_ylabel("Target")
    ax.set_title(title + " (validation + test periods)")
    ax.legend(ncol=min(6, len(preds) + 1), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, outdir, "03_timeseries_top_models", cfg)


# --------------------------------------------------------------- importance
def _heatmap(mat: pd.DataFrame, title, cbar_label, outdir, name, cfg) -> str:
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * mat.shape[1] + 3), max(3, 0.32 * mat.shape[0] + 1.5)))
    im = ax.imshow(mat.to_numpy(), cmap=SEQ, aspect="auto", vmin=0)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=50, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label=cbar_label)
    ax.set_title(title)
    return _save(fig, outdir, name, cfg)


def plot_importance(imp: pd.DataFrame, outdir, cfg) -> List[str]:
    mat = imp.pivot_table(index="model", columns="feature", values="importance_share")
    order = mat.mean().sort_values(ascending=False).index
    mat = mat[order]
    out = [_heatmap(mat, "Permutation feature importance, share per model (test set)",
                    "share of total importance", outdir, "04_feature_importance_heatmap", cfg)]
    mean, sd = mat.mean(), mat.std()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.32 * len(order) + 1)))
    ax.barh(order[::-1], mean[order[::-1]], xerr=sd[order[::-1]], color=SERIES[0], height=0.7,
            error_kw=dict(ecolor=TEXT2, lw=1, capsize=2))
    ax.set_xlabel("Mean importance share across models (± SD between models)")
    ax.set_title("Feature importance agreement across models")
    ax.grid(axis="y", visible=False)
    out.append(_save(fig, outdir, "04_feature_importance_mean", cfg))
    return out


def plot_shap(summary: pd.DataFrame, results: Dict, features: List[str], outdir, cfg,
              max_beeswarm: int = 8) -> List[str]:
    mat = summary.pivot_table(index="model", columns="feature", values="share")
    mat = mat[mat.mean().sort_values(ascending=False).index]
    out = [_heatmap(mat, "SHAP: mean |SHAP| share per model (test sample)",
                    "share of total mean |SHAP|", outdir, "05_shap_comparison_heatmap", cfg)]
    names = list(results)[:max_beeswarm]
    fig, axes = _grid(len(names), ncol=2, w=5.2, h=max(2.8, 0.3 * len(features) + 1))
    sc = None
    for ax, n in zip(axes, names):
        sv, fv = results[n]
        order = np.argsort(np.abs(sv).mean(0))
        rng = np.random.default_rng(0)
        for row, j in enumerate(order):
            v = fv[:, j]
            lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
            c = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
            sc = ax.scatter(sv[:, j], row + rng.uniform(-0.28, 0.28, len(v)), c=c, cmap=DIV,
                            vmin=0, vmax=1, s=7, edgecolors="none", alpha=0.8)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([features[j] for j in order])
        ax.set_xlabel("SHAP value (target units)")
        ax.set_title(n)
        ax.grid(axis="y", visible=False)
    if sc is not None:
        cb = fig.colorbar(sc, ax=list(axes[:len(names)]), shrink=0.6, pad=0.02)
        cb.set_ticks([0, 1])
        cb.set_ticklabels(["low", "high"])
        cb.set_label("feature value")
    fig.suptitle("SHAP summary (beeswarm) per model", y=1.0)
    out.append(_save(fig, outdir, "05_shap_beeswarm", cfg))
    return out


# --------------------------------------------------------------- overfitting
def plot_overfitting(long: pd.DataFrame, metric: str, outdir, cfg) -> List[str]:
    d = long[long["metric"] == metric].pivot_table(index="model", columns="split", values="value")
    d = d.reindex(columns=[c for c in ["train", "val", "test"] if c in d.columns])
    d = d.loc[sorted(d.index, key=lambda n: -M.score_for_ranking(d.loc[n].get("test", np.nan), metric))]
    n = len(d)
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, 0.34 * n + 1.5)),
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    y = np.arange(n)
    h = 0.26
    labels = {"train": "train", "val": "validation", "test": "test"}
    for k, col in enumerate(d.columns):
        ax.barh(y + (k - 1) * h, d[col], height=h * 0.92, color=SERIES[k], label=labels[col])
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_title(f"{metric} on each data split")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax = axes[1]
    if {"train", "test"} <= set(d.columns):
        # a difference (not a ratio): stays finite when a model fits training data exactly
        if M.HIGHER_IS_BETTER.get(metric) or metric in M.IDEAL:
            gap = (d["train"] - d["test"]) if metric not in M.IDEAL else \
                (d["test"] - M.IDEAL[metric]).abs() - (d["train"] - M.IDEAL[metric]).abs()
            xl = f"{metric}: train minus test (larger = more overfitting)"
        else:
            gap = d["test"] - d["train"]
            xl = f"{metric}: test minus train (larger = more overfitting)"
        ax.axvline(0, color=TEXT2, lw=1)
        ax.barh(y, gap, color=SERIES[0], height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_title("Generalisation gap")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return [_save(fig, outdir, f"06_overfitting_{metric}", cfg)]


def plot_learning_curves(histories: Dict[str, Dict], outdir, cfg) -> Optional[str]:
    h = {k: v for k, v in histories.items() if v and v.get("train_loss")}
    if not h:
        return None
    fig, axes = _grid(len(h), ncol=3, w=3.6, h=2.8)
    for ax, (n, hist) in zip(axes, h.items()):
        tl, vl = hist.get("train_loss", []), hist.get("val_loss", [])
        ax.plot(range(1, len(tl) + 1), tl, color=SERIES[0], lw=1.6, label="train")
        if vl:
            ax.plot(range(1, len(vl) + 1), vl, color=SERIES[1], lw=1.6, label="validation")
            b = int(np.argmin(vl)) + 1
            ax.axvline(b, color=TEXT2, ls="--", lw=1)
            ax.text(b, 0.97, f" best epoch {b}", transform=ax.get_xaxis_transform(),
                    va="top", fontsize=7, color=TEXT2)
        ax.set_yscale("log")
        ax.set_title(n)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (scaled)")
        ax.legend(loc="upper right")
    fig.suptitle("Learning curves (a widening train/validation gap signals overfitting)", y=1.01)
    fig.tight_layout()
    return _save(fig, outdir, "07_learning_curves", cfg)


# --------------------------------------------------------------- temporal
def plot_temporal(dates, obs, preds: Dict[str, np.ndarray], split, pal, outdir, cfg) -> List[str]:
    out = []
    d = pd.DataFrame({"date": pd.to_datetime(dates), "obs": obs, "split": split})
    for n, p in preds.items():
        d[n] = p
    t = d[d["split"] == "test"]
    scope = "test set"
    if t["date"].dt.month.nunique() < 3:
        t, scope = d, "all rows (test set spans < 3 months)"
    t = t.assign(month=t["date"].dt.month)
    g = t.groupby("month")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g["obs"].mean().index, g["obs"].mean().to_numpy(), color=OBS, lw=2.2,
            marker="o", ms=4, label="Observed")
    for n in preds:
        ax.plot(g[n].mean().index, g[n].mean().to_numpy(), color=pal(n), lw=1.5, marker="o",
                ms=3, label=n)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean target")
    ax.set_title(f"Mean monthly cycle ({scope})")
    ax.legend(ncol=2)
    out.append(_save(fig, outdir, "08_temporal_monthly_cycle", cfg))

    names = list(preds)
    fig, axes = _grid(len(names), ncol=2, w=5.5, h=2.8)
    for ax, n in zip(axes, names):
        res = (t[n] - t["obs"])
        months = sorted(t["month"].unique())
        data = [res[t["month"] == m].to_numpy() for m in months]
        bp = ax.boxplot(data, positions=months, widths=0.6, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=pal(n), alpha=0.35, edgecolor=pal(n))
        for k in ("whiskers", "caps", "medians"):
            for ln in bp[k]:
                ln.set(color=TEXT2)
        ax.axhline(0, color=TEXT2, ls="--", lw=1)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(list("JFMAMJJASOND"))
        ax.set_xlim(0.4, 12.6)
        ax.set_title(n)
        ax.set_ylabel("predicted − observed")
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"Residuals by month ({scope}); above 0 = over-prediction", y=1.01)
    fig.tight_layout()
    out.append(_save(fig, outdir, "08_temporal_residuals_by_month", cfg))
    return out


def plot_cumulative(dates, obs, preds, split, pal, outdir, cfg) -> Optional[str]:
    d = pd.DataFrame({"date": pd.to_datetime(dates), "obs": obs, "split": split})
    for n, p in preds.items():
        d[n] = p
    t = d[d["split"] == "test"]
    years = sorted(t["date"].dt.year.unique())
    if not years:
        return None
    fig, axes = _grid(len(years), ncol=min(4, len(years)), w=3.8, h=3.0)
    for ax, y in zip(axes, years):
        s = t[t["date"].dt.year == y].sort_values("date")
        doy = s["date"].dt.dayofyear
        ax.plot(doy, s["obs"].cumsum(), color=OBS, lw=2.2, label="Observed")
        for n in preds:
            ax.plot(doy, s[n].cumsum(), color=pal(n), lw=1.4, label=n)
        ax.set_title(f"{y}  ({len(s)} rows)")
        ax.set_xlabel("Day of year")
        ax.set_ylabel("Cumulative sum of target")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Cumulative sums over the available test rows of each year "
                 "(gaps contribute nothing; not a gap-filled budget)", y=1.02)
    fig.tight_layout()
    return _save(fig, outdir, "09_cumulative_by_year", cfg)


def plot_taylor(obs, preds: Dict[str, np.ndarray], hybrids: set, outdir, cfg) -> str:
    sd_o = np.nanstd(obs)
    stats = {n: (np.nanstd(p) / sd_o, M.pearson(obs, p)) for n, p in preds.items()}
    rmax = max(1.6, max(s for s, _ in stats.values()) * 1.1)
    fig = plt.figure(figsize=(9, 6.2))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_rlim(0, rmax)
    corr_ticks = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
    ax.set_xticks(np.arccos(corr_ticks))
    ax.set_xticklabels([f"{c:g}" for c in corr_ticks])
    ax.text(np.radians(45), rmax * 1.12, "Correlation", ha="center", color=TEXT2,
            rotation=-45)
    ax.set_ylabel("Normalised standard deviation", labelpad=22)
    th = np.linspace(0, np.pi / 2, 200)
    for rr in (0.25, 0.5, 0.75, 1.0, 1.25):
        x = 1 + rr * np.cos(np.linspace(0, np.pi, 200))
        y = rr * np.sin(np.linspace(0, np.pi, 200))
        r, t = np.hypot(x, y), np.arctan2(y, x)
        m = (r <= rmax) & (t <= np.pi / 2)
        ax.plot(t[m], r[m], color=GRID, lw=1)
    ax.plot(th, np.ones_like(th), color=TEXT2, ls="--", lw=1)
    ax.plot([0], [1], marker="*", ms=14, color=OBS, label="Observed (reference)")
    pts = []
    for n, (s, r) in stats.items():
        if not np.isfinite(r):
            continue
        th_n = np.arccos(np.clip(r, 0, 1))
        col = SERIES[1] if n in hybrids else SERIES[0]
        ax.plot(th_n, s, "o", ms=7, color=col, markeredgecolor="white", markeredgewidth=1)
        pts.append((s * np.sin(th_n), n, th_n, s))     # sort labels by height on the page
    # labels in a column to the right with thin leader lines -> no overlaps
    pts.sort(key=lambda t: -t[0])
    k = len(pts)
    for i, (_, n, th_n, s) in enumerate(pts):
        yy = 0.92 - i * (0.84 / max(k - 1, 1)) if k > 1 else 0.5
        ax.annotate(n, (th_n, s), xytext=(1.04, yy), textcoords="axes fraction",
                    fontsize=7.5, color=TEXT, va="center",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.7, shrinkA=0, shrinkB=3))
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="*", ls="", ms=12, color=OBS, label="Observed"),
                       Line2D([], [], marker="o", ls="", color=SERIES[0], label="single model"),
                       Line2D([], [], marker="o", ls="", color=SERIES[1], label="hybrid model")],
              loc="upper left", bbox_to_anchor=(0.0, -0.08), ncol=3)
    ax.set_title("Taylor diagram, test set (closer to the star is better)", pad=24)
    return _save(fig, outdir, "10_taylor_diagram", cfg)


def plot_residuals(obs, preds, pal, outdir, cfg) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    allres = np.concatenate([np.asarray(p) - obs for p in preds.values()])
    lo, hi = np.nanpercentile(allres, [1, 99])
    bins = np.linspace(lo, hi, 40)
    for n, p in preds.items():
        ax.hist(np.asarray(p) - obs, bins=bins, histtype="step", lw=1.8, color=pal(n),
                density=True, label=n)
    ax.axvline(0, color=TEXT2, ls="--", lw=1)
    ax.set_xlabel("Residual (predicted − observed), test set")
    ax.set_ylabel("Density")
    ax.set_title("Residual distributions (centred and narrow is best)")
    ax.legend()
    return _save(fig, outdir, "11_residual_distributions", cfg)
