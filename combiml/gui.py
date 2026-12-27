from __future__ import annotations

import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import webbrowser
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import __version__
from .config import ALL_METRICS, PLOT_OPTIONS, TUNING_PRESETS, VIF_PRESETS, Config
from .metrics import DESCRIPTIONS
from .models import REGISTRY, model_status
from .models_deep import gpu_available, torch_available

PAD = dict(padx=6, pady=3)


# ------------------------------------------------------------------ helpers
class ToolTip:
    """Small hover hint."""

    def __init__(self, widget, text):
        self.w, self.text, self.tip = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None):
        if self.tip or not self.text:
            return
        x, y = self.w.winfo_rootx() + 18, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", background="#ffffe6",
                 relief="solid", borderwidth=1, wraplength=380, padx=6, pady=4).pack()

    def hide(self, _e=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


def open_path(path):
    if not path or not os.path.exists(path):
        return
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606  (Windows only)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def _ints(text):
    return [int(t) for t in re.split(r"[,\s;]+", text.strip()) if t]


def _floats(text):
    return [float(t) for t in re.split(r"[,\s;]+", text.strip()) if t]


# ------------------------------------------------------------------ app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"CombiML {__version__} — Automated hybrid machine learning")
        self.geometry("1400x1000")
        self.minsize(980, 660)
        style = ttk.Style(self)
        for theme in ("vista", "winnative", "clam"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("Hint.TLabel", foreground="#666666")
        style.configure("Head.TLabel", font=("Segoe UI", 10, "bold"))

        self.columns = []
        self.q = queue.Queue()
        self.worker = None
        self.stop_event = threading.Event()
        self.last_run_dir = None
        self._status_msg = "Ready"
        self._run_t0 = time.time()
        self.status = model_status()

        self._build_vars()
        self._build_layout()
        self.config_to_gui(Config())
        self.after(150, self._poll)

    # ============================================================ variables
    def _build_vars(self):
        S, I, D, B = tk.StringVar, tk.IntVar, tk.DoubleVar, tk.BooleanVar
        self.v = dict(
            input_path=S(), sheet_name=S(), output_dir=S(), run_name=S(),
            date_col=S(value="auto"), date_format=S(), target_col=S(),
            missing_values=S(value="-9999"), driver_gap_method=S(value="interpolate"),
            max_interp_gap=I(value=5),
            vif_enabled=B(value=True), vif_level=S(value="Standard"), vif_threshold=D(value=10.0),
            scaling=S(value="standard"), lookback=I(value=7), tabular_lags=I(value=0),
            add_season_features=B(value=False), deep_loss=S(value="mse"),
            hybrid_weighted=B(value=True), hybrid_stacking=B(value=True),
            hybrid_residual=B(value=True), hybrid_top_k=I(value=3),
            residual_base=S(value="auto"), residual_learner=S(value="auto"),
            tuning_preset=S(value="Balanced"), n_trials_tabular=I(value=30),
            n_trials_deep=I(value=15), max_epochs=I(value=150), patience=I(value=20),
            tuning_metric=S(value="RMSE"), timeout_per_model=I(value=0),
            refit_on_trainval=B(value=True), seed=I(value=42),
            device=S(value="auto"), n_jobs=I(value=-1), batch_size=I(value=64),
            split_mode=S(value="chronological"), train_frac=D(value=0.70),
            val_frac=D(value=0.15), test_frac=D(value=0.15), test_years=S(), val_years=S(),
            ranking_metric=S(value="KGE"), top_n_timeseries=I(value=4),
            shap_max_samples=I(value=200), importance_repeats=I(value=5),
            fig_dpi=I(value=200), fig_format=S(value="png"), save_models=B(value=True),
        )
        self.model_vars = {n: tk.BooleanVar(value=not s) for n, s in self.status.items()}
        self.metric_vars = {m: tk.BooleanVar(value=True) for m in ALL_METRICS}
        self.plot_vars = {p: tk.BooleanVar(value=True) for p in PLOT_OPTIONS}

    # ============================================================ layout
    def _build_layout(self):
        top = ttk.Frame(self)
        top.pack(fill="both", expand=True)
        self.nb = ttk.Notebook(top)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(6, 0))
        tabs = [("1 Data & paths", self._tab_data), ("2 Features & VIF", self._tab_features),
                ("3 Models", self._tab_models), ("4 Hybrid", self._tab_hybrid),
                ("5 Tuning", self._tab_tuning), ("6 Hardware", self._tab_hardware),
                ("7 Data split", self._tab_split), ("8 Metrics", self._tab_metrics),
                ("9 Plots", self._tab_plots), ("10 Run log", self._tab_run),
                ("11 Results", self._tab_results)]
        self.tab_frames = {}
        for title, fn in tabs:
            f = ttk.Frame(self.nb, padding=10)
            self.nb.add(f, text=title)
            self.tab_frames[title] = f
            self.tab_frames[fn.__name__] = f
            fn(f)

        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(fill="x")
        self.btn_run = ttk.Button(bar, text="▶ Run", command=self.on_run, width=12)
        self.btn_run.pack(side="left")
        self.btn_stop = ttk.Button(bar, text="■ Stop", command=self.on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        ttk.Button(bar, text="Save settings…", command=self.on_save).pack(side="left", padx=4)
        ttk.Button(bar, text="Load settings…", command=self.on_load).pack(side="left")
        ttk.Button(bar, text="Reset to defaults", command=self.on_reset).pack(side="left", padx=4)
        ttk.Button(bar, text="Open output folder",
                   command=lambda: open_path(self.last_run_dir or self.v["output_dir"].get())
                   ).pack(side="left")
        ttk.Button(bar, text="About", command=self.on_about).pack(side="left", padx=4)
        self.prog = ttk.Progressbar(bar, length=260, maximum=100)
        self.prog.pack(side="right")
        self.status_lbl = ttk.Label(bar, text="Ready", style="Hint.TLabel", width=42, anchor="e")
        self.status_lbl.pack(side="right", padx=8)

    def _row(self, parent, r, label, widget, hint=None, col=0):
        lab = ttk.Label(parent, text=label)
        lab.grid(row=r, column=col, sticky="w", **PAD)
        widget.grid(row=r, column=col + 1, sticky="we", **PAD)
        if hint:
            ToolTip(lab, hint)
            ToolTip(widget, hint)
        return widget

    # ------------------------------------------------------------ tab 1
    def _tab_data(self, f):
        f.columnconfigure(1, weight=1)
        e = ttk.Entry(f, textvariable=self.v["input_path"])
        self._row(f, 0, "Input file", e,
                  "CSV, TXT, TSV or Excel (.xlsx/.xls). One row per time step; one column "
                  "per variable; a header row with column names.")
        ttk.Button(f, text="Browse…", command=self.browse_input).grid(row=0, column=2, **PAD)
        ttk.Button(f, text="Load columns", command=self.load_columns).grid(row=0, column=3, **PAD)
        self._row(f, 1, "Excel sheet (optional)", ttk.Entry(f, textvariable=self.v["sheet_name"]),
                  "Only for Excel files. Leave blank to use the first sheet.")
        e = ttk.Entry(f, textvariable=self.v["output_dir"])
        self._row(f, 2, "Output folder", e, "A new sub-folder is created here for every run.")
        ttk.Button(f, text="Browse…", command=self.browse_output).grid(row=2, column=2, **PAD)
        self._row(f, 3, "Run name (optional)", ttk.Entry(f, textvariable=self.v["run_name"]),
                  "Name of the run sub-folder. Blank = run_YYYYMMDD_HHMMSS.")

        self.cb_target = ttk.Combobox(f, textvariable=self.v["target_col"], state="readonly")
        self._row(f, 4, "Target (y) column", self.cb_target, "The variable the models predict.")
        self.cb_target.bind("<<ComboboxSelected>>", lambda e: self._on_target_change())
        self.cb_date = ttk.Combobox(f, textvariable=self.v["date_col"])
        self._row(f, 5, "Date / time column", self.cb_date,
                  "'auto' finds a column whose name contains date/time/timestamp. 'none' = no "
                  "dates (temporal plots and by-year split are then unavailable).")
        self._row(f, 6, "Date format (optional)", ttk.Entry(f, textvariable=self.v["date_format"]),
                  "Blank = auto-detect (handles 4/25/09, 2009-04-25, 200904250000 …). "
                  "Or give a Python format, e.g. %d.%m.%Y")
        self._row(f, 7, "Missing-value codes", ttk.Entry(f, textvariable=self.v["missing_values"]),
                  "Numbers that mean 'missing', comma separated, e.g. -9999, -999. "
                  "Empty cells are always treated as missing.")
        cb = ttk.Combobox(f, textvariable=self.v["driver_gap_method"], state="readonly",
                          values=["interpolate", "median", "drop"])
        self._row(f, 8, "Feature gaps", cb,
                  "How gaps in FEATURE columns are handled. interpolate = linear in time up to "
                  "the max gap, remaining rows dropped; median = fill with column median; "
                  "drop = remove rows. The TARGET is never filled — rows without it are dropped.")
        self._row(f, 9, "Max gap to interpolate (rows)",
                  ttk.Spinbox(f, from_=1, to=365, textvariable=self.v["max_interp_gap"], width=8))

        lf = ttk.LabelFrame(f, text="Feature (x) columns — select the predictors to offer to the models",
                            padding=6)
        lf.grid(row=10, column=0, columnspan=4, sticky="nsew", pady=(8, 0))
        f.rowconfigure(10, weight=1)
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.lb_feat = tk.Listbox(lf, selectmode="multiple", exportselection=False, height=8)
        self.lb_feat.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.lb_feat.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.lb_feat.config(yscrollcommand=sb.set)
        bb = ttk.Frame(lf)
        bb.grid(row=0, column=2, sticky="n", padx=6)
        ttk.Button(bb, text="Select all", command=lambda: self.lb_feat.select_set(0, "end")).pack(fill="x")
        ttk.Button(bb, text="Select none", command=lambda: self.lb_feat.select_clear(0, "end")).pack(fill="x", pady=3)
        ttk.Button(bb, text="Recommended", command=self._select_default_features).pack(fill="x")
        self.preview = ttk.Treeview(lf, height=5, show="headings")
        self.preview.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(6, 0))
        ttk.Label(lf, text="Preview of the first rows appears here after 'Load columns'. "
                           "Calendar columns (Year, Month, DOY…) are not selected by default.",
                  style="Hint.TLabel").grid(row=2, column=0, columnspan=3, sticky="w")

    # ------------------------------------------------------------ tab 2
    def _tab_features(self, f):
        f.columnconfigure(1, weight=1)
        lf = ttk.LabelFrame(f, text="Variance Inflation Factor (VIF) multicollinearity filter", padding=8)
        lf.grid(row=0, column=0, columnspan=2, sticky="we")
        ttk.Checkbutton(lf, text="Enable VIF filter (computed on training rows only)",
                        variable=self.v["vif_enabled"]).grid(row=0, column=0, columnspan=6, sticky="w")
        for i, (name, thr) in enumerate(list(VIF_PRESETS.items()) + [("Custom", None)]):
            txt = f"{name} (≤ {thr:g})" if thr else "Custom:"
            ttk.Radiobutton(lf, text=txt, value=name, variable=self.v["vif_level"],
                            command=self._on_vif_level).grid(row=1, column=i, sticky="w", **PAD)
        self.sp_vif = ttk.Spinbox(lf, from_=1, to=1000, increment=0.5, width=8,
                                  textvariable=self.v["vif_threshold"])
        self.sp_vif.grid(row=1, column=4, sticky="w")
        ttk.Label(lf, text="Strict removes more correlated features; Lenient keeps more. "
                           "The feature with the highest VIF is removed repeatedly until all are "
                           "below the threshold.", style="Hint.TLabel", wraplength=760
                  ).grid(row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))
        ttk.Label(lf, text="Protected features (never removed by VIF):").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.lb_prot = tk.Listbox(lf, selectmode="multiple", exportselection=False, height=6)
        self.lb_prot.grid(row=4, column=0, columnspan=6, sticky="we")

        lf2 = ttk.LabelFrame(f, text="Inputs to the models", padding=8)
        lf2.grid(row=1, column=0, columnspan=2, sticky="we", pady=10)
        self._row(lf2, 0, "Scaling", ttk.Combobox(lf2, textvariable=self.v["scaling"], state="readonly",
                                                   values=["standard", "minmax", "robust"], width=12),
                  "Fitted on training rows only. standard = z-score; minmax = 0..1; robust = "
                  "median/IQR (less sensitive to outliers).")
        self._row(lf2, 1, "Look-back window (time steps)",
                  ttk.Spinbox(lf2, from_=1, to=365, textvariable=self.v["lookback"], width=8),
                  "How many past rows the sequence models (FCN, CNN, TCN, GRU, LSTM, Transformer) "
                  "see. 7 = one week of daily data.")
        self._row(lf2, 2, "Lagged copies for tabular models",
                  ttk.Spinbox(lf2, from_=0, to=30, textvariable=self.v["tabular_lags"], width=8),
                  "0 = tabular models (RF, XGBoost…) see only the current row. 3 = also the "
                  "previous 3 rows of every feature.")
        ttk.Checkbutton(lf2, text="Add seasonal day-of-year features (sin/cos) — needs dates",
                        variable=self.v["add_season_features"]).grid(row=3, column=0, columnspan=2,
                                                                     sticky="w", **PAD)

    # ------------------------------------------------------------ tab 3
    def _tab_models(self, f):
        ttk.Label(f, text="Choose the architectures to train. Greyed-out models need a package "
                          "that is not installed (see the User Guide).", style="Hint.TLabel"
                  ).grid(row=0, column=0, columnspan=4, sticky="w")
        fams = {}
        for n, s in REGISTRY.items():
            fams.setdefault(s.family, []).append(n)
        r, c = 1, 0
        for fam, names in fams.items():
            lf = ttk.LabelFrame(f, text=fam, padding=6)
            lf.grid(row=r, column=c, sticky="nwe", padx=4, pady=4)
            for n in names:
                spec = REGISTRY[n]
                why = self.status[n]
                cb = ttk.Checkbutton(lf, text=n + (f"  ({why})" if why else ""),
                                     variable=self.model_vars[n],
                                     state="disabled" if why else "normal")
                cb.pack(anchor="w")
                ToolTip(cb, f"{spec.description}. Input: "
                            f"{'look-back window' if spec.kind == 'sequence' else 'current row (+ lags)'}.")
            c += 1
            if c == 3:
                r, c = r + 1, 0
        for k in range(3):
            f.columnconfigure(k, weight=1)
        bb = ttk.Frame(f)
        bb.grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Button(bb, text="Select all available", command=lambda: self._set_models("all")).pack(side="left")
        ttk.Button(bb, text="Clear", command=lambda: self._set_models("none")).pack(side="left", padx=4)
        ttk.Button(bb, text="Quick set (RF, HistGB, XGBoost, LSTM)",
                   command=lambda: self._set_models("quick")).pack(side="left")
        lf = ttk.Frame(f)
        lf.grid(row=r + 2, column=0, columnspan=3, sticky="w")
        self._row(lf, 0, "Deep-learning loss", ttk.Combobox(lf, textvariable=self.v["deep_loss"],
                  state="readonly", values=["mse", "huber", "mae"], width=10),
                  "Loss used to train the PyTorch models. huber/mae are less sensitive to outliers.")

    # ------------------------------------------------------------ tab 4
    def _tab_hybrid(self, f):
        f.columnconfigure(1, weight=1)
        txt = ("Hybrid models are built automatically from the trained models:\n"
               " • Weighted ensemble — non-negative weights (sum = 1) fitted on validation predictions.\n"
               " • Stacking ensemble — a ridge meta-model on the top models' validation predictions.\n"
               " • Residual hybrid — a base model plus a second model that learns the base model's errors.")
        ttk.Label(f, text=txt, justify="left").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Checkbutton(f, text="Weighted ensemble", variable=self.v["hybrid_weighted"]).grid(row=1, column=0, sticky="w", **PAD)
        ttk.Checkbutton(f, text="Stacking ensemble", variable=self.v["hybrid_stacking"]).grid(row=2, column=0, sticky="w", **PAD)
        ttk.Checkbutton(f, text="Residual hybrid", variable=self.v["hybrid_residual"]).grid(row=3, column=0, sticky="w", **PAD)
        self._row(f, 4, "Ensemble members (top k models)",
                  ttk.Spinbox(f, from_=2, to=10, textvariable=self.v["hybrid_top_k"], width=8),
                  "Number of best models (by validation score) that the ensembles combine.")
        opts = ["auto"] + list(REGISTRY)
        self._row(f, 5, "Residual hybrid: base model",
                  ttk.Combobox(f, textvariable=self.v["residual_base"], values=opts, state="readonly", width=16),
                  "auto = the best tabular model on validation.")
        self._row(f, 6, "Residual hybrid: residual learner",
                  ttk.Combobox(f, textvariable=self.v["residual_learner"], values=opts, state="readonly", width=16),
                  "auto = the best sequence model (or another family if none). It is trained on "
                  "out-of-fold residuals of the base model, so it learns real errors, not noise.")

    # ------------------------------------------------------------ tab 5
    def _tab_tuning(self, f):
        f.columnconfigure(1, weight=1)
        lf = ttk.LabelFrame(f, text="How strict should the hyperparameter search be?", padding=8)
        lf.grid(row=0, column=0, columnspan=3, sticky="we")
        desc = {"Fast": "quick look", "Balanced": "recommended", "Thorough": "slower, better",
                "Exhaustive": "very slow", "Custom": "set values below"}
        for i, p in enumerate(list(TUNING_PRESETS) + ["Custom"]):
            ttk.Radiobutton(lf, text=f"{p} ({desc[p]})", value=p, variable=self.v["tuning_preset"],
                            command=self._on_preset).grid(row=0, column=i, sticky="w", **PAD)
        self.tune_spins = []
        for r, (k, lab, hi, hint) in enumerate([
                ("n_trials_tabular", "Trials per tabular model", 2000,
                 "Hyperparameter combinations tried for RF, XGBoost, SVR … (Optuna Bayesian search "
                 "if installed, otherwise random search)."),
                ("n_trials_deep", "Trials per deep model", 1000,
                 "Combinations tried for each PyTorch model (slower per trial)."),
                ("max_epochs", "Max epochs (deep models)", 5000, "Upper limit of training passes."),
                ("patience", "Early-stopping patience", 500,
                 "Stop when validation loss has not improved for this many epochs.")], start=1):
            sp = ttk.Spinbox(f, from_=0, to=hi, textvariable=self.v[k], width=10)
            self._row(f, r, lab, sp, hint)
            self.tune_spins.append(sp)
        self._row(f, 5, "Optimise for (validation metric)",
                  ttk.Combobox(f, textvariable=self.v["tuning_metric"], state="readonly",
                               values=ALL_METRICS, width=10),
                  "Each trial is trained on the training set and scored on the validation set "
                  "with this metric. The test set is never used for tuning.")
        self._row(f, 6, "Time limit per model (s, 0 = none)",
                  ttk.Spinbox(f, from_=0, to=360000, textvariable=self.v["timeout_per_model"], width=10))
        ttk.Checkbutton(f, text="Refit the best settings on train + validation before testing (recommended)",
                        variable=self.v["refit_on_trainval"]).grid(row=7, column=0, columnspan=2, sticky="w", **PAD)
        self._row(f, 8, "Random seed", ttk.Spinbox(f, from_=0, to=10 ** 9, textvariable=self.v["seed"], width=10),
                  "Change it and re-run to check how stable the results are.")

    # ------------------------------------------------------------ tab 6
    def _tab_hardware(self, f):
        ttk.Label(f, text="Compute device", style="Head.TLabel").grid(row=0, column=0, sticky="w")
        for i, (val, txt) in enumerate([("auto", "Auto (GPU if available)"), ("gpu", "GPU (NVIDIA CUDA)"),
                                        ("cpu", "CPU only")]):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.v["device"]).grid(row=1 + i, column=0, sticky="w", **PAD)
        if torch_available():
            gtxt = ("PyTorch found. CUDA GPU detected — deep models and XGBoost can use it."
                    if gpu_available() else
                    "PyTorch found, but no CUDA GPU is visible (CPU PyTorch build or no NVIDIA GPU). "
                    "Deep models will run on the CPU.")
        else:
            gtxt = "PyTorch is not installed: deep models (FCN, CNN, TCN, GRU, LSTM, Transformer) are disabled."
        ttk.Label(f, text=gtxt, style="Hint.TLabel", wraplength=700).grid(row=4, column=0, columnspan=2, sticky="w", pady=6)
        self._row(f, 5, "CPU cores (-1 = all)",
                  ttk.Spinbox(f, from_=-1, to=256, textvariable=self.v["n_jobs"], width=8),
                  "Parallel jobs for RF, ExtraTrees, KNN, XGBoost and LightGBM.")
        self._row(f, 6, "Batch size (deep models)",
                  ttk.Spinbox(f, from_=8, to=4096, increment=8, textvariable=self.v["batch_size"], width=8))

    # ------------------------------------------------------------ tab 7
    def _tab_split(self, f):
        ttk.Label(f, text="How rows are divided into training, validation and test sets",
                  style="Head.TLabel").grid(row=0, column=0, columnspan=4, sticky="w")
        modes = [("chronological", "Chronological blocks (recommended for time series): oldest → train, "
                                   "then validation, newest → test"),
                 ("random", "Random rows (only for data without time dependence)"),
                 ("by_year", "By year: chosen years are the test set (e.g. an anomalous year)")]
        for i, (val, txt) in enumerate(modes):
            ttk.Radiobutton(f, text=txt, value=val, variable=self.v["split_mode"],
                            command=self._on_split_mode).grid(row=1 + i, column=0, columnspan=4, sticky="w", **PAD)
        for r, (k, lab) in enumerate([("train_frac", "Training fraction"),
                                      ("val_frac", "Validation fraction"),
                                      ("test_frac", "Test fraction")], start=4):
            sp = ttk.Spinbox(f, from_=0.0, to=1.0, increment=0.05, format="%.2f",
                             textvariable=self.v[k], width=8, command=self._update_sum)
            self._row(f, r, lab, sp)
            sp.bind("<KeyRelease>", lambda e: self._update_sum())
        self.sum_lbl = ttk.Label(f, text="")
        self.sum_lbl.grid(row=7, column=1, sticky="w", **PAD)
        self.e_test_years = ttk.Entry(f, textvariable=self.v["test_years"])
        self._row(f, 8, "Test years (by-year mode)", self.e_test_years,
                  "e.g. 2011, 2021. These whole years become the test set.")
        self.e_val_years = ttk.Entry(f, textvariable=self.v["val_years"])
        self._row(f, 9, "Validation years (optional)", self.e_val_years,
                  "Blank = the latest part of the remaining years, sized by the fractions above.")

    # ------------------------------------------------------------ tab 8
    def _tab_metrics(self, f):
        ttk.Label(f, text="Metrics to compute and report", style="Head.TLabel").grid(row=0, column=0, sticky="w")
        for i, m in enumerate(ALL_METRICS):
            ttk.Checkbutton(f, text=f"{m:6s} — {DESCRIPTIONS[m]}", variable=self.metric_vars[m]
                            ).grid(row=1 + i, column=0, sticky="w", **PAD)
        self._row(f, len(ALL_METRICS) + 2, "Rank models by (test set)",
                  ttk.Combobox(f, textvariable=self.v["ranking_metric"], values=ALL_METRICS,
                               state="readonly", width=10),
                  "Decides model order in tables and which models appear in the 'top N' figures.")

    # ------------------------------------------------------------ tab 9
    def _tab_plots(self, f):
        ttk.Label(f, text="Figures to produce", style="Head.TLabel").grid(row=0, column=0, sticky="w")
        for i, (k, txt) in enumerate(PLOT_OPTIONS.items()):
            ttk.Checkbutton(f, text=txt, variable=self.plot_vars[k]).grid(row=1 + i, column=0, sticky="w", **PAD)
        r = len(PLOT_OPTIONS) + 1
        o = ttk.Frame(f)
        o.grid(row=r, column=0, sticky="w", pady=8)
        self._row(o, 0, "Top-N models in line figures",
                  ttk.Spinbox(o, from_=1, to=6, textvariable=self.v["top_n_timeseries"], width=6),
                  "Time series, monthly cycle, cumulative and residual figures show the N best "
                  "models (max 6 so colours stay distinguishable).")
        self._row(o, 1, "SHAP samples", ttk.Spinbox(o, from_=20, to=5000, textvariable=self.v["shap_max_samples"], width=6),
                  "Test rows explained per model. More = smoother but slower.")
        self._row(o, 2, "Importance repeats", ttk.Spinbox(o, from_=1, to=50, textvariable=self.v["importance_repeats"], width=6))
        self._row(o, 3, "Figure resolution (dpi)", ttk.Spinbox(o, from_=72, to=600, textvariable=self.v["fig_dpi"], width=6))
        self._row(o, 4, "Figure format", ttk.Combobox(o, textvariable=self.v["fig_format"],
                                                      values=["png", "pdf", "svg"], state="readonly", width=6),
                  "png figures can also be previewed in the Results tab.")
        ttk.Checkbutton(o, text="Save trained models to disk", variable=self.v["save_models"]
                        ).grid(row=5, column=0, columnspan=2, sticky="w", **PAD)

    # ------------------------------------------------------------ run / results
    def _tab_run(self, f):
        self.log_box = ScrolledText(f, height=20, font=("Consolas", 9), state="disabled")
        self.log_box.pack(fill="both", expand=True)

    def _tab_results(self, f):
        pw = ttk.PanedWindow(f, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw)
        right = ttk.Frame(pw)
        pw.add(left, weight=1)
        pw.add(right, weight=2)
        ttk.Label(left, text="Model ranking (test set)", style="Head.TLabel").pack(anchor="w")
        self.rank_tv = ttk.Treeview(left, show="headings", height=10)
        self.rank_tv.pack(fill="both", expand=True)
        ttk.Label(left, text="Figures", style="Head.TLabel").pack(anchor="w", pady=(8, 0))
        self.fig_lb = tk.Listbox(left, height=10, exportselection=False)
        self.fig_lb.pack(fill="both", expand=True)
        self.fig_lb.bind("<<ListboxSelect>>", lambda e: self._show_figure())
        bb = ttk.Frame(left)
        bb.pack(fill="x", pady=4)
        ttk.Button(bb, text="Open report", command=self._open_report).pack(side="left")
        ttk.Button(bb, text="Open figure", command=self._open_figure).pack(side="left", padx=4)
        ttk.Button(bb, text="Load a previous run…", command=self._load_previous).pack(side="left")
        self.canvas = tk.Canvas(right, background="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._show_figure())
        self._img = None
        self.fig_paths = []

    # ============================================================ behaviours
    def browse_input(self):
        p = filedialog.askopenfilename(title="Select data file", filetypes=[
            ("Data files", "*.csv *.txt *.tsv *.xlsx *.xls *.xlsm"), ("All files", "*.*")])
        if p:
            self.v["input_path"].set(p)
            if not self.v["output_dir"].get():
                self.v["output_dir"].set(os.path.join(os.path.dirname(p), "CombiML_output"))
            self.load_columns()

    def browse_output(self):
        p = filedialog.askdirectory(title="Select output folder")
        if p:
            self.v["output_dir"].set(p)

    def load_columns(self, keep_selection=None, keep_protected=None):
        from .data import default_features, guess_date_column, load_table
        path = self.v["input_path"].get()
        try:
            df = load_table(path, self.v["sheet_name"].get())
        except Exception as e:
            messagebox.showerror("Could not read file", str(e))
            return False
        self.df_head = df.head(8)
        self.columns = list(df.columns)
        self.cb_target["values"] = self.columns
        self.cb_date["values"] = ["auto", "none"] + self.columns
        if self.v["target_col"].get() not in self.columns:
            guess = next((c for c in self.columns if c.lower() in ("target", "y", "y1", "fch4", "flux")), "")
            self.v["target_col"].set(guess)
        self.lb_feat.delete(0, "end")
        for c in self.columns:
            self.lb_feat.insert("end", c)
        date_col = guess_date_column(df) if self.v["date_col"].get() == "auto" else self.v["date_col"].get()
        self._defaults = default_features(df, self.v["target_col"].get(), date_col)
        if keep_selection:
            self._select_features(keep_selection)
        else:
            self._select_default_features()
        self._refresh_protected(keep_protected)
        # preview
        self.preview.delete(*self.preview.get_children())
        self.preview["columns"] = self.columns
        for c in self.columns:
            self.preview.heading(c, text=c)
            self.preview.column(c, width=90, stretch=False)
        for _, row in self.df_head.iterrows():
            self.preview.insert("", "end", values=[str(x) for x in row.tolist()])
        self.set_status(f"Loaded {len(df):,} rows, {len(self.columns)} columns")
        return True

    def _select_features(self, names):
        self.lb_feat.select_clear(0, "end")
        for i, c in enumerate(self.columns):
            if c in names:
                self.lb_feat.select_set(i)

    def _select_default_features(self):
        self._select_features(getattr(self, "_defaults", []))
        self._refresh_protected()

    def _selected_features(self):
        return [self.lb_feat.get(i) for i in self.lb_feat.curselection()]

    def _refresh_protected(self, keep=None):
        keep = set(keep or [self.lb_prot.get(i) for i in self.lb_prot.curselection()])
        feats = self._selected_features()
        self.lb_prot.delete(0, "end")
        for i, c in enumerate(feats):
            self.lb_prot.insert("end", c)
            if c in keep:
                self.lb_prot.select_set(i)

    def _on_target_change(self):
        t = self.v["target_col"].get()
        for i, c in enumerate(self.columns):
            if c == t:
                self.lb_feat.select_clear(i)
        self._refresh_protected()

    def _on_vif_level(self):
        lvl = self.v["vif_level"].get()
        if lvl in VIF_PRESETS:
            self.v["vif_threshold"].set(VIF_PRESETS[lvl])
            self.sp_vif.state(["disabled"])
        else:
            self.sp_vif.state(["!disabled"])

    def _on_preset(self):
        p = self.v["tuning_preset"].get()
        if p in TUNING_PRESETS:
            for k, val in TUNING_PRESETS[p].items():
                self.v[k].set(val)
            for sp in self.tune_spins:
                sp.state(["disabled"])
        else:
            for sp in self.tune_spins:
                sp.state(["!disabled"])

    def _on_split_mode(self):
        by_year = self.v["split_mode"].get() == "by_year"
        for e in (self.e_test_years, self.e_val_years):
            e.state(["!disabled"] if by_year else ["disabled"])
        self._update_sum()

    def _update_sum(self):
        try:
            s = sum(float(self.v[k].get()) for k in ("train_frac", "val_frac", "test_frac"))
            ok = abs(s - 1) < 1e-6
            self.sum_lbl.config(text=f"Sum = {s:.2f} " + ("✓" if ok else "— must equal 1.00"),
                                foreground="#0a7a1f" if ok else "#c0392b")
        except (tk.TclError, ValueError):
            self.sum_lbl.config(text="Sum = ? (enter numbers)", foreground="#c0392b")

    def _set_models(self, which):
        quick = {"RF", "HistGB", "XGBoost", "LSTM"}
        for n, var in self.model_vars.items():
            ok = not self.status[n]
            var.set(ok and (which == "all" or (which == "quick" and n in quick)))

    # ============================================================ config <-> gui
    def _get(self, k, cast=None):
        try:
            v = self.v[k].get()
        except tk.TclError:
            raise ValueError(f"Invalid value for '{k}'.")
        return cast(v) if cast else v

    def gui_to_config(self) -> Config:
        c = Config()
        for k in ("input_path", "sheet_name", "output_dir", "run_name", "date_col", "date_format",
                  "target_col", "driver_gap_method", "scaling", "deep_loss", "residual_base",
                  "residual_learner", "tuning_preset", "tuning_metric", "device", "split_mode",
                  "ranking_metric", "fig_format"):
            setattr(c, k, self._get(k).strip() if isinstance(self._get(k), str) else self._get(k))
        for k in ("max_interp_gap", "lookback", "tabular_lags", "hybrid_top_k", "n_trials_tabular",
                  "n_trials_deep", "max_epochs", "patience", "timeout_per_model", "seed", "n_jobs",
                  "batch_size", "top_n_timeseries", "shap_max_samples", "importance_repeats", "fig_dpi"):
            setattr(c, k, self._get(k, int))
        for k in ("vif_threshold", "train_frac", "val_frac", "test_frac"):
            setattr(c, k, round(self._get(k, float), 6))
        for k in ("vif_enabled", "add_season_features", "hybrid_weighted", "hybrid_stacking",
                  "hybrid_residual", "refit_on_trainval", "save_models"):
            setattr(c, k, bool(self._get(k)))
        c.missing_values = _floats(self._get("missing_values"))
        c.test_years = _ints(self._get("test_years"))
        c.val_years = _ints(self._get("val_years"))
        c.feature_cols = [f for f in self._selected_features() if f != c.target_col]
        c.vif_protected = [self.lb_prot.get(i) for i in self.lb_prot.curselection()]
        c.models = [n for n, v in self.model_vars.items() if v.get()]
        c.metrics = [m for m, v in self.metric_vars.items() if v.get()]
        c.plots = {k: bool(v.get()) for k, v in self.plot_vars.items()}
        return c

    def config_to_gui(self, c: Config):
        for k, var in self.v.items():
            if not hasattr(c, k):
                continue
            val = getattr(c, k)
            if k == "missing_values":
                val = ", ".join(f"{x:g}" for x in val)
            elif k in ("test_years", "val_years"):
                val = ", ".join(str(x) for x in val)
            try:
                var.set(val)
            except tk.TclError:
                pass
        lvl = next((n for n, t in VIF_PRESETS.items() if abs(t - c.vif_threshold) < 1e-9), "Custom")
        self.v["vif_level"].set(lvl)
        for n, var in self.model_vars.items():
            var.set((not self.status[n]) and (not c.models or n in c.models))
        for m, var in self.metric_vars.items():
            var.set(m in c.metrics)
        for p, var in self.plot_vars.items():
            var.set(c.plots.get(p, True))
        self._on_vif_level()
        self._on_preset()
        if c.tuning_preset not in TUNING_PRESETS:
            for k in ("n_trials_tabular", "n_trials_deep", "max_epochs", "patience"):
                self.v[k].set(getattr(c, k))
        self._on_split_mode()
        if c.input_path and os.path.exists(c.input_path):
            self.load_columns(keep_selection=c.feature_cols or None, keep_protected=c.vif_protected)

    # ============================================================ buttons
    def on_save(self):
        try:
            c = self.gui_to_config()
        except ValueError as e:
            messagebox.showerror("Invalid setting", str(e))
            return
        p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Settings", "*.json")],
                                         initialfile="combiml_settings.json")
        if p:
            c.save(p)
            self.set_status(f"Settings saved: {os.path.basename(p)}")

    def on_about(self):
        email = "fhyuancn@gmail.com"          # <- your address
        msg = (f"CombiML {__version__}\n"
               "Automated hybrid machine-learning modelling\n\n"
               f"Author: Fenghui Yuan\n Contact: {email}\n\n")
        if messagebox.askyesno("About CombiML", msg):
            webbrowser.open(f"mailto:{email}?subject=CombiML")

    def on_load(self):
        p = filedialog.askopenfilename(filetypes=[("Settings", "*.json"), ("All files", "*.*")])
        if p:
            try:
                self.config_to_gui(Config.load(p))
                self.set_status(f"Settings loaded: {os.path.basename(p)}")
            except Exception as e:
                messagebox.showerror("Could not load settings", str(e))

    def on_reset(self):
        keep = {k: self.v[k].get() for k in ("input_path", "sheet_name", "output_dir")}
        c = Config()
        for k, val in keep.items():
            setattr(c, k, val)
        self.config_to_gui(c)
        self.set_status("Defaults restored")

    def on_run(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            cfg = self.gui_to_config()
        except ValueError as e:
            messagebox.showerror("Invalid setting", str(e))
            return
        if cfg.tuning_preset in TUNING_PRESETS:
            cfg.apply_tuning_preset()
        errs = cfg.validate()
        if not cfg.models:
            errs.append("No model selected (tab 3).")
        if not cfg.metrics:
            errs.append("No metric selected (tab 8).")
        if errs:
            messagebox.showerror("Please fix these settings", "\n".join("• " + e for e in errs))
            return
        self.stop_event.clear()
        self.btn_run.state(["disabled"])
        self.btn_stop.state(["!disabled"])
        self.prog["value"] = 0
        self._clear_log()
        self._run_t0 = time.time()
        self._append_log(f"Run started {time.strftime('%Y-%m-%d %H:%M:%S')}: "
                         f"{len(cfg.models)} models, preset {cfg.tuning_preset}, device {cfg.device}.")
        self.set_status("Starting ...")
        self.nb.select(self.tab_frames["_tab_run"])
        self.worker = threading.Thread(target=self._work, args=(cfg,), daemon=True)
        self.worker.start()

    def on_stop(self):
        self.stop_event.set()
        self.set_status("Stopping after the current step…")

    def _work(self, cfg):
        """Runs in a background thread. EVERYTHING is inside try/except so an
        error can never kill the thread silently (the log would stay empty)."""
        def log(m):
            self.q.put(("log", m))
            try:                                   # also show in the black console window
                print(m, flush=True)
            except Exception:
                pass

        Cancelled = None
        try:
            log("Loading the modelling libraries (can take up to a minute the first time) ...")
            from .pipeline import Pipeline
            from .tuning import Cancelled
            log("Libraries loaded. Starting the run.")
            p = Pipeline(cfg, log=log,
                         progress=lambda pct, msg="": self.q.put(("prog", (pct, msg))),
                         stop_event=self.stop_event)
            res = p.run()
            self.q.put(("done", res["run_dir"]))
        except BaseException as e:                 # noqa: BLE001 — must report everything
            if Cancelled is not None and isinstance(e, Cancelled):
                log("Run stopped by user.")
                self.q.put(("stopped", None))
                return
            tb = traceback.format_exc()
            log("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
            log(tb)
            self.q.put(("error", f"{type(e).__name__}: {e}"))

    def _poll(self):
        """Move messages from the worker thread into the window. Re-arms itself in
        'finally' so an error here can never stop the log from updating."""
        try:
            for _ in range(500):                   # keep the window responsive
                try:
                    kind, val = self.q.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._handle(kind, val)
                except Exception:
                    tb = traceback.format_exc()
                    print(tb, flush=True)
                    try:
                        self._append_log("[window error while showing a message]\n" + tb)
                    except Exception:
                        pass
            if self.worker is not None and self.worker.is_alive():
                el = int(time.time() - self._run_t0)
                h, r = divmod(el, 3600)
                self.status_lbl.config(text=f"{self._status_msg[:44]}  |  {h}:{r // 60:02d}:{r % 60:02d}")
        finally:
            self.after(150, self._poll)

    def _handle(self, kind, val):
        if kind == "log":
            self._append_log(val)
        elif kind == "prog":
            self.prog["value"] = val[0]
            if val[1]:
                self.set_status(val[1])
        elif kind in ("done", "stopped", "error"):
            self.btn_run.state(["!disabled"])
            self.btn_stop.state(["disabled"])
            if kind == "done":
                self.last_run_dir = val
                self.set_status("Finished")
                self._load_results(val)
                self.nb.select(self.tab_frames["_tab_results"])
            elif kind == "error":
                self.set_status("Failed — see Run log")
                messagebox.showerror("Run failed", val[:1500])
            else:
                self.set_status("Stopped")

    # ============================================================ log & results
    def _append_log(self, text):
        self.log_box.config(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def _clear_log(self):
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.config(state="disabled")

    def set_status(self, text):
        self._status_msg = text
        self.status_lbl.config(text=text[:60])

    def _load_previous(self):
        d = filedialog.askdirectory(title="Select a run folder (contains report.html)")
        if d and os.path.exists(os.path.join(d, "5_metrics", "model_ranking.csv")):
            self.last_run_dir = d
            self._load_results(d)
        elif d:
            messagebox.showwarning("Not a run folder", "That folder has no 5_metrics/model_ranking.csv.")

    def _load_results(self, run_dir):
        import pandas as pd
        rank = pd.read_csv(os.path.join(run_dir, "5_metrics", "model_ranking.csv"))
        self.rank_tv.delete(*self.rank_tv.get_children())
        self.rank_tv["columns"] = list(rank.columns)
        for c in rank.columns:
            self.rank_tv.heading(c, text=c)
            self.rank_tv.column(c, width=110 if c in ("model", "family") else 75, stretch=True)
        for _, r in rank.iterrows():
            self.rank_tv.insert("", "end", values=[f"{x:.4g}" if isinstance(x, float) else x for x in r])
        fd = os.path.join(run_dir, "7_figures")
        self.fig_paths = sorted(os.path.join(fd, f) for f in os.listdir(fd)) if os.path.isdir(fd) else []
        self.fig_lb.delete(0, "end")
        for p in self.fig_paths:
            self.fig_lb.insert("end", os.path.basename(p))
        if self.fig_paths:
            self.fig_lb.select_set(0)
            self._show_figure()

    def _current_fig(self):
        sel = self.fig_lb.curselection()
        return self.fig_paths[sel[0]] if sel and sel[0] < len(self.fig_paths) else None

    def _open_figure(self):
        open_path(self._current_fig())

    def _open_report(self):
        if self.last_run_dir:
            from pathlib import Path
            rep = Path(self.last_run_dir, "report.html").resolve()
            if rep.exists():
                webbrowser.open(rep.as_uri())

    def _show_figure(self):
        p = self._current_fig()
        self.canvas.delete("all")
        if not p:
            return
        if not p.lower().endswith(".png"):
            self.canvas.create_text(20, 20, anchor="nw", text="Preview only for PNG — use 'Open figure'.")
            return
        try:
            img = tk.PhotoImage(file=p)
        except tk.TclError as e:
            self.canvas.create_text(20, 20, anchor="nw", text=f"Cannot preview: {e}")
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        k = max(1, math.ceil(max(img.width() / cw, img.height() / ch)))
        self._img = img.subsample(k, k) if k > 1 else img
        self.canvas.create_image(cw // 2, ch // 2, image=self._img, anchor="center")


def main():
    if sys.platform.startswith("win"):
        try:  # crisp text on high-DPI Windows screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
