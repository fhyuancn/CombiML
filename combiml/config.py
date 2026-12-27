from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List

# ------------------------------------------------------------------ presets
VIF_PRESETS = {"Strict": 5.0, "Standard": 10.0, "Lenient": 20.0}

# n_trials for tabular / deep models, max epochs, early-stopping patience
TUNING_PRESETS = {
    "Fast":       dict(n_trials_tabular=10,  n_trials_deep=5,  max_epochs=60,  patience=10),
    "Balanced":   dict(n_trials_tabular=30,  n_trials_deep=15, max_epochs=150, patience=20),
    "Thorough":   dict(n_trials_tabular=80,  n_trials_deep=40, max_epochs=300, patience=30),
    "Exhaustive": dict(n_trials_tabular=200, n_trials_deep=80, max_epochs=500, patience=40),
}

ALL_METRICS = ["R2", "RMSE", "MAE", "NSE", "KGE", "r", "PBIAS", "alpha", "MAPE"]

PLOT_OPTIONS = {
    "metrics_comparison": "Evaluation metrics compared across models",
    "scatter":            "Observed vs predicted scatter (per model)",
    "timeseries":         "Observed vs predicted time series (top models)",
    "feature_importance": "Permutation feature importance (all models)",
    "shap":               "SHAP analysis (needs the 'shap' package)",
    "overfitting":        "Overfitting check: train vs validation vs test",
    "learning_curves":    "Learning curves (deep-learning models)",
    "temporal_patterns":  "Temporal patterns: monthly cycle & residuals",
    "cumulative":         "Cumulative sums per year (budget view)",
    "taylor":             "Taylor diagram",
    "residuals":          "Residual distributions",
}


@dataclass
class Config:
    # ---- paths & data ------------------------------------------------------
    input_path: str = ""
    sheet_name: str = ""                 # Excel only; blank = first sheet
    output_dir: str = ""
    run_name: str = ""                   # blank = timestamp
    date_col: str = "auto"               # "auto", "none", or a column name
    date_format: str = ""                # blank = auto-detect
    target_col: str = ""
    feature_cols: List[str] = field(default_factory=list)   # empty = all numeric
    missing_values: List[float] = field(default_factory=lambda: [-9999.0])
    driver_gap_method: str = "interpolate"   # interpolate | median | drop
    max_interp_gap: int = 5

    # ---- features ----------------------------------------------------------
    vif_enabled: bool = True
    vif_threshold: float = 10.0
    vif_protected: List[str] = field(default_factory=list)
    scaling: str = "standard"            # standard | minmax | robust
    lookback: int = 7                    # time steps seen by sequence models
    tabular_lags: int = 0                # lagged copies of drivers for tabular models
    add_season_features: bool = False    # sin/cos day-of-year features

    # ---- models ------------------------------------------------------------
    models: List[str] = field(default_factory=list)          # empty = all available
    deep_loss: str = "mse"               # mse | huber | mae

    # ---- hybrid ------------------------------------------------------------
    hybrid_weighted: bool = True
    hybrid_stacking: bool = True
    hybrid_residual: bool = True
    hybrid_top_k: int = 3
    residual_base: str = "auto"          # auto or a model name
    residual_learner: str = "auto"       # auto or a model name

    # ---- tuning ------------------------------------------------------------
    tuning_preset: str = "Balanced"
    n_trials_tabular: int = 30
    n_trials_deep: int = 15
    max_epochs: int = 150
    patience: int = 20
    tuning_metric: str = "RMSE"
    timeout_per_model: int = 0           # seconds; 0 = no limit
    refit_on_trainval: bool = True
    seed: int = 42

    # ---- hardware ----------------------------------------------------------
    device: str = "auto"                 # auto | cpu | gpu
    n_jobs: int = -1
    batch_size: int = 64

    # ---- split -------------------------------------------------------------
    split_mode: str = "chronological"    # chronological | random | by_year
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    test_years: List[int] = field(default_factory=list)
    val_years: List[int] = field(default_factory=list)

    # ---- evaluation & plots -------------------------------------------------
    metrics: List[str] = field(default_factory=lambda: list(ALL_METRICS))
    ranking_metric: str = "KGE"
    plots: Dict[str, bool] = field(default_factory=lambda: {k: True for k in PLOT_OPTIONS})
    top_n_timeseries: int = 4
    shap_max_samples: int = 200
    importance_repeats: int = 5
    fig_dpi: int = 200
    fig_format: str = "png"              # png | pdf | svg
    save_models: bool = True
    svr_max_rows: int = 30000            # SVR is skipped above this many training rows

    # ------------------------------------------------------------- helpers
    def apply_tuning_preset(self) -> None:
        if self.tuning_preset in TUNING_PRESETS:
            for k, v in TUNING_PRESETS[self.tuning_preset].items():
                setattr(self, k, v)

    def validate(self) -> List[str]:
        """Return a list of human-readable problems (empty list = OK)."""
        errs = []
        if not self.input_path:
            errs.append("No input data file selected.")
        if not self.output_dir:
            errs.append("No output folder selected.")
        if not self.target_col:
            errs.append("No target (y) column selected.")
        if self.split_mode in ("chronological", "random"):
            tot = self.train_frac + self.val_frac + self.test_frac
            if abs(tot - 1.0) > 1e-6:
                errs.append(f"Train + validation + test fractions must sum to 1 (now {tot:.2f}).")
            if min(self.train_frac, self.val_frac, self.test_frac) <= 0:
                errs.append("Each of train / validation / test fractions must be > 0.")
        if self.split_mode == "by_year" and not self.test_years:
            errs.append("Split mode 'by_year' needs at least one test year.")
        if self.vif_enabled and self.vif_threshold < 1:
            errs.append("VIF threshold must be >= 1.")
        if self.lookback < 1:
            errs.append("Lookback must be >= 1.")
        if self.ranking_metric not in ALL_METRICS:
            errs.append(f"Unknown ranking metric {self.ranking_metric}.")
        return errs

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                if k == "plots":
                    merged = dict(cfg.plots)
                    merged.update(v or {})
                    v = merged
                setattr(cfg, k, v)
        return cfg
