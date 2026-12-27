from __future__ import annotations

import os

import numpy as np
import pandas as pd


def load_preprocessing(run_dir: str) -> dict:
    import joblib
    return joblib.load(os.path.join(run_dir, "3_models", "preprocessing.joblib"))


def _prepare(prep: dict, data) -> tuple:
    from .data import load_table, make_inputs
    df = load_table(data) if isinstance(data, str) else data.copy()
    feats = prep["features"]
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ValueError(f"New data lacks feature columns: {missing}")
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    for mv in prep.get("missing_values", []):
        X = X.mask(np.isclose(X, float(mv)))
    X = X.interpolate(limit_direction="both").fillna(X.median())
    Xs = prep["x_scaler"].transform(X.to_numpy(dtype=float)).astype(np.float32)
    X_tab, X_seq, _, _ = make_inputs(Xs, feats, prep["lookback"], prep["tabular_lags"])
    return X_tab, X_seq


def predict_new(run_dir: str, model_name: str, data) -> np.ndarray:
    """Predictions in original target units for every row of `data`
    (a file path or a DataFrame)."""
    prep = load_preprocessing(run_dir)
    X_tab, X_seq = _prepare(prep, data)
    mdir = os.path.join(run_dir, "3_models")
    pt, jl = os.path.join(mdir, f"{model_name}.pt"), os.path.join(mdir, f"{model_name}.joblib")
    if os.path.exists(pt):
        import torch
        from .models_deep import TorchRegressor, _build_module
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        m = TorchRegressor(ck["arch"], ck["params"])
        m.module = _build_module(ck["arch"], X_seq.shape[2], X_seq.shape[1], ck["params"])
        m.module.load_state_dict(ck["state_dict"])
        ys = m.predict(X_seq)
    elif os.path.exists(jl):
        import joblib
        ys = joblib.load(jl).predict(X_tab)
    else:
        raise FileNotFoundError(f"No saved model '{model_name}' in {mdir}")
    return np.asarray(ys, dtype=float) * prep["y_std"] + prep["y_mean"]
