from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd


def make_example_data(path: str, start="2012-01-01", end="2019-12-31", seed=0) -> str:
    """Daily 'ecosystem flux'-like data: seasonal drivers, a target that depends
    non-linearly on soil temperature and lagged moisture, a collinear duplicate
    driver (to exercise the VIF filter), -9999 missing codes and data gaps."""
    rng = np.random.default_rng(seed)
    d = pd.date_range(start, end, freq="D")
    n = len(d)
    doy = d.dayofyear.to_numpy()
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)
    TA = 6 + 14 * season + rng.normal(0, 2.5, n)
    TS = 7 + 10 * np.sin(2 * np.pi * (doy - 125) / 365.25) + rng.normal(0, 0.8, n)
    PPFD = np.clip(420 + 330 * season + rng.normal(0, 90, n), 5, None)
    RH = np.clip(72 - 10 * season + rng.normal(0, 8, n), 20, 100)
    WS = np.abs(rng.normal(2.5, 1.0, n))
    PREC = rng.gamma(0.6, 3.0, n) * (rng.random(n) < 0.4)
    WTD = pd.Series(PREC - 0.9).rolling(20, min_periods=1).mean().to_numpy() * 3  # moisture memory
    VPD = 0.6108 * np.exp(17.27 * TA / (TA + 237.3)) * (1 - RH / 100)
    TA_2m = TA + rng.normal(0, 0.15, n)                       # near-duplicate of TA
    y = (3 * np.exp(0.11 * (TS - 5)) * (1 + 0.25 * np.tanh(WTD)) + 0.004 * PPFD
         + 0.6 * pd.Series(TS).shift(3).bfill().to_numpy() + rng.normal(0, 1.6, n))
    y = np.clip(y, 0, None)
    df = pd.DataFrame({"date": d.strftime("%m/%d/%y"), "FLUX": y.round(3), "TA": TA.round(2),
                       "TA_2m": TA_2m.round(2), "TS": TS.round(2), "PPFD": PPFD.round(1),
                       "RH": RH.round(1), "VPD": VPD.round(3), "WS": WS.round(2),
                       "PREC": PREC.round(2)})
    gap = rng.random(n) < 0.25                                # 25 % target gaps
    df.loc[gap, "FLUX"] = -9999
    df.loc[rng.random(n) < 0.02, "RH"] = -9999                # a few driver gaps
    df.to_csv(path, index=False)
    return path


def run_selftest(out_dir: str | None = None, quick: bool = True) -> int:
    from .config import Config
    from .models import model_status
    from .pipeline import Pipeline

    out_dir = out_dir or os.path.join(tempfile.gettempdir(), "combiml_selftest")
    os.makedirs(out_dir, exist_ok=True)
    data = make_example_data(os.path.join(out_dir, "example_data.csv"))
    print("Model availability:")
    for n, s in model_status().items():
        print(f"  {n:12s} {'OK' if not s else s}")
    cfg = Config(input_path=data, output_dir=out_dir, run_name="selftest", target_col="FLUX",
                 tuning_preset="Custom", n_trials_tabular=3 if quick else 15,
                 n_trials_deep=2 if quick else 8, max_epochs=25 if quick else 80,
                 patience=6, shap_max_samples=40, importance_repeats=2, fig_dpi=110,
                 lookback=5)
    res = Pipeline(cfg).run()
    figs = res["figures"]
    print(f"\nSELF-TEST PASSED: {len(res['ranking'])} models evaluated, {len(figs)} figures.")
    print(f"Open: {os.path.join(res['run_dir'], 'report.html')}")
    return 0
