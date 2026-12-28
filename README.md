# CombiML 1.0

Automated hybrid machine-learning modelling for time-series and tabular data, with a
desktop window for Windows.

**What it does, in one run:** loads your data → screens features for multicollinearity
(VIF) → splits into train / validation / test → searches hyperparameters for every chosen
model → builds hybrid models automatically → evaluates everything on held-out test data →
explains the models (permutation importance, SHAP) → writes figures, tables and an HTML report.

## Quick start (Windows)

1. Install Python 3.10, 3.11 or 3.12 from python.org (tick **Add python.exe to PATH**).
2. Unzip this folder somewhere without special characters in the path, e.g. `C:\CombiML`.
3. Double-click **`install_windows.bat`** (needs internet, ~5–15 min). Choose GPU or CPU PyTorch.
4. Double-click **`launch_gui.bat`**.
5. In tab 1, browse to your data file and press **Load columns**, pick the target, then **Run**.

To try it first: load `examples\example_settings.json` with **Load settings…** and press Run.

## Files

| File | Purpose |
|---|---|
| `install_windows.bat` | one-time setup (private environment in `.venv`) |
| `launch_gui.bat` | start the program |
| `run_selftest.bat` | check the installation on synthetic data |
| `run_from_settings.bat` | run a saved settings file without the window |
| `CombiML/` | the Python package |
| `examples/` | synthetic example data and settings |
| `docs/` | User Guide, Input Data Format Guide, Output Files Reference (Word) |

## Command line

```
python -m CombiML                      # window
python -m CombiML --cli settings.json  # no window
python -m CombiML --selftest           # installation check
python -m CombiML --make-example my.csv
```

## Models

Tree ensembles (RF, ExtraTrees), gradient boosting (HistGB, XGBoost, LightGBM),
kernel/linear (SVR, KNN, Ridge), feed-forward (MLP, FCN), convolutional (CNN, TCN),
recurrent (GRU, LSTM) and attention (Transformer) — plus three automatic hybrids
(weighted ensemble, stacking ensemble, residual hybrid). Models whose package is missing
are greyed out in the window; everything else still runs.

See `docs/` for full instructions.

## Citation

Fenghui Yuan. (2026). CombiML v1.0 [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25701634

## Contact

Fenghui Yuan (fyuan@umn.edu)

