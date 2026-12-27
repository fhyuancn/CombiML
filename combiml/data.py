from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config

# columns that look like calendar fields; excluded from the DEFAULT feature set
CALENDAR_NAMES = {"year", "month", "day", "doy", "hour", "minute", "dayofyear",
                  "week", "timestamp", "timestamp_start", "timestamp_end",
                  "date", "datetime", "time"}
DATE_HINTS = ("date", "time", "timestamp", "datetime")


def _noop(*_a, **_k):
    pass


# ----------------------------------------------------------------- loading
def load_table(path: str, sheet_name: str = "") -> pd.DataFrame:
    """Read CSV / TXT / TSV / XLSX / XLS into a DataFrame."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        sheet = sheet_name if sheet_name else 0
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        # sep=None lets pandas sniff comma / tab / semicolon / whitespace
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=1, how="all")
    return df


def guess_date_column(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if any(h in c.lower() for h in DATE_HINTS):
            return c
    return None


def parse_dates(s: pd.Series, fmt: str = "") -> pd.Series:
    """Parse a date column. Handles explicit formats, AmeriFlux YYYYMMDDHHMM
    integers, YYYYMMDD integers, and common text dates (e.g. 4/25/09)."""
    if fmt:
        return pd.to_datetime(s.astype(str).str.strip(), format=fmt, errors="coerce")
    st = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    if st.str.fullmatch(r"\d{12}").mean() > 0.9:
        return pd.to_datetime(st, format="%Y%m%d%H%M", errors="coerce")
    if st.str.fullmatch(r"\d{8}").mean() > 0.9:
        return pd.to_datetime(st, format="%Y%m%d", errors="coerce")
    for f in ("%m/%d/%y", "%m/%d/%Y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S",
              "%d/%m/%Y", "%Y/%m/%d"):
        out = pd.to_datetime(st, format=f, errors="coerce")
        if out.notna().mean() > 0.95:
            return out
    try:
        return pd.to_datetime(st, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(st, errors="coerce")


def default_features(df: pd.DataFrame, target: str, date_col: Optional[str]) -> List[str]:
    feats = []
    for c in df.columns:
        if c in (target, date_col):
            continue
        if c.lower() in CALENDAR_NAMES:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feats.append(c)
    return feats


# ------------------------------------------------------------- dataset
@dataclass
class Dataset:
    df: pd.DataFrame                    # cleaned, sorted, one row per sample
    dates: Optional[pd.Series]
    target: str
    features: List[str]                 # candidate features (before VIF)
    split: np.ndarray                   # 'train' / 'val' / 'test' per row
    info: Dict = field(default_factory=dict)

    @property
    def y(self) -> np.ndarray:
        return self.df[self.target].to_numpy(dtype=float)

    def idx(self, part: str) -> np.ndarray:
        return np.where(self.split == part)[0]


def prepare_dataset(cfg: Config, log: Callable = _noop) -> Dataset:
    df = load_table(cfg.input_path, cfg.sheet_name)
    n_raw = len(df)
    log(f"Loaded {n_raw:,} rows x {df.shape[1]} columns from {os.path.basename(cfg.input_path)}")

    if cfg.target_col not in df.columns:
        raise ValueError(f"Target column '{cfg.target_col}' not found. "
                         f"Columns are: {list(df.columns)}")

    # ---- date column
    date_col = None
    if cfg.date_col and cfg.date_col.lower() not in ("none", ""):
        date_col = guess_date_column(df) if cfg.date_col.lower() == "auto" else cfg.date_col
        if date_col and date_col not in df.columns:
            raise ValueError(f"Date column '{date_col}' not found.")
    dates = None
    if date_col:
        d = parse_dates(df[date_col], cfg.date_format)
        ok = d.notna().mean()
        if ok < 0.5:
            log(f"[warn] Could not parse '{date_col}' as dates ({ok:.0%} parsed); "
                f"continuing without dates (temporal plots and by-year split disabled).")
            date_col = None
        else:
            df["__date__"] = d
            df = df[df["__date__"].notna()].sort_values("__date__").reset_index(drop=True)
            log(f"Date column: '{date_col}'  ({df['__date__'].min().date()} to "
                f"{df['__date__'].max().date()})")

    # ---- numeric coercion + missing-value codes
    feats = cfg.feature_cols or default_features(df, cfg.target_col, date_col)
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found: {missing}")
    cols = feats + [cfg.target_col]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        for mv in cfg.missing_values or []:
            df.loc[np.isclose(df[c], float(mv), equal_nan=False), c] = np.nan

    # ---- target: never filled; rows without a target are dropped
    n_before = len(df)
    df = df[df[cfg.target_col].notna()].reset_index(drop=True)
    log(f"Rows with a valid target: {len(df):,} (dropped {n_before - len(df):,} without target)")

    # ---- drivers: fill or drop gaps
    gaps = df[feats].isna().sum()
    if gaps.sum():
        log("Missing values in features: " +
            ", ".join(f"{k}={v}" for k, v in gaps[gaps > 0].items()))
    if cfg.driver_gap_method == "interpolate":
        df[feats] = df[feats].interpolate(limit=max(cfg.max_interp_gap, 1),
                                          limit_direction="both")
    elif cfg.driver_gap_method == "median":
        df[feats] = df[feats].fillna(df[feats].median())
    n_before = len(df)
    df = df.dropna(subset=feats).reset_index(drop=True)
    if n_before - len(df):
        log(f"Dropped {n_before - len(df):,} rows with remaining feature gaps.")

    # ---- optional seasonal encoding
    if cfg.add_season_features and "__date__" in df.columns:
        doy = df["__date__"].dt.dayofyear
        df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        feats = feats + ["doy_sin", "doy_cos"]

    # drop constant features (break VIF and scaling)
    const = [f for f in feats if df[f].nunique() <= 1]
    if const:
        log(f"Removing constant features: {const}")
        feats = [f for f in feats if f not in const]
    if len(df) < 30:
        raise ValueError(f"Only {len(df)} usable rows after cleaning; need at least 30.")
    if not feats:
        raise ValueError("No usable feature columns.")

    dates = df["__date__"] if "__date__" in df.columns else None
    split = make_split(df, dates, cfg, log)
    info = dict(n_raw=n_raw, n_used=len(df), date_col=date_col)
    return Dataset(df=df, dates=dates, target=cfg.target_col, features=feats,
                   split=split, info=info)


# ------------------------------------------------------------- splitting
def make_split(df: pd.DataFrame, dates: Optional[pd.Series], cfg: Config,
               log: Callable = _noop) -> np.ndarray:
    n = len(df)
    split = np.array(["train"] * n, dtype=object)
    mode = cfg.split_mode
    if mode == "by_year" and dates is None:
        log("[warn] by_year split needs dates; falling back to chronological.")
        mode = "chronological"

    if mode == "chronological":
        n_tr = int(round(cfg.train_frac * n))
        n_va = int(round(cfg.val_frac * n))
        split[n_tr:n_tr + n_va] = "val"
        split[n_tr + n_va:] = "test"
    elif mode == "random":
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(n)
        n_tr = int(round(cfg.train_frac * n))
        n_va = int(round(cfg.val_frac * n))
        split[perm[n_tr:n_tr + n_va]] = "val"
        split[perm[n_tr + n_va:]] = "test"
    elif mode == "by_year":
        yrs = dates.dt.year.to_numpy()
        test_mask = np.isin(yrs, [int(y) for y in cfg.test_years])
        split[test_mask] = "test"
        if cfg.val_years:
            split[np.isin(yrs, [int(y) for y in cfg.val_years]) & ~test_mask] = "val"
        else:
            rest = np.where(~test_mask)[0]           # chronological order
            share = cfg.val_frac / max(cfg.train_frac + cfg.val_frac, 1e-9)
            n_va = int(round(share * len(rest)))
            if n_va:
                split[rest[-n_va:]] = "val"
    else:
        raise ValueError(f"Unknown split mode {cfg.split_mode}")

    counts = {p: int((split == p).sum()) for p in ("train", "val", "test")}
    log(f"Split ({mode}): train={counts['train']:,}  val={counts['val']:,}  test={counts['test']:,}")
    for p, c in counts.items():
        if c < 5:
            raise ValueError(f"The '{p}' set has only {c} rows; adjust the split settings.")
    return split


# ------------------------------------------------------------- arrays
@dataclass
class Arrays:
    features: List[str]
    X_tab: np.ndarray          # (n, F*(lags+1))
    X_seq: np.ndarray          # (n, L, F)
    y: np.ndarray              # scaled target
    y_raw: np.ndarray
    split: np.ndarray
    tab_names: List[str]
    tab_feature_of: List[int]  # base-feature index of each tabular column
    y_mean: float
    y_std: float
    x_scaler: object = None

    def part(self, p: str):
        i = np.where(self.split == p)[0]
        return i

    def y_inverse(self, ys: np.ndarray) -> np.ndarray:
        return np.asarray(ys, dtype=float) * self.y_std + self.y_mean


def _make_scaler(kind: str):
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
    return {"standard": StandardScaler, "minmax": MinMaxScaler,
            "robust": RobustScaler}.get(kind, StandardScaler)()


def build_arrays(ds: Dataset, features: List[str], cfg: Config) -> Arrays:
    """Scale (fitted on TRAIN rows only, no leakage) and build tabular and
    sequence inputs for every row. Windows look back over preceding rows;
    the first rows are padded by repeating the first available row."""
    X = ds.df[features].to_numpy(dtype=float)
    tr = ds.idx("train")
    sc = _make_scaler(cfg.scaling).fit(X[tr])
    Xs = sc.transform(X).astype(np.float32)

    y_raw = ds.y
    y_mean, y_std = float(np.mean(y_raw[tr])), float(np.std(y_raw[tr]) or 1.0)
    y = ((y_raw - y_mean) / y_std).astype(np.float32)

    X_tab, X_seq, names, owner = make_inputs(Xs, features, cfg.lookback, cfg.tabular_lags)
    return Arrays(features=list(features), X_tab=X_tab, X_seq=X_seq,
                  y=y, y_raw=y_raw, split=ds.split, tab_names=names,
                  tab_feature_of=owner, y_mean=y_mean, y_std=y_std, x_scaler=sc)


def make_inputs(Xs: np.ndarray, features: List[str], lookback: int, lags: int):
    """Scaled feature matrix -> (X_tab, X_seq, tab_names, tab_owner)."""
    n, F = Xs.shape
    L = max(int(lookback), 1)
    padded = np.vstack([np.repeat(Xs[:1], L - 1, axis=0), Xs]) if L > 1 else Xs
    idx = np.arange(n)[:, None] + np.arange(L)[None, :]
    X_seq = padded[idx].astype(np.float32)               # (n, L, F)
    lags = max(int(lags), 0)
    blocks, names, owner = [Xs], list(features), list(range(F))
    for k in range(1, lags + 1):
        sh = np.vstack([np.repeat(Xs[:1], k, axis=0), Xs[:-k]])
        blocks.append(sh)
        names += [f"{f}_lag{k}" for f in features]
        owner += list(range(F))
    return np.hstack(blocks).astype(np.float32), X_seq, names, owner
