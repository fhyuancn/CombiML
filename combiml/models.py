from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from .models_deep import TorchRegressor, torch_available


def _has(pkg: str) -> bool:
    try:
        importlib.import_module(pkg)
        return True
    except Exception:
        return False


@dataclass
class ModelSpec:
    name: str
    family: str
    kind: str                         # "tabular" or "sequence"
    description: str
    requires: str | None
    defaults: Dict
    space: Dict
    builder: Callable = field(repr=False, default=None)

    @property
    def available(self) -> bool:
        return self.requires is None or _has(self.requires)

    def build(self, params: Dict, ctx: Dict):
        p = dict(self.defaults)
        p.update(params or {})
        return self.builder(p, ctx)


# ------------------------------------------------------------ tabular builders
def _rf(p, c):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"] or None,
                                 min_samples_leaf=int(p["min_samples_leaf"]),
                                 max_features=p["max_features"], n_jobs=c["n_jobs"],
                                 random_state=c["seed"])


def _et(p, c):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=int(p["n_estimators"]), max_depth=p["max_depth"] or None,
                               min_samples_leaf=int(p["min_samples_leaf"]),
                               max_features=p["max_features"], n_jobs=c["n_jobs"],
                               random_state=c["seed"])


def _hgb(p, c):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(learning_rate=float(p["learning_rate"]),
                                         max_iter=int(p["max_iter"]),
                                         max_leaf_nodes=int(p["max_leaf_nodes"]),
                                         min_samples_leaf=int(p["min_samples_leaf"]),
                                         l2_regularization=float(p["l2_regularization"]),
                                         random_state=c["seed"])


def _xgb(p, c):
    import xgboost as xgb
    kw = dict(n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
              learning_rate=float(p["learning_rate"]), subsample=float(p["subsample"]),
              colsample_bytree=float(p["colsample_bytree"]),
              min_child_weight=float(p["min_child_weight"]), reg_lambda=float(p["reg_lambda"]),
              tree_method="hist", n_jobs=c["n_jobs"], random_state=c["seed"], verbosity=0)
    if c.get("device") == "cuda":
        kw["device"] = "cuda"          # XGBoost >= 2.0
    return xgb.XGBRegressor(**kw)


def _lgbm(p, c):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=int(p["n_estimators"]), num_leaves=int(p["num_leaves"]),
                             learning_rate=float(p["learning_rate"]),
                             subsample=float(p["subsample"]), subsample_freq=1,
                             colsample_bytree=float(p["colsample_bytree"]),
                             min_child_samples=int(p["min_child_samples"]),
                             n_jobs=c["n_jobs"], random_state=c["seed"], verbose=-1)


def _svr(p, c):
    from sklearn.svm import SVR
    return SVR(C=float(p["C"]), epsilon=float(p["epsilon"]), gamma=p["gamma"])


def _knn(p, c):
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(n_neighbors=int(p["n_neighbors"]), weights=p["weights"],
                               n_jobs=c["n_jobs"])


def _ridge(p, c):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=float(p["alpha"]))


def _mlp(p, c):
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(hidden_layer_sizes=tuple([int(p["units"])] * int(p["layers"])),
                        alpha=float(p["alpha"]), learning_rate_init=float(p["lr"]),
                        max_iter=int(c.get("max_epochs", 300)), early_stopping=True,
                        n_iter_no_change=int(c.get("patience", 20)), random_state=c["seed"])


def _deep(arch):
    def build(p, c):
        return TorchRegressor(arch, p, max_epochs=c["max_epochs"], patience=c["patience"],
                              batch_size=int(p.get("batch_size", c["batch_size"])),
                              device=c["device"], loss=c.get("loss", "mse"), seed=c["seed"],
                              epoch_cb=c.get("epoch_cb"))
    return build


_DEEP_COMMON = {"hidden": ("cat", [32, 64, 128]), "layers": ("int", 1, 3),
                "dropout": ("float", 0.0, 0.4), "lr": ("float", 1e-4, 5e-3, "log"),
                "weight_decay": ("float", 1e-7, 1e-3, "log")}
_DEEP_DEFAULTS = {"hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-6}

REGISTRY: Dict[str, ModelSpec] = {}


def _reg(spec: ModelSpec):
    REGISTRY[spec.name] = spec


# ---- tree ensembles
_reg(ModelSpec("RF", "Tree ensemble", "tabular", "Random Forest", None,
               dict(n_estimators=300, max_depth=0, min_samples_leaf=2, max_features=1.0),
               dict(n_estimators=("int", 100, 800), max_depth=("int", 0, 30),
                    min_samples_leaf=("int", 1, 10), max_features=("cat", ["sqrt", 0.5, 0.8, 1.0])),
               _rf))
_reg(ModelSpec("ExtraTrees", "Tree ensemble", "tabular", "Extremely Randomized Trees", None,
               dict(n_estimators=300, max_depth=0, min_samples_leaf=2, max_features=1.0),
               dict(n_estimators=("int", 100, 800), max_depth=("int", 0, 30),
                    min_samples_leaf=("int", 1, 10), max_features=("cat", ["sqrt", 0.5, 0.8, 1.0])),
               _et))
# ---- gradient boosting
_reg(ModelSpec("HistGB", "Gradient boosting", "tabular", "scikit-learn histogram gradient boosting",
               None,
               dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=20,
                    l2_regularization=1e-6),
               dict(learning_rate=("float", 0.01, 0.3, "log"), max_iter=("int", 100, 1000),
                    max_leaf_nodes=("int", 8, 128), min_samples_leaf=("int", 5, 60),
                    l2_regularization=("float", 1e-6, 10.0, "log")),
               _hgb))
_reg(ModelSpec("XGBoost", "Gradient boosting", "tabular", "XGBoost (GPU capable)", "xgboost",
               dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=1.0, reg_lambda=1.0),
               dict(n_estimators=("int", 100, 1200), max_depth=("int", 2, 12),
                    learning_rate=("float", 0.01, 0.3, "log"), subsample=("float", 0.5, 1.0),
                    colsample_bytree=("float", 0.4, 1.0), min_child_weight=("float", 0.5, 20.0, "log"),
                    reg_lambda=("float", 1e-3, 10.0, "log")),
               _xgb))
_reg(ModelSpec("LightGBM", "Gradient boosting", "tabular", "LightGBM", "lightgbm",
               dict(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, min_child_samples=20),
               dict(n_estimators=("int", 100, 1200), num_leaves=("int", 8, 128),
                    learning_rate=("float", 0.01, 0.3, "log"), subsample=("float", 0.5, 1.0),
                    colsample_bytree=("float", 0.4, 1.0), min_child_samples=("int", 5, 60)),
               _lgbm))
# ---- kernel / linear / neighbours
_reg(ModelSpec("SVR", "Kernel / linear", "tabular", "Support vector regression (RBF)", None,
               dict(C=1.0, epsilon=0.1, gamma="scale"),
               dict(C=("float", 0.01, 100.0, "log"), epsilon=("float", 0.01, 0.5, "log"),
                    gamma=("cat", ["scale", "auto"])),
               _svr))
_reg(ModelSpec("KNN", "Kernel / linear", "tabular", "k-nearest neighbours", None,
               dict(n_neighbors=10, weights="distance"),
               dict(n_neighbors=("int", 2, 50), weights=("cat", ["uniform", "distance"])),
               _knn))
_reg(ModelSpec("Ridge", "Kernel / linear", "tabular", "Ridge linear regression (baseline)", None,
               dict(alpha=1.0), dict(alpha=("float", 1e-4, 100.0, "log")), _ridge))
# ---- neural (scikit-learn, always available)
_reg(ModelSpec("MLP", "Feed-forward NN", "tabular", "scikit-learn multilayer perceptron", None,
               dict(units=64, layers=2, alpha=1e-4, lr=1e-3),
               dict(units=("cat", [32, 64, 128, 256]), layers=("int", 1, 3),
                    alpha=("float", 1e-6, 1e-1, "log"), lr=("float", 1e-4, 1e-2, "log")),
               _mlp))
# ---- deep sequence models (PyTorch)
_reg(ModelSpec("FCN", "Feed-forward NN", "sequence", "Fully connected net on the lookback window",
               "torch", dict(_DEEP_DEFAULTS), dict(_DEEP_COMMON), _deep("FCN")))
_reg(ModelSpec("CNN", "Convolutional", "sequence", "1-D convolutional network", "torch",
               dict(_DEEP_DEFAULTS, kernel=3), dict(_DEEP_COMMON, kernel=("cat", [2, 3, 5])),
               _deep("CNN")))
_reg(ModelSpec("TCN", "Convolutional", "sequence", "Temporal convolutional network (dilated, causal)",
               "torch", dict(_DEEP_DEFAULTS, kernel=3), dict(_DEEP_COMMON, kernel=("cat", [2, 3])),
               _deep("TCN")))
_reg(ModelSpec("GRU", "Recurrent", "sequence", "Gated recurrent unit", "torch",
               dict(_DEEP_DEFAULTS), dict(_DEEP_COMMON), _deep("GRU")))
_reg(ModelSpec("LSTM", "Recurrent", "sequence", "Long short-term memory", "torch",
               dict(_DEEP_DEFAULTS), dict(_DEEP_COMMON), _deep("LSTM")))
_reg(ModelSpec("Transformer", "Attention", "sequence", "Transformer encoder", "torch",
               dict(_DEEP_DEFAULTS, d_model=64, heads=4),
               {"d_model": ("cat", [32, 64, 128]), "heads": ("cat", [2, 4]), "layers": ("int", 1, 3),
                "dropout": ("float", 0.0, 0.3), "lr": ("float", 1e-4, 3e-3, "log"),
                "weight_decay": ("float", 1e-7, 1e-3, "log")},
               _deep("Transformer")))

TREE_MODELS = {"RF", "ExtraTrees", "HistGB", "XGBoost", "LightGBM"}


def available_models() -> List[str]:
    return [n for n, s in REGISTRY.items() if s.available]


def model_status() -> Dict[str, str]:
    """name -> '' if available, else a short reason."""
    out = {}
    for n, s in REGISTRY.items():
        out[n] = "" if s.available else f"needs '{s.requires}' (not installed)"
    return out


__all__ = ["REGISTRY", "ModelSpec", "available_models", "model_status", "TREE_MODELS",
           "torch_available"]
