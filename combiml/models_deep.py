from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(choice: str) -> str:
    choice = (choice or "auto").lower()
    if choice in ("gpu", "cuda"):
        return "cuda" if gpu_available() else "cpu"
    if choice == "auto":
        return "cuda" if gpu_available() else "cpu"
    return "cpu"


def _build_module(arch: str, n_features: int, lookback: int, p: Dict):
    import torch
    import torch.nn as nn

    hidden = int(p.get("hidden", 64))
    layers = int(p.get("layers", 2))
    drop = float(p.get("dropout", 0.1))

    class FCN(nn.Module):
        def __init__(self):
            super().__init__()
            mods, d_in = [], n_features * lookback
            for _ in range(layers):
                mods += [nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(drop)]
                d_in = hidden
            mods += [nn.Linear(d_in, 1)]
            self.net = nn.Sequential(*mods)

        def forward(self, x):
            return self.net(x.reshape(x.shape[0], -1)).squeeze(-1)

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            k = int(p.get("kernel", 3))
            mods, c_in = [], n_features
            for _ in range(layers):
                mods += [nn.Conv1d(c_in, hidden, k, padding="same"), nn.ReLU(), nn.Dropout(drop)]
                c_in = hidden
            self.conv = nn.Sequential(*mods)
            self.head = nn.Linear(hidden * lookback, 1)

        def forward(self, x):
            h = self.conv(x.transpose(1, 2))
            return self.head(h.flatten(1)).squeeze(-1)

    class TCNBlock(nn.Module):
        def __init__(self, c_in, c_out, k, d):
            super().__init__()
            self.pad = (k - 1) * d
            self.c1 = nn.Conv1d(c_in, c_out, k, dilation=d, padding=self.pad)
            self.c2 = nn.Conv1d(c_out, c_out, k, dilation=d, padding=self.pad)
            self.act, self.drop = nn.ReLU(), nn.Dropout(drop)
            self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def _chomp(self, h):
            return h[:, :, :-self.pad] if self.pad else h

        def forward(self, x):
            h = self.drop(self.act(self._chomp(self.c1(x))))
            h = self.drop(self.act(self._chomp(self.c2(h))))
            return self.act(h + self.res(x))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            k = int(p.get("kernel", 3))
            blocks, c_in = [], n_features
            for i in range(layers):
                blocks.append(TCNBlock(c_in, hidden, k, 2 ** i))
                c_in = hidden
            self.tcn = nn.Sequential(*blocks)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.tcn(x.transpose(1, 2))
            return self.head(h[:, :, -1]).squeeze(-1)

    class RNN(nn.Module):
        def __init__(self, cell):
            super().__init__()
            self.rnn = cell(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=drop if layers > 1 else 0.0)
            self.drop = nn.Dropout(drop)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(self.drop(out[:, -1])).squeeze(-1)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            d = int(p.get("d_model", 64))
            heads = int(p.get("heads", 4))
            self.embed = nn.Linear(n_features, d)
            self.pos = nn.Parameter(torch.zeros(1, lookback, d))
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                             dropout=drop, batch_first=True)
            self.enc = nn.TransformerEncoder(enc, num_layers=layers)
            self.head = nn.Linear(d, 1)

        def forward(self, x):
            h = self.enc(self.embed(x) + self.pos)
            return self.head(h[:, -1]).squeeze(-1)

    if arch == "FCN":
        return FCN()
    if arch == "CNN":
        return CNN()
    if arch == "TCN":
        return TCN()
    if arch == "GRU":
        return RNN(nn.GRU)
    if arch == "LSTM":
        return RNN(nn.LSTM)
    if arch == "Transformer":
        return Transformer()
    raise ValueError(f"Unknown deep architecture {arch}")


class TorchRegressor:
    """fit(X_seq, y, X_val, y_val) with early stopping; predict(X_seq)."""

    def __init__(self, arch: str, params: Dict, max_epochs: int = 150, patience: int = 20,
                 batch_size: int = 64, device: str = "cpu", loss: str = "mse", seed: int = 42,
                 epoch_cb=None):
        self.arch, self.params = arch, dict(params)
        self.max_epochs, self.patience = int(max_epochs), int(patience)
        self.batch_size, self.device, self.loss, self.seed = int(batch_size), device, loss, seed
        self.module = None
        self.history_ = {"train_loss": [], "val_loss": []}
        self.best_epoch_ = None
        self.epoch_cb = epoch_cb      # called as epoch_cb(epoch, max_epochs) for progress display

    def _loss_fn(self):
        import torch.nn as nn
        return {"huber": nn.HuberLoss(), "mae": nn.L1Loss()}.get(self.loss, nn.MSELoss())

    def fit(self, X, y, X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            epochs: Optional[int] = None, stop_flag=None):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        dev = torch.device(self.device)
        _, L, F = X.shape
        self.module = _build_module(self.arch, F, L, self.params).to(dev)
        opt = torch.optim.Adam(self.module.parameters(), lr=float(self.params.get("lr", 1e-3)),
                               weight_decay=float(self.params.get("weight_decay", 0.0)))
        lossf = self._loss_fn()
        ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                           torch.as_tensor(y, dtype=torch.float32))
        # num_workers=0 is required for reliability on Windows
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, num_workers=0,
                        drop_last=len(ds) > self.batch_size)
        use_val = X_val is not None and y_val is not None and epochs is None
        if use_val:
            Xv = torch.as_tensor(X_val, dtype=torch.float32, device=dev)
            yv = torch.as_tensor(y_val, dtype=torch.float32, device=dev)
        n_ep = int(epochs) if epochs else self.max_epochs
        best, best_state, wait = np.inf, None, 0
        self.history_ = {"train_loss": [], "val_loss": []}
        for ep in range(1, n_ep + 1):
            if stop_flag is not None and stop_flag.is_set():
                break
            if self.epoch_cb is not None:
                try:
                    self.epoch_cb(ep, n_ep)
                except Exception:
                    pass
            self.module.train()
            tot, cnt = 0.0, 0
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = lossf(self.module(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), 5.0)
                opt.step()
                tot += float(loss.item()) * len(xb)
                cnt += len(xb)
            self.history_["train_loss"].append(tot / max(cnt, 1))
            if use_val:
                self.module.eval()
                with torch.no_grad():
                    vl = float(lossf(self._predict_tensor(Xv), yv).item())
                self.history_["val_loss"].append(vl)
                if vl < best - 1e-7:
                    best, wait, self.best_epoch_ = vl, 0, ep
                    best_state = copy.deepcopy(self.module.state_dict())
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if use_val and best_state is not None:
            self.module.load_state_dict(best_state)
        if self.best_epoch_ is None:
            self.best_epoch_ = len(self.history_["train_loss"])
        return self

    def _predict_tensor(self, Xt):
        import torch
        outs = []
        bs = max(self.batch_size * 8, 256)
        for i in range(0, Xt.shape[0], bs):
            outs.append(self.module(Xt[i:i + bs]))
        return torch.cat(outs) if outs else torch.zeros(0, device=Xt.device)

    def predict(self, X):
        import torch
        self.module.eval()
        dev = next(self.module.parameters()).device
        with torch.no_grad():
            out = self._predict_tensor(torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev))
        return out.detach().cpu().numpy().astype(float)

    def save(self, path: str):
        import torch
        state = {k: v.detach().cpu() for k, v in self.module.state_dict().items()}
        torch.save({"arch": self.arch, "params": self.params, "state_dict": state,
                    "best_epoch": self.best_epoch_, "history": self.history_}, path)
