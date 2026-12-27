"""Simple 1D convolutional network for the fault classifier.

For minute t the network sees the last WINDOW readings (t-29 ... t) and predicts
the class at minute t, so it answers the same question on the same minutes as the
tree models, using past samples only.

Input   13 channels x 30 minutes, plus one mask channel. The channels are the
        readings, the ratios to the healthy model and the one-step changes. The
        hand-made rolling statistics are left out: finding such patterns (spike,
        contact dip, frozen signal, step) is the job of the filters.
Layers  Conv1d(k=5) -> ReLU -> Conv1d(k=5) -> ReLU -> MaxPool(2) -> Flatten
        -> Dropout -> Linear(64) -> ReLU -> Linear(5)

The first minutes of a run have fewer than 30 past readings. The missing part is
filled with zeros (= the training mean after scaling) and marked 0 in the mask
channel. Repeating the first reading instead would look like a frozen sensor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

WINDOW = 30
CHANNELS = ["voltage", "current", "power", "irradiance", "temperature", "expected_power",
            "power_ratio", "v_ratio", "i_ratio", "i_per_g", "dI_dt", "dV_dt", "dG_dt"]
CLIP = 8.0        # scaled inputs are clipped to +/- 8 standard deviations
BATCH = 256


def make_windows(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Array (rows, channels + mask, WINDOW); row k is the window ending at row k of df.

    df must be ordered by episode and time (load_dataset does this)."""
    x = np.clip((df[CHANNELS].to_numpy(float) - mean) / std, -CLIP, CLIP)
    x = np.column_stack([x, np.ones(len(x))]).astype(np.float32)
    out = np.zeros((len(x), x.shape[1], WINDOW), np.float32)
    starts = np.flatnonzero(np.r_[True, np.diff(df.episode.to_numpy()) != 0])
    for a, b in zip(starts, np.r_[starts[1:], len(x)]):
        padded = np.vstack([np.zeros((WINDOW - 1, x.shape[1]), np.float32), x[a:b]])
        out[a:b] = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)
    return out


def build_network(filters: int, n_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv1d(len(CHANNELS) + 1, filters, 5, padding=2), nn.ReLU(),
        nn.Conv1d(filters, 2 * filters, 5, padding=2), nn.ReLU(),
        nn.MaxPool1d(2), nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(2 * filters * (WINDOW // 2), 64), nn.ReLU(),
        nn.Linear(64, n_classes))


class CNN1D:
    """fit / predict_proba / predict on the feature table (rows ordered by run and time)."""

    def __init__(self, filters: int = 16, epochs: int = 15, lr: float = 1e-3,
                 lr_decay: float = 0.9, n_classes: int = 5, seed: int = 42):
        self.filters, self.epochs, self.lr, self.lr_decay = filters, epochs, lr, lr_decay
        self.n_classes, self.seed = n_classes, seed

    def fit(self, df: pd.DataFrame, y: np.ndarray, val: tuple | None = None) -> "CNN1D":
        """Train for a fixed number of epochs. With val=(df, y), the validation macro
        F1 after each epoch is kept in self.history (for choosing the epoch count)."""
        torch.manual_seed(self.seed)
        x = df[CHANNELS].to_numpy(float)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-9     # training runs only
        X = torch.from_numpy(make_windows(df, self.mean, self.std))
        Y = torch.from_numpy(np.array(y, np.int64))
        counts = np.bincount(y, minlength=self.n_classes)
        weight = torch.tensor(len(y) / (self.n_classes * np.maximum(counts, 1)), dtype=torch.float32)
        self.net = build_network(self.filters, self.n_classes)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, self.lr_decay)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        rng = np.random.default_rng(self.seed)
        self.history = []
        for _ in range(self.epochs):
            self.net.train()
            for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // BATCH)):
                idx = torch.from_numpy(idx)
                opt.zero_grad()
                loss_fn(self.net(X[idx]), Y[idx]).backward()
                opt.step()
            sched.step()
            if val is not None:
                self.history.append(f1_score(val[1], self.predict(val[0]), average="macro"))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        X = torch.from_numpy(make_windows(df, self.mean, self.std))
        with torch.no_grad():
            return torch.cat([self.net(b).softmax(1) for b in X.split(4096)]).numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(df).argmax(axis=1)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def save(self, path) -> None:
        torch.save({"state": self.net.state_dict(), "mean": self.mean.tolist(),
                    "std": self.std.tolist(), "filters": self.filters, "epochs": self.epochs,
                    "n_classes": self.n_classes, "channels": CHANNELS, "window": WINDOW}, path)

    @classmethod
    def load(cls, path) -> "CNN1D":
        d = torch.load(path, weights_only=True)
        if d["channels"] != CHANNELS or d["window"] != WINDOW:
            raise ValueError(f"{path}: saved with different input channels or window")
        m = cls(filters=d["filters"], epochs=d["epochs"], n_classes=d["n_classes"])
        m.mean, m.std = np.array(d["mean"]), np.array(d["std"])
        m.net = build_network(m.filters, m.n_classes)
        m.net.load_state_dict(d["state"])
        return m


def tune_cnn(df: pd.DataFrame, y: np.ndarray, folds, filters=(16, 32), max_epochs: int = 20,
             seed: int = 42):
    """Choose the number of filters and epochs by cross-validated macro F1 on the same
    folds as the other models, then refit on all rows. Returns (model, cv_summary)."""
    results = []
    for f in filters:
        curves = np.array([CNN1D(f, max_epochs, seed=seed)
                           .fit(df.iloc[a], y[a], val=(df.iloc[b], y[b])).history for a, b in folds])
        e = int(curves.mean(axis=0).argmax())
        results.append((float(curves[:, e].mean()), float(curves[:, e].std()),
                        {"filters": f, "epochs": e + 1}))
    mean, std, params = max(results, key=lambda r: r[0])
    model = CNN1D(**params, seed=seed).fit(df, y)
    return model, {"best_params": params, "cv_f1_macro_mean": mean, "cv_f1_macro_std": std,
                   "cv_folds": len(folds), "grid_size": len(filters) * max_epochs}
