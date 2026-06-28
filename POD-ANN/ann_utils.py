"""Shared utilities for the 1D POD-ANN experiments."""

import os

import numpy as np
import torch
import torch.nn as nn


DEFAULT_HIDDEN_DIMS = (32, 64, 128, 256, 256)
INPUT_FEATURE_MODES = ("raw", "poly", "poly_fourier")


def make_input_features(x_raw, mode="raw", time_scale=None):
    """Map raw columns (mu1, mu2, t) to the ANN input feature vector."""
    x = np.asarray(x_raw, dtype=np.float32)
    was_1d = x.ndim == 1
    x = x.reshape(1, -1) if was_1d else x
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"x_raw must have shape (3,) or (n,3), got {x.shape}.")

    mode = str(mode).strip().lower()
    if mode not in INPUT_FEATURE_MODES:
        raise ValueError(f"Unsupported input feature mode {mode!r}. Use one of: {INPUT_FEATURE_MODES}.")

    mu1 = x[:, 0:1]
    mu2 = x[:, 1:2]
    t = x[:, 2:3]
    if mode == "raw":
        out = x
    else:
        out_parts = [
            mu1,
            mu2,
            t,
            mu1 * mu1,
            mu2 * mu2,
            t * t,
            mu1 * mu2,
            mu1 * t,
            mu2 * t,
        ]
        if mode == "poly_fourier":
            scale = float(time_scale) if time_scale is not None else 1.0
            if scale <= 0.0:
                scale = 1.0
            tau = t / scale
            out_parts.extend(
                [
                    np.sin(2.0 * np.pi * tau),
                    np.cos(2.0 * np.pi * tau),
                    np.sin(4.0 * np.pi * tau),
                    np.cos(4.0 * np.pi * tau),
                ]
            )
        out = np.hstack(out_parts)

    return out.reshape(-1) if was_1d else out


class Scaler(nn.Module):
    def __init__(self, mean, std, eps=1e-12):
        super().__init__()
        std = np.maximum(np.asarray(std, dtype=np.float32), float(eps))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


class Unscaler(nn.Module):
    def __init__(self, mean, std, eps=1e-12):
        super().__init__()
        std = np.maximum(np.asarray(std, dtype=np.float32), float(eps))
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, y):
        return y * self.std + self.mean


def make_activation(name):
    key = str(name).strip().lower()
    if key == "elu":
        return nn.ELU()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError("Unsupported activation. Use one of: elu, gelu, silu, tanh, relu.")


class CoreMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims=DEFAULT_HIDDEN_DIMS, activation="elu", dropout=0.0):
        super().__init__()
        hidden_dims = tuple(int(d) for d in hidden_dims)
        dropout = float(dropout)
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0,1), got {dropout}.")

        dims = [int(in_dim)] + list(hidden_dims) + [int(out_dim)]
        layers = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class QTotModel(nn.Module):
    """Raw input (mu1, mu2, t) -> raw full POD coefficient vector q_tot."""

    def __init__(
        self,
        x_mean,
        x_std,
        y_mean,
        y_std,
        hidden_dims=DEFAULT_HIDDEN_DIMS,
        activation="elu",
        dropout=0.0,
    ):
        super().__init__()
        x_mean = np.asarray(x_mean, dtype=np.float32).reshape(1, -1)
        x_std = np.asarray(x_std, dtype=np.float32).reshape(1, -1)
        y_mean = np.asarray(y_mean, dtype=np.float32).reshape(1, -1)
        y_std = np.asarray(y_std, dtype=np.float32).reshape(1, -1)
        self.scaler = Scaler(x_mean, x_std)
        self.core = CoreMLP(
            x_mean.shape[1],
            y_mean.shape[1],
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
        )
        self.unscaler = Unscaler(y_mean, y_std)

    def forward(self, x_raw):
        return self.unscaler(self.core(self.scaler(x_raw)))


def load_qtot_model(model_path, device="cpu"):
    model_path = os.path.abspath(os.path.expanduser(str(model_path)))
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing POD-ANN checkpoint: {model_path}")

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if "n_tot" not in ckpt:
        raise KeyError("POD-ANN checkpoint must contain n_tot.")

    hidden_dims = tuple(int(d) for d in ckpt.get("hidden_dims", DEFAULT_HIDDEN_DIMS))
    activation = str(ckpt.get("activation", "elu")).strip().lower()
    dropout = float(ckpt.get("dropout", 0.0))
    model = QTotModel(
        ckpt["x_mean"],
        ckpt["x_std"],
        ckpt["y_mean"],
        ckpt["y_std"],
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.input_feature_mode = str(ckpt.get("input_feature_mode", "raw")).strip().lower()
    model.input_feature_time_scale = float(ckpt.get("input_feature_time_scale", 1.0))
    model.eval()
    return model, ckpt


def predict_qtot(model, mu, t, device="cpu"):
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    if mu.size != 2:
        raise ValueError(f"mu must have size 2, got {mu.size}.")
    mode = getattr(model, "input_feature_mode", "raw")
    time_scale = getattr(model, "input_feature_time_scale", 1.0)
    x_np = make_input_features([float(mu[0]), float(mu[1]), float(t)], mode=mode, time_scale=time_scale)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        q = model(x.unsqueeze(0)).detach().cpu().numpy().reshape(-1)
    return np.asarray(q, dtype=np.float64)
