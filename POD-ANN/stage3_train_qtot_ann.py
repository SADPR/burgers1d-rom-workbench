#!/usr/bin/env python3
"""Train the master ANN map (mu1, mu2, t) -> q_tot."""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ann_utils import DEFAULT_HIDDEN_DIMS, INPUT_FEATURE_MODES, QTotModel, make_input_features


def _parse_hidden_dims(text):
    if text is None or str(text).strip() == "":
        return DEFAULT_HIDDEN_DIMS
    return tuple(int(x) for x in str(text).replace(",", " ").split())


def _latest_dataset():
    root = os.path.join(THIS_DIR, "datasets")
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Missing dataset root: {root}")
    candidates = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if os.path.isdir(os.path.join(root, name, "per_mu"))
    ]
    if not candidates:
        raise FileNotFoundError(f"No POD-ANN datasets found under {root}")
    return max(candidates, key=os.path.getmtime)


def load_qtot_dataset(dataset_dir):
    per_mu_dir = os.path.join(dataset_dir, "per_mu")
    if not os.path.isdir(per_mu_dir):
        raise FileNotFoundError(f"Missing per_mu directory: {per_mu_dir}")

    x_parts = []
    y_parts = []
    n_tot = None
    for name in sorted(os.listdir(per_mu_dir)):
        mu_dir = os.path.join(per_mu_dir, name)
        if not os.path.isdir(mu_dir):
            continue
        mu = np.asarray(np.load(os.path.join(mu_dir, "mu.npy"), allow_pickle=False), dtype=np.float64).reshape(-1)
        t = np.asarray(np.load(os.path.join(mu_dir, "t.npy"), allow_pickle=False), dtype=np.float64).reshape(-1)
        q_tot = np.asarray(np.load(os.path.join(mu_dir, "q_tot.npy"), allow_pickle=False), dtype=np.float64)
        if mu.size != 2:
            raise ValueError(f"{mu_dir}: mu.npy must contain 2 values.")
        if q_tot.ndim != 2:
            raise ValueError(f"{mu_dir}: q_tot.npy must be 2D, got {q_tot.shape}.")
        if q_tot.shape[1] != t.size:
            raise ValueError(f"{mu_dir}: q_tot time length {q_tot.shape[1]} != t length {t.size}.")
        if n_tot is None:
            n_tot = int(q_tot.shape[0])
        elif int(q_tot.shape[0]) != n_tot:
            raise ValueError(f"{mu_dir}: n_tot mismatch {q_tot.shape[0]} != {n_tot}.")

        x_parts.append(
            np.column_stack(
                [
                    np.full(t.size, mu[0], dtype=np.float64),
                    np.full(t.size, mu[1], dtype=np.float64),
                    t,
                ]
            )
        )
        y_parts.append(q_tot.T)

    if not x_parts:
        raise RuntimeError(f"No per-parameter q_tot data found under {per_mu_dir}.")

    return np.vstack(x_parts).astype(np.float32), np.vstack(y_parts).astype(np.float32), int(n_tot)


def _has_explicit_validation_split(dataset_dir):
    metadata_path = os.path.join(dataset_dir, "metadata.npz")
    if os.path.exists(metadata_path):
        with np.load(metadata_path, allow_pickle=False) as data:
            if "has_validation_split" in data:
                return bool(np.asarray(data["has_validation_split"]).item())
    return os.path.isdir(os.path.join(dataset_dir, "val", "per_mu"))


def _write_summary(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        for key, value in rows:
            file.write(f"{key}: {value}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train POD-ANN q_tot master model.")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument(
        "--val-dataset-dir",
        default=None,
        help=(
            "Optional explicit validation dataset directory containing per_mu/. "
            "If omitted, dataset-dir/val is used when present in metadata."
        ),
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--hidden-dims", default="32 64 128 256 256")
    parser.add_argument("--activation", default="elu")
    parser.add_argument(
        "--input-features",
        choices=INPUT_FEATURE_MODES,
        default="raw",
        help=(
            "ANN input map. raw=(mu1,mu2,t); poly adds quadratic and interaction "
            "terms; poly_fourier also adds sin/cos time features."
        ),
    )
    parser.add_argument(
        "--feature-time-scale",
        type=float,
        default=None,
        help="Time scale for poly_fourier features. Defaults to max training time.",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument(
        "--random-validation-split",
        action="store_true",
        help="Ignore an explicit validation split and use a random snapshot split from the training dataset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop-patience", type=int, default=200)
    parser.add_argument("--min-improve", type=float, default=1e-12)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-patience", type=int, default=50)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument(
        "--loss-space",
        choices=("normalized", "raw", "secondary_raw", "secondary_normalized", "secondary_relative"),
        default="normalized",
        help=(
            "Loss objective. For Case 2, secondary_relative is usually the most relevant "
            "because only q[secondary_start:] is injected online."
        ),
    )
    parser.add_argument(
        "--secondary-start",
        type=int,
        default=10,
        help="First zero-based secondary coordinate index for optional Case-2 weighting.",
    )
    parser.add_argument(
        "--secondary-weight",
        type=float,
        default=1.0,
        help="Extra weight for coordinates secondary_start:n_tot in normalized loss.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[POD-ANN Stage3] CUDA requested but unavailable; using CPU.")
        device = "cpu"

    dataset_dir = os.path.abspath(args.dataset_dir) if args.dataset_dir else _latest_dataset()
    results_dir = os.path.join(PROJECT_ROOT, "Results", "PROM-ANN", "Training")
    os.makedirs(results_dir, exist_ok=True)

    hidden_dims = _parse_hidden_dims(args.hidden_dims)
    X_raw, Y, n_tot = load_qtot_dataset(dataset_dir)
    model_path = args.model_path
    if model_path is None:
        model_path = os.path.join(THIS_DIR, "models", f"qtot_master_n{n_tot}.pt")
    model_path = os.path.abspath(os.path.expanduser(model_path))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    M = int(X_raw.shape[0])
    if X_raw.shape[1] != 3:
        raise ValueError(f"Expected raw input dim 3, got {X_raw.shape[1]}.")
    if Y.shape[1] != n_tot:
        raise ValueError(f"Output mismatch: Y={Y.shape}, n_tot={n_tot}.")

    validation_mode = "random_snapshot_split"
    val_dataset_dir = None
    if args.val_dataset_dir:
        val_dataset_dir = os.path.abspath(os.path.expanduser(args.val_dataset_dir))
    elif (not args.random_validation_split) and _has_explicit_validation_split(dataset_dir):
        val_dataset_dir = os.path.join(dataset_dir, "val")

    if val_dataset_dir is not None and not args.random_validation_split:
        Xtr_raw = X_raw
        Ytr = Y
        Xva_raw, Yva, n_tot_val = load_qtot_dataset(val_dataset_dir)
        if int(n_tot_val) != int(n_tot):
            raise ValueError(f"Validation n_tot={n_tot_val} does not match training n_tot={n_tot}.")
        validation_mode = "explicit_parameter_split"
    else:
        rng = np.random.default_rng(int(args.seed))
        idx = rng.permutation(M)
        n_val = max(1, int(round(float(args.val_frac) * M)))
        n_val = min(n_val, M - 1)
        va_idx = idx[:n_val]
        tr_idx = idx[n_val:]

        Xtr_raw = X_raw[tr_idx]
        Ytr = Y[tr_idx]
        Xva_raw = X_raw[va_idx]
        Yva = Y[va_idx]
        val_dataset_dir = None

    input_feature_mode = str(args.input_features).strip().lower()
    feature_time_scale = args.feature_time_scale
    if feature_time_scale is None:
        feature_time_scale = float(np.max(Xtr_raw[:, 2])) if Xtr_raw.shape[0] else 1.0
        if feature_time_scale <= 0.0:
            feature_time_scale = 1.0
    feature_time_scale = float(feature_time_scale)
    if feature_time_scale <= 0.0:
        raise ValueError(f"--feature-time-scale must be positive, got {feature_time_scale}.")

    Xtr = make_input_features(Xtr_raw, mode=input_feature_mode, time_scale=feature_time_scale).astype(np.float32)
    Xva = make_input_features(Xva_raw, mode=input_feature_mode, time_scale=feature_time_scale).astype(np.float32)

    x_mean = Xtr.mean(axis=0)
    x_std = Xtr.std(axis=0)
    y_mean = Ytr.mean(axis=0)
    y_std = Ytr.std(axis=0)

    model = QTotModel(
        x_mean,
        x_std,
        y_mean,
        y_std,
        hidden_dims=hidden_dims,
        activation=args.activation,
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(args.plateau_factor),
        patience=int(args.plateau_patience),
        min_lr=float(args.min_lr),
    )
    loss_fn = nn.MSELoss()
    y_std_t = torch.tensor(np.maximum(y_std, 1e-12), dtype=torch.float32, device=device).reshape(1, -1)
    coord_weights = torch.ones((1, int(n_tot)), dtype=torch.float32, device=device)
    secondary_start = int(args.secondary_start)
    if secondary_start < 0 or secondary_start > int(n_tot):
        raise ValueError(f"--secondary-start must be in [0, n_tot], got {secondary_start}.")
    secondary_weight = float(args.secondary_weight)
    if secondary_weight <= 0.0:
        raise ValueError(f"--secondary-weight must be > 0, got {secondary_weight}.")
    if secondary_start < int(n_tot):
        coord_weights[:, secondary_start:] = secondary_weight

    def training_loss(pred_raw, target_raw):
        mode = str(args.loss_space).strip().lower()
        if mode == "raw":
            diff = pred_raw - target_raw
            return torch.mean(coord_weights * diff * diff)
        if mode == "normalized":
            diff = (pred_raw - target_raw) / y_std_t
            return torch.mean(coord_weights * diff * diff)

        pred_s = pred_raw[:, secondary_start:]
        target_s = target_raw[:, secondary_start:]
        if mode == "secondary_raw":
            return loss_fn(pred_s, target_s)
        if mode == "secondary_normalized":
            return torch.mean(((pred_s - target_s) / y_std_t[:, secondary_start:]) ** 2)
        if mode == "secondary_relative":
            err2 = torch.sum((pred_s - target_s) ** 2, dim=1)
            ref2 = torch.sum(target_s**2, dim=1)
            eps = 1e-12 * torch.mean(ref2).detach().clamp_min(1.0)
            return torch.mean(err2 / (ref2 + eps))
        raise ValueError(f"Unsupported loss_space={args.loss_space!r}.")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
    )
    Xva_t = torch.from_numpy(Xva).to(device)
    Yva_t = torch.from_numpy(Yva).to(device)

    print(f"[POD-ANN Stage3] dataset={dataset_dir}")
    print(
        f"[POD-ANN Stage3] samples_train={Xtr.shape[0]}, "
        f"samples_val={Xva.shape[0]}, n_tot={n_tot}"
    )
    print(f"[POD-ANN Stage3] validation_mode={validation_mode}")
    if val_dataset_dir is not None:
        print(f"[POD-ANN Stage3] val_dataset={val_dataset_dir}")
    print(
        f"[POD-ANN Stage3] input_features={input_feature_mode}, "
        f"raw_dim=3, feature_dim={Xtr.shape[1]}, feature_time_scale={feature_time_scale:g}"
    )
    print(f"[POD-ANN Stage3] architecture={hidden_dims}, activation={args.activation}")
    print("[POD-ANN Stage3] scheduler=ReduceLROnPlateau")
    print(
        f"[POD-ANN Stage3] loss_space={args.loss_space}, "
        f"secondary_start={secondary_start}, secondary_weight={secondary_weight:g}"
    )
    print(f"[POD-ANN Stage3] device={device}")

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []
    t0 = time.time()
    last_epoch = 0

    for epoch in range(1, int(args.epochs) + 1):
        last_epoch = epoch
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model(xb), yb)
            loss.backward()
            if args.clip_grad is not None and float(args.clip_grad) > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), float(args.clip_grad))
            optimizer.step()
            train_loss_sum += float(loss.detach().cpu().item()) * int(xb.shape[0])

        train_loss = train_loss_sum / float(Xtr.shape[0])
        model.eval()
        with torch.no_grad():
            val_loss = float(training_loss(model(Xva_t), Yva_t).detach().cpu().item())
        scheduler.step(val_loss)
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append((epoch, train_loss, val_loss, lr_now))

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"[Epoch {epoch:4d}] train_mse={train_loss:.6e} "
                f"val_mse={val_loss:.6e} lr={lr_now:.3e} bad={bad_epochs}"
            )

        if val_loss < best_val - float(args.min_improve):
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(args.early_stop_patience):
                print(f"[POD-ANN Stage3] early stop at epoch {epoch}, best epoch {best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - t0
    ckpt = {
        "format": "pod_ann_qtot_master",
        "state_dict": model.state_dict(),
        "in_dim": int(Xtr.shape[1]),
        "raw_in_dim": 3,
        "input_feature_mode": input_feature_mode,
        "input_feature_time_scale": float(feature_time_scale),
        "n_tot": int(n_tot),
        "hidden_dims": tuple(int(d) for d in hidden_dims),
        "activation": str(args.activation).strip().lower(),
        "dropout": float(args.dropout),
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "y_mean": y_mean.astype(np.float32),
        "y_std": y_std.astype(np.float32),
        "dataset_dir": dataset_dir,
        "val_dataset_dir": val_dataset_dir or "",
        "validation_mode": validation_mode,
        "mapping": "q_tot = N(mu1, mu2, t)",
        "seed": int(args.seed),
        "best_val_mse": float(best_val),
        "loss_space": str(args.loss_space),
        "secondary_start": int(secondary_start),
        "secondary_weight": float(secondary_weight),
        "best_epoch": int(best_epoch),
    }
    torch.save(ckpt, model_path)

    history_path = os.path.join(results_dir, "stage3_qtot_ann_history.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse", "lr"])
        writer.writerows(history)

    summary_path = os.path.join(results_dir, "stage3_qtot_ann_summary.txt")
    _write_summary(
        summary_path,
        [
            ("created_at", datetime.now().isoformat(timespec="seconds")),
            ("dataset_dir", dataset_dir),
            ("val_dataset_dir", val_dataset_dir or "none"),
            ("validation_mode", validation_mode),
            ("model_path", model_path),
            ("mapping", "q_tot = N(mu1, mu2, t)"),
            ("input_feature_mode", input_feature_mode),
            ("input_feature_dim", int(Xtr.shape[1])),
            ("input_feature_time_scale", float(feature_time_scale)),
            ("samples_total_loaded_from_train_dataset", M),
            ("samples_train", int(Xtr.shape[0])),
            ("samples_val", int(Xva.shape[0])),
            ("n_tot", int(n_tot)),
            ("hidden_dims", hidden_dims),
            ("activation", str(args.activation).strip().lower()),
            ("optimizer", "AdamW"),
            ("lr_scheduler", "ReduceLROnPlateau"),
            ("loss_space", str(args.loss_space)),
            ("secondary_start", int(secondary_start)),
            ("secondary_weight", float(secondary_weight)),
            ("epochs_ran", int(last_epoch)),
            ("best_epoch", int(best_epoch)),
            ("best_val_mse", float(best_val)),
            ("elapsed_seconds", float(elapsed)),
            ("device", device),
            ("history_csv", history_path),
        ],
    )
    print(f"[POD-ANN Stage3] saved model: {model_path}")
    print(f"[POD-ANN Stage3] summary:     {summary_path}")
    return model_path


if __name__ == "__main__":
    main()
