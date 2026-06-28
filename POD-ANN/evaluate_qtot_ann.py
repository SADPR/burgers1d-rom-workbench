#!/usr/bin/env python3
"""Evaluate a q_tot POD-ANN checkpoint against a saved PROM coefficient dataset."""

import argparse
import os
import sys
from datetime import datetime

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ann_utils import load_qtot_model, predict_qtot


def _latest_dataset():
    root = os.path.join(THIS_DIR, "datasets")
    candidates = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if os.path.isdir(os.path.join(root, name, "per_mu"))
    ]
    if not candidates:
        raise FileNotFoundError(f"No datasets found under {root}.")
    return max(candidates, key=os.path.getmtime)


def _write_summary(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        for key, value in rows:
            file.write(f"{key}: {value}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate POD-ANN q_tot coefficient accuracy.")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--model-path", default=os.path.join("POD-ANN", "models", "qtot_master_n143.pt"))
    parser.add_argument("--secondary-start", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "Results", "PROM-ANN", "Evaluation"))
    args = parser.parse_args(argv)

    dataset_dir = os.path.abspath(args.dataset_dir) if args.dataset_dir else _latest_dataset()
    model_path = os.path.abspath(args.model_path)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    model, ckpt = load_qtot_model(model_path, device=args.device)
    y_std = np.maximum(np.asarray(ckpt["y_std"], dtype=np.float64).reshape(-1), 1e-12)
    n_tot = int(ckpt["n_tot"])
    secondary_start = int(args.secondary_start)
    if secondary_start < 0 or secondary_start >= n_tot:
        raise ValueError(f"--secondary-start must be in [0, n_tot-1], got {secondary_start}.")

    per_mu_dir = os.path.join(dataset_dir, "per_mu")
    rows = []
    for name in sorted(os.listdir(per_mu_dir)):
        mu_dir = os.path.join(per_mu_dir, name)
        if not os.path.isdir(mu_dir):
            continue
        mu = np.asarray(np.load(os.path.join(mu_dir, "mu.npy"), allow_pickle=False), dtype=np.float64).reshape(-1)
        t = np.asarray(np.load(os.path.join(mu_dir, "t.npy"), allow_pickle=False), dtype=np.float64).reshape(-1)
        q = np.asarray(np.load(os.path.join(mu_dir, "q_tot.npy"), allow_pickle=False), dtype=np.float64)
        pred = np.column_stack([predict_qtot(model, mu, ti, device=args.device) for ti in t])
        if pred.shape != q.shape:
            raise ValueError(f"{name}: predicted shape {pred.shape}, expected {q.shape}.")

        diff = pred - q
        rows.append(
            {
                "case": name,
                "full_rel": float(np.linalg.norm(diff) / (np.linalg.norm(q) or 1.0)),
                "secondary_rel": float(
                    np.linalg.norm(diff[secondary_start:, :])
                    / (np.linalg.norm(q[secondary_start:, :]) or 1.0)
                ),
                "normalized_mse": float(np.mean((diff / y_std[:, None]) ** 2)),
                "secondary_normalized_mse": float(
                    np.mean((diff[secondary_start:, :] / y_std[secondary_start:, None]) ** 2)
                ),
            }
        )

    if not rows:
        raise RuntimeError(f"No per_mu entries found in {per_mu_dir}.")

    full = np.asarray([r["full_rel"] for r in rows], dtype=np.float64)
    sec = np.asarray([r["secondary_rel"] for r in rows], dtype=np.float64)
    nmse = np.asarray([r["normalized_mse"] for r in rows], dtype=np.float64)
    sec_nmse = np.asarray([r["secondary_normalized_mse"] for r in rows], dtype=np.float64)

    summary_path = os.path.join(output_dir, "qtot_ann_evaluation_summary.txt")
    _write_summary(
        summary_path,
        [
            ("created_at", datetime.now().isoformat(timespec="seconds")),
            ("model_path", model_path),
            ("dataset_dir", dataset_dir),
            ("n_tot", n_tot),
            ("secondary_start", secondary_start),
            ("num_parameter_trajectories", len(rows)),
            ("full_q_relative_error_mean", float(np.mean(full))),
            ("full_q_relative_error_max", float(np.max(full))),
            ("secondary_q_relative_error_mean", float(np.mean(sec))),
            ("secondary_q_relative_error_max", float(np.max(sec))),
            ("normalized_mse_mean", float(np.mean(nmse))),
            ("normalized_mse_max", float(np.max(nmse))),
            ("secondary_normalized_mse_mean", float(np.mean(sec_nmse))),
            ("secondary_normalized_mse_max", float(np.max(sec_nmse))),
        ],
    )

    print(f"[POD-ANN Eval] full q rel mean/max: {np.mean(full):.3e} / {np.max(full):.3e}")
    print(f"[POD-ANN Eval] secondary q rel mean/max: {np.mean(sec):.3e} / {np.max(sec):.3e}")
    print(f"[POD-ANN Eval] normalized MSE mean/max: {np.mean(nmse):.3e} / {np.max(nmse):.3e}")
    print(f"[POD-ANN Eval] summary: {summary_path}")
    return rows


if __name__ == "__main__":
    main()
