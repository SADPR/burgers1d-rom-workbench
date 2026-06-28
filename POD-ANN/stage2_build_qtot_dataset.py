#!/usr/bin/env python3
"""Build a full POD-coordinate dataset q_tot(mu,t) for POD-ANN training."""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from burgers.config import DT, GRID_X, MU1_RANGE, MU2_RANGE, NUM_STEPS, U0
from burgers.core import get_snapshot_params, load_or_compute_snaps, plot_snaps
from burgers.linear_manifold import inviscid_burgers_implicit1d_lspg


def _safe_mu_tag(mu):
    return f"mu1_{float(mu[0]):.3f}_mu2_{float(mu[1]):.4f}"


def _load_pod(pod_dir, n_tot=None):
    basis_path = os.path.join(pod_dir, "basis.npy")
    u_ref_path = os.path.join(pod_dir, "u_ref.npy")
    if not os.path.exists(basis_path):
        raise FileNotFoundError(f"Missing POD basis: {basis_path}")

    basis_full = np.asarray(np.load(basis_path, allow_pickle=False), dtype=np.float64)
    if basis_full.ndim != 2:
        raise ValueError(f"basis.npy must be 2D, got {basis_full.shape}.")
    if basis_full.shape[0] != U0.size:
        raise ValueError(f"Basis rows {basis_full.shape[0]} do not match state size {U0.size}.")

    if os.path.exists(u_ref_path):
        u_ref = np.asarray(np.load(u_ref_path, allow_pickle=False), dtype=np.float64).reshape(-1)
    else:
        u_ref = np.zeros(U0.size, dtype=np.float64)
    if u_ref.size != U0.size:
        raise ValueError(f"u_ref has size {u_ref.size}, expected {U0.size}.")

    n_available = int(basis_full.shape[1])
    n_keep = n_available if n_tot is None else int(n_tot)
    if n_keep < 1 or n_keep > n_available:
        raise ValueError(f"Requested n_tot={n_keep}, available modes={n_available}.")

    return basis_full[:, :n_keep], u_ref, basis_path, u_ref_path, n_available


def _write_summary(path, items):
    with open(path, "w", encoding="utf-8") as file:
        for key, value in items:
            file.write(f"{key}: {value}\n")


def _q2q4_validation_points():
    mu1_lo, mu1_hi = float(MU1_RANGE[0]), float(MU1_RANGE[1])
    mu2_lo, mu2_hi = float(MU2_RANGE[0]), float(MU2_RANGE[1])
    mu1_mid = 0.5 * (mu1_lo + mu1_hi)
    mu2_mid = 0.5 * (mu2_lo + mu2_hi)
    return [
        [0.5 * (mu1_lo + mu1_mid), 0.5 * (mu2_mid + mu2_hi)],
        [0.5 * (mu1_mid + mu1_hi), 0.5 * (mu2_lo + mu2_mid)],
    ]


def _grid_params(samples_per_mu):
    mu1 = np.linspace(float(MU1_RANGE[0]), float(MU1_RANGE[1]), int(samples_per_mu))
    mu2 = np.linspace(float(MU2_RANGE[0]), float(MU2_RANGE[1]), int(samples_per_mu))
    return [[float(a), float(b)] for a in mu1 for b in mu2]


def _parse_training_points(args):
    if args.training_preset == "3x3":
        return get_snapshot_params()
    if args.training_preset == "5x5":
        return _grid_params(5)
    raise ValueError(f"Unsupported training preset: {args.training_preset}")


def _parse_validation_points(args):
    points = []
    if args.validation_preset == "q2q4":
        points.extend(_q2q4_validation_points())
    for raw in args.validation_point or []:
        points.append([float(raw[0]), float(raw[1])])

    unique = []
    seen = set()
    for mu in points:
        key = (round(float(mu[0]), 12), round(float(mu[1]), 12))
        if key not in seen:
            unique.append([float(mu[0]), float(mu[1])])
            seen.add(key)
    return unique


def _remove_validation_overlaps(validation_mu_list, training_mu_list):
    training_keys = {
        (round(float(mu[0]), 12), round(float(mu[1]), 12))
        for mu in training_mu_list
    }
    filtered = []
    removed = []
    for mu in validation_mu_list:
        key = (round(float(mu[0]), 12), round(float(mu[1]), 12))
        if key in training_keys:
            removed.append(mu)
        else:
            filtered.append(mu)
    return filtered, removed


def _load_valid_existing_qtot(mu_out, mu, t_vec, n_tot):
    q_path = os.path.join(mu_out, "q_tot.npy")
    mu_path = os.path.join(mu_out, "mu.npy")
    t_path = os.path.join(mu_out, "t.npy")
    if not (os.path.exists(q_path) and os.path.exists(mu_path) and os.path.exists(t_path)):
        return None

    try:
        old_mu = np.asarray(np.load(mu_path, allow_pickle=False), dtype=np.float64).reshape(-1)
        old_t = np.asarray(np.load(t_path, allow_pickle=False), dtype=np.float64).reshape(-1)
        q_tot = np.asarray(np.load(q_path, allow_pickle=False), dtype=np.float64)
    except Exception:
        return None

    if old_mu.shape != (2,) or not np.allclose(old_mu, np.asarray(mu, dtype=np.float64)):
        return None
    if old_t.shape != t_vec.shape or not np.allclose(old_t, t_vec):
        return None
    if q_tot.shape != (int(n_tot), int(t_vec.size)):
        return None
    return q_tot


def _load_from_reuse_dataset_dirs(reuse_dataset_dirs, mu, t_vec, n_tot):
    for dataset_dir in reuse_dataset_dirs:
        dataset_dir = os.path.abspath(os.path.expanduser(str(dataset_dir)))
        candidate_roots = [
            os.path.join(dataset_dir, "per_mu"),
            os.path.join(dataset_dir, "val", "per_mu"),
        ]
        for root in candidate_roots:
            if not os.path.isdir(root):
                continue
            for name in sorted(os.listdir(root)):
                mu_out = os.path.join(root, name)
                if not os.path.isdir(mu_out):
                    continue
                q_tot = _load_valid_existing_qtot(mu_out, mu, t_vec, n_tot)
                if q_tot is not None:
                    return q_tot, mu_out
    return None, None


def _finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else "not_computed"


def _finite_max(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.max(arr)) if arr.size else "not_computed"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build q_tot(mu,t) dataset for POD-ANN.")
    parser.add_argument("--pod-dir", default="POD")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--source", choices=("projection", "prom"), default="prom")
    parser.add_argument(
        "--training-preset",
        choices=("3x3", "5x5"),
        default="3x3",
        help="Training parameter grid. 3x3 is the original workbench grid; 5x5 is a temporary denser PROM-teacher grid.",
    )
    parser.add_argument(
        "--reuse-dataset-dir",
        action="append",
        default=[],
        help=(
            "Existing q_tot dataset to reuse from before solving a teacher PROM. "
            "Can be repeated; both per_mu/ and val/per_mu/ are searched."
        ),
    )
    parser.add_argument("--num-modes", type=int, default=None)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--snap-folder", default=os.path.join("Results", "param_snaps"))
    parser.add_argument("--max-its", type=int, default=20)
    parser.add_argument("--relnorm-cutoff", type=float, default=1e-5)
    parser.add_argument("--min-delta", type=float, default=1e-2)
    parser.add_argument("--linear-solver", choices=("lstsq", "normal_eq"), default="normal_eq")
    parser.add_argument("--normal-eq-reg", type=float, default=1e-12)
    parser.add_argument("--save-state-snaps", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--compare-hdm",
        action="store_true",
        help=(
            "For --source prom, also load/compute HDM snapshots to report a "
            "state-space PROM-vs-HDM error. This is off by default because "
            "PROM-ANN training only needs q_tot."
        ),
    )
    parser.add_argument(
        "--recompute-existing",
        action="store_true",
        help="Recompute q_tot targets even when valid cached files already exist.",
    )
    parser.add_argument(
        "--validation-preset",
        choices=("none", "q2q4"),
        default="none",
        help="Optional off-grid validation split. q2q4 uses the centers of quadrants 2 and 4.",
    )
    parser.add_argument(
        "--validation-point",
        nargs=2,
        action="append",
        metavar=("MU1", "MU2"),
        type=float,
        default=[],
        help="Additional validation parameter point. Can be repeated.",
    )
    args = parser.parse_args(argv)

    pod_dir = os.path.abspath(os.path.expanduser(args.pod_dir))
    basis, u_ref, basis_path, u_ref_path, n_available = _load_pod(pod_dir, args.num_modes)
    n_tot = int(basis.shape[1])

    out_dir = args.output_dir
    if out_dir is None:
        suffix = "" if args.training_preset == "3x3" else f"_{args.training_preset}"
        out_dir = os.path.join(THIS_DIR, "datasets", f"qtot_n{n_tot}_{args.source}{suffix}")
    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    per_mu_dir = os.path.join(out_dir, "per_mu")
    val_dir = os.path.join(out_dir, "val")
    val_per_mu_dir = os.path.join(val_dir, "per_mu")
    os.makedirs(per_mu_dir, exist_ok=True)

    mu_list = _parse_training_points(args)
    validation_mu_list, removed_validation_mu_list = _remove_validation_overlaps(
        _parse_validation_points(args),
        mu_list,
    )
    t_vec = float(args.dt) * np.arange(int(args.num_steps) + 1, dtype=np.float64)

    print(f"[POD-ANN Stage2] source={args.source}")
    print(f"[POD-ANN Stage2] basis={basis_path}")
    print(f"[POD-ANN Stage2] n_tot={n_tot} available={n_available}")
    print(f"[POD-ANN Stage2] output={out_dir}")
    print(f"[POD-ANN Stage2] training_preset={args.training_preset}, num_training_parameters={len(mu_list)}")
    for reuse_dir in args.reuse_dataset_dir:
        print(f"[POD-ANN Stage2] reuse_dataset_dir={os.path.abspath(os.path.expanduser(reuse_dir))}")
    if args.source == "prom":
        print("[POD-ANN Stage2] target source=full linear PROM teacher, not PROM-ANN Case 2")
    if removed_validation_mu_list:
        print("[POD-ANN Stage2] skipped validation points already present in training grid:")
        for mu in removed_validation_mu_list:
            print(f"  mu1={mu[0]:.6f}, mu2={mu[1]:.6f}")
    if validation_mu_list:
        os.makedirs(val_per_mu_dir, exist_ok=True)
        print("[POD-ANN Stage2] validation split:")
        for mu in validation_mu_list:
            print(f"  mu1={mu[0]:.6f}, mu2={mu[1]:.6f}")

    def build_split(split_name, split_mu_list, split_per_mu_dir):
        rows = []
        for i, mu in enumerate(split_mu_list, start=1):
            tag = _safe_mu_tag(mu)
            mu_out = os.path.join(split_per_mu_dir, tag)
            os.makedirs(mu_out, exist_ok=True)
            print(f"\n[POD-ANN Stage2] [{split_name} {i}/{len(split_mu_list)}] {tag}")
            t0 = time.time()

            if not args.recompute_existing:
                cached_q_tot = _load_valid_existing_qtot(mu_out, mu, t_vec, n_tot)
                if cached_q_tot is not None:
                    rows.append((tag, np.nan, 0.0))
                    print(
                        "[POD-ANN Stage2] reusing cached q_tot "
                        f"shape={cached_q_tot.shape}; pass --recompute-existing to rebuild"
                    )
                    continue

                reused_q_tot, reused_from = _load_from_reuse_dataset_dirs(
                    args.reuse_dataset_dir,
                    mu,
                    t_vec,
                    n_tot,
                )
                if reused_q_tot is not None:
                    np.save(os.path.join(mu_out, "mu.npy"), np.asarray(mu, dtype=np.float64))
                    np.save(os.path.join(mu_out, "t.npy"), t_vec)
                    np.save(os.path.join(mu_out, "q_tot.npy"), np.asarray(reused_q_tot, dtype=np.float64))
                    np.save(os.path.join(mu_out, "rom_stats.npy"), np.asarray([np.nan] * 4, dtype=np.float64))
                    rows.append((tag, np.nan, 0.0))
                    print(
                        "[POD-ANN Stage2] copied reusable q_tot "
                        f"from {reused_from}; shape={reused_q_tot.shape}"
                    )
                    continue

            hdm_snaps = None
            if args.source == "projection":
                os.makedirs(args.snap_folder, exist_ok=True)
                hdm_snaps = load_or_compute_snaps(
                    mu,
                    GRID_X,
                    U0,
                    float(args.dt),
                    int(args.num_steps),
                    snap_folder=args.snap_folder,
                )
                q_tot = basis.T @ (hdm_snaps - u_ref[:, None])
                rom_snaps = u_ref[:, None] + basis @ q_tot
                stats = np.zeros((4,), dtype=np.float64)
            else:
                print("[POD-ANN Stage2] solving full linear PROM teacher trajectory for q_tot")
                rom_snaps, stats, q_tot = inviscid_burgers_implicit1d_lspg(
                    grid_x=GRID_X,
                    u0=U0,
                    dt=float(args.dt),
                    num_steps=int(args.num_steps),
                    mu=mu,
                    basis=basis,
                    u_ref=u_ref,
                    max_its=int(args.max_its),
                    relnorm_cutoff=float(args.relnorm_cutoff),
                    min_delta=float(args.min_delta),
                    linear_solver=args.linear_solver,
                    normal_eq_reg=float(args.normal_eq_reg),
                    return_red_coords=True,
                )

            if args.source == "prom" and (args.compare_hdm or args.plot):
                os.makedirs(args.snap_folder, exist_ok=True)
                hdm_snaps = load_or_compute_snaps(
                    mu,
                    GRID_X,
                    U0,
                    float(args.dt),
                    int(args.num_steps),
                    snap_folder=args.snap_folder,
                )

            if hdm_snaps is None:
                rel_state_error = np.nan
            else:
                rel_state_error = float(
                    np.linalg.norm(hdm_snaps - rom_snaps) / (np.linalg.norm(hdm_snaps) or 1.0)
                )
            elapsed = time.time() - t0

            np.save(os.path.join(mu_out, "mu.npy"), np.asarray(mu, dtype=np.float64))
            np.save(os.path.join(mu_out, "t.npy"), t_vec)
            np.save(os.path.join(mu_out, "q_tot.npy"), np.asarray(q_tot, dtype=np.float64))
            np.save(os.path.join(mu_out, "rom_stats.npy"), np.asarray(stats, dtype=np.float64))
            if args.save_state_snaps:
                np.save(os.path.join(mu_out, "rom_snaps.npy"), np.asarray(rom_snaps, dtype=np.float64))

            if args.plot and hdm_snaps is not None:
                plot_snaps(
                    GRID_X,
                    hdm_snaps,
                    rom_snaps=rom_snaps,
                    steps=range(0, int(args.num_steps) + 1, max(1, int(args.num_steps) // 5)),
                    out_path=os.path.join(mu_out, "hdm_vs_qtot_reconstruction.png"),
                    title=f"HDM/q_tot reconstruction, mu=({mu[0]:.3f}, {mu[1]:.4f})",
                )

            rows.append((tag, rel_state_error, elapsed))
            if np.isfinite(rel_state_error):
                print(f"[POD-ANN Stage2] q_tot shape={q_tot.shape} rel_state_error={rel_state_error:.3e}")
            else:
                print(f"[POD-ANN Stage2] q_tot shape={q_tot.shape} rel_state_error=not_computed")
        return rows

    rows = build_split("train", mu_list, per_mu_dir)
    val_rows = build_split("val", validation_mu_list, val_per_mu_dir) if validation_mu_list else []

    metadata_path = os.path.join(out_dir, "metadata.npz")
    np.savez(
        metadata_path,
        source=np.asarray(args.source),
        n_tot=np.asarray(n_tot, dtype=np.int64),
        n_available=np.asarray(n_available, dtype=np.int64),
        dt=np.asarray(float(args.dt), dtype=np.float64),
        num_steps=np.asarray(int(args.num_steps), dtype=np.int64),
        basis_path=np.asarray(basis_path),
        u_ref_path=np.asarray(u_ref_path),
        train_mu=np.asarray(mu_list, dtype=np.float64),
        validation_mu=np.asarray(validation_mu_list, dtype=np.float64).reshape(-1, 2),
        has_validation_split=np.asarray(bool(validation_mu_list)),
        training_preset=np.asarray(args.training_preset),
        reuse_dataset_dirs=np.asarray([os.path.abspath(os.path.expanduser(d)) for d in args.reuse_dataset_dir]),
        validation_preset=np.asarray(args.validation_preset),
        validation_dir=np.asarray(val_dir if validation_mu_list else ""),
        created_at=np.asarray(datetime.now().isoformat(timespec="seconds")),
    )

    summary_path = os.path.join(out_dir, "stage2_qtot_dataset_summary.txt")
    _write_summary(
        summary_path,
        [
            ("created_at", datetime.now().isoformat(timespec="seconds")),
            ("source", args.source),
            ("output_dir", out_dir),
            ("training_preset", args.training_preset),
            ("num_training_parameters", len(mu_list)),
            ("num_validation_parameters", len(validation_mu_list)),
            ("skipped_validation_points_already_in_training", removed_validation_mu_list if removed_validation_mu_list else "none"),
            ("reuse_dataset_dirs", [os.path.abspath(os.path.expanduser(d)) for d in args.reuse_dataset_dir] if args.reuse_dataset_dir else "none"),
            ("validation_dir", val_dir if validation_mu_list else "none"),
            ("validation_points", validation_mu_list if validation_mu_list else "none"),
            ("n_tot", n_tot),
            ("num_time_samples_per_parameter", int(args.num_steps) + 1),
            ("num_samples_total", len(mu_list) * (int(args.num_steps) + 1)),
            ("num_validation_samples_total", len(validation_mu_list) * (int(args.num_steps) + 1)),
            ("basis_path", basis_path),
            ("u_ref_path", u_ref_path),
            ("metadata_npz", metadata_path),
            ("mean_relative_state_error", _finite_mean([r[1] for r in rows])),
            ("max_relative_state_error", _finite_max([r[1] for r in rows])),
            (
                "mean_validation_relative_state_error",
                _finite_mean([r[1] for r in val_rows]) if val_rows else "none",
            ),
            (
                "max_validation_relative_state_error",
                _finite_max([r[1] for r in val_rows]) if val_rows else "none",
            ),
        ],
    )
    print(f"\n[POD-ANN Stage2] metadata: {metadata_path}")
    print(f"[POD-ANN Stage2] summary:  {summary_path}")
    return out_dir


if __name__ == "__main__":
    main()
