#!/usr/bin/env python3
"""Run 1D PROM-ANN Case 2 with ECSW hyper-reduction."""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ann_utils import load_qtot_model, predict_qtot
from burgers.config import DT, GRID_X, NUM_CELLS, NUM_STEPS, TIME_SCHEME, U0
from burgers.core import load_or_compute_snaps, param_to_snap_fn, plot_snaps
from burgers.pod_ann_manifold import inviscid_burgers_implicit1d_lspg_pod_ann_case2_ecsw
from run_hprom import build_ecsw_weights


DEFAULT_MODEL_PATH = os.path.join("POD-ANN", "models", "qtot_master_n143_case2_5x5.pt")


def _load_pod(pod_dir, n_tot):
    basis_path = os.path.join(pod_dir, "basis.npy")
    u_ref_path = os.path.join(pod_dir, "u_ref.npy")
    if not os.path.exists(basis_path):
        raise FileNotFoundError(f"Missing POD basis: {basis_path}")

    basis_full = np.asarray(np.load(basis_path, allow_pickle=False), dtype=np.float64)
    if basis_full.ndim != 2:
        raise ValueError(f"basis.npy must be 2D, got {basis_full.shape}.")
    if basis_full.shape[0] != U0.size:
        raise ValueError(f"Basis/state mismatch: basis rows={basis_full.shape[0]}, state={U0.size}.")
    if basis_full.shape[1] < int(n_tot):
        raise ValueError(f"Basis has {basis_full.shape[1]} modes, but n_tot={n_tot} is required.")

    if os.path.exists(u_ref_path):
        u_ref = np.asarray(np.load(u_ref_path, allow_pickle=False), dtype=np.float64).reshape(-1)
    else:
        u_ref = np.zeros(U0.size, dtype=np.float64)
    if u_ref.size != U0.size:
        raise ValueError(f"u_ref has size {u_ref.size}, expected {U0.size}.")

    return basis_full[:, : int(n_tot)], u_ref, basis_path, u_ref_path


def _write_report(path, sections):
    lines = []
    for section, items in sections:
        lines.append(f"[{section}]")
        for key, value in items:
            lines.append(f"{key}: {value}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines).rstrip() + "\n")


def _safe_tag(mu):
    return f"mu1_{float(mu[0]):.2f}_mu2_{float(mu[1]):.3f}"


def main(
    mu1=4.56,
    mu2=0.019,
    pod_dir="POD",
    model_path=None,
    n_primary=10,
    dt=DT,
    num_steps=NUM_STEPS,
    snap_folder=None,
    results_dir=os.path.join("Results", "PROM-ANN", "Case2HPROM"),
    device="auto",
    compute_ecsw=None,
    ecsw_snapshot_percent=1.0,
    ecsw_random_seed=42,
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
):
    if snap_folder is None:
        snap_folder = os.path.join("Results", "param_snaps")
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    device = str(device).strip().lower()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[PROM-ANN Case2 HPROM] CUDA requested but unavailable; using CPU.")
        device = "cpu"

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    mu = [float(mu1), float(mu2)]
    model, ckpt = load_qtot_model(model_path, device=device)
    n_tot = int(ckpt["n_tot"])
    n_primary = int(n_primary)
    if n_primary < 1 or n_primary >= n_tot:
        raise ValueError(f"n_primary={n_primary} must be in [1, n_tot-1] with n_tot={n_tot}.")

    basis_tot, u_ref, basis_path, u_ref_path = _load_pod(pod_dir, n_tot)
    basis_primary = basis_tot[:, :n_primary]
    basis_secondary = basis_tot[:, n_primary:n_tot]

    weights_path = os.path.join(pod_dir, f"ecsw_weights_case2_primary_n{n_primary}.npy")
    ecsw_meta_path = os.path.join(pod_dir, f"ecsw_weights_case2_primary_n{n_primary}_metadata.npz")
    reduced_mesh_plot_path = os.path.join(results_dir, f"case2_hprom_reduced_mesh_n{n_primary}.png")

    if compute_ecsw is None:
        compute_ecsw = not os.path.exists(weights_path)

    if compute_ecsw:
        weights, ecsw_info = build_ecsw_weights(
            basis=basis_primary,
            snap_folder=snap_folder,
            weights_path=weights_path,
            metadata_path=ecsw_meta_path,
            plot_path=reduced_mesh_plot_path,
            dt=dt,
            num_steps=num_steps,
            snapshot_percent=ecsw_snapshot_percent,
            random_seed=ecsw_random_seed,
            ecm_svd_tol=ecm_svd_tol,
            ecm_tol=ecm_tol,
        )
    else:
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Case 2 ECSW weights not found at {weights_path}.")
        weights = np.asarray(np.load(weights_path, allow_pickle=False), dtype=np.float64)
        ecsw_info = {
            "elapsed_ecsw": None,
            "ecsw_residual": None,
            "num_nonzero_weights": int(np.sum(weights > 0.0)),
        }
        print(f"[PROM-ANN Case2 HPROM] Loaded ECSW weights from: {weights_path}")

    def secondary_coordinate_fn(t):
        q_tot = predict_qtot(model, mu, t, device=device)
        if q_tot.size != n_tot:
            raise ValueError(f"ANN returned {q_tot.size} coefficients, expected {n_tot}.")
        return q_tot[n_primary:n_tot]

    hdm_path = param_to_snap_fn(mu, snap_folder=snap_folder)
    hdm_was_cached = os.path.exists(hdm_path)
    print(f"[PROM-ANN Case2 HPROM] HDM snapshot file: {hdm_path}")
    if hdm_was_cached:
        print("[PROM-ANN Case2 HPROM] HDM snapshots found. Loading before HPROM solve.")
    else:
        print("[PROM-ANN Case2 HPROM] HDM snapshots not found. Computing before HPROM solve.")
    t0 = time.time()
    hdm_snaps = load_or_compute_snaps(mu, GRID_X, U0, dt, num_steps, snap_folder=snap_folder)
    elapsed_hdm = time.time() - t0

    print(f"[PROM-ANN Case2 HPROM] checkpoint = {model_path}")
    print(f"[PROM-ANN Case2 HPROM] model output = q_tot, n_tot={n_tot}")
    print(f"[PROM-ANN Case2 HPROM] online primary modes n={n_primary}")
    print(f"[PROM-ANN Case2 HPROM] injected ANN secondary modes = {n_tot - n_primary}")
    print(f"[PROM-ANN Case2 HPROM] ECSW sampled cells = {int(np.sum(weights > 0.0))}")

    t0 = time.time()
    hprom_snaps, hprom_times, q_primary, q_full = inviscid_burgers_implicit1d_lspg_pod_ann_case2_ecsw(
        grid_x=GRID_X,
        u0=U0,
        dt=dt,
        num_steps=num_steps,
        mu=mu,
        basis_primary=basis_primary,
        basis_secondary=basis_secondary,
        secondary_coordinate_fn=secondary_coordinate_fn,
        weights=weights,
        u_ref=u_ref,
        max_its=max_its,
        relnorm_cutoff=relnorm_cutoff,
        min_delta=min_delta,
        linear_solver=linear_solver,
        normal_eq_reg=normal_eq_reg,
        return_red_coords=True,
    )
    elapsed_hprom = time.time() - t0
    num_its, jac_time, res_time, ls_time = hprom_times

    denom = np.linalg.norm(hdm_snaps)
    rel_err = float(np.linalg.norm(hdm_snaps - hprom_snaps) / (denom if denom > 0.0 else 1.0))
    final_rel_err = float(
        np.linalg.norm(hdm_snaps[:, -1] - hprom_snaps[:, -1]) / (np.linalg.norm(hdm_snaps[:, -1]) or 1.0)
    )

    tag = _safe_tag(mu)
    stem = f"case2_hprom_ann_qtot_trimmed_{tag}_n{n_primary}_ntot{n_tot}"
    hprom_path = os.path.join(results_dir, f"{stem}_snaps.npy")
    q_path = os.path.join(results_dir, f"{stem}_qtot.npy")
    q_primary_path = os.path.join(results_dir, f"{stem}_qprimary.npy")
    fig_path = os.path.join(results_dir, f"{stem}.png")
    report_path = os.path.join(results_dir, f"{stem}_summary.txt")

    np.save(hprom_path, hprom_snaps)
    np.save(q_path, q_full)
    np.save(q_primary_path, q_primary)
    plot_snaps(
        GRID_X,
        hdm_snaps,
        rom_snaps=hprom_snaps,
        steps=range(0, int(num_steps) + 1, max(1, int(num_steps) // 5)),
        out_path=fig_path,
        title=f"HDM/PROM-ANN Case 2 HPROM, mu=({mu[0]:.2f}, {mu[1]:.3f})",
    )

    _write_report(
        report_path,
        [
            ("run", [("timestamp", datetime.now().isoformat(timespec="seconds")), ("script", "POD-ANN/run_hprom_ann_case_2.py")]),
            (
                "configuration",
                [
                    ("mu1", f"{mu[0]:.8e}"),
                    ("mu2", f"{mu[1]:.8e}"),
                    ("dt", f"{float(dt):.8e}"),
                    ("num_steps", int(num_steps)),
                    ("num_cells", int(NUM_CELLS)),
                    ("time_scheme", TIME_SCHEME),
                    ("basis_path", basis_path),
                    ("u_ref_path", u_ref_path if os.path.exists(u_ref_path) else "zeros"),
                    ("model_path", os.path.abspath(model_path)),
                    ("model_dataset_dir", ckpt.get("dataset_dir", "unknown")),
                    ("model_output_kind", "q_tot"),
                    ("n_tot", int(n_tot)),
                    ("n_primary", int(n_primary)),
                    ("n_secondary_injected", int(n_tot - n_primary)),
                    ("linear_solver", linear_solver),
                    ("normal_eq_reg", f"{float(normal_eq_reg):.8e}"),
                    ("hdm_snapshot_file", hdm_path),
                    ("hdm_loaded_from_cache", bool(hdm_was_cached)),
                    ("device", device),
                ],
            ),
            (
                "ecsw",
                [
                    ("weights_path", weights_path),
                    ("metadata_path", ecsw_meta_path),
                    ("num_nonzero_weights", ecsw_info["num_nonzero_weights"]),
                    ("ecsw_training_residual", ecsw_info["ecsw_residual"]),
                    ("ecsw_build_time_seconds", ecsw_info["elapsed_ecsw"]),
                    ("ecsw_snapshot_percent", ecsw_snapshot_percent),
                    ("ecsw_random_seed", ecsw_random_seed),
                    ("ecm_svd_tol", ecm_svd_tol),
                    ("ecm_tol", ecm_tol),
                ],
            ),
            (
                "results",
                [
                    ("relative_error_all_snapshots", f"{rel_err:.8e}"),
                    ("relative_error_final_snapshot", f"{final_rel_err:.8e}"),
                    ("elapsed_hdm_before_hprom_seconds", f"{elapsed_hdm:.8e}"),
                    ("elapsed_case2_hprom_seconds", f"{elapsed_hprom:.8e}"),
                    ("gauss_newton_iterations", int(num_its)),
                    ("jacobian_time_seconds", f"{jac_time:.8e}"),
                    ("residual_time_seconds", f"{res_time:.8e}"),
                    ("least_squares_time_seconds", f"{ls_time:.8e}"),
                ],
            ),
            (
                "outputs",
                [
                    ("hprom_snapshots_npy", hprom_path),
                    ("qtot_npy", q_path),
                    ("qprimary_npy", q_primary_path),
                    ("plot_png", fig_path),
                    ("summary_txt", report_path),
                    ("reduced_mesh_png", reduced_mesh_plot_path),
                ],
            ),
        ],
    )

    print(f"[PROM-ANN Case2 HPROM] Relative error over all snapshots: {rel_err:.3e}")
    print(f"[PROM-ANN Case2 HPROM] Final snapshot relative error: {final_rel_err:.3e}")
    print(f"[PROM-ANN Case2 HPROM] Elapsed HPROM time: {elapsed_hprom:.3e}s")
    print(f"[PROM-ANN Case2 HPROM] Summary saved: {report_path}")
    print(f"[PROM-ANN Case2 HPROM] Plot saved: {fig_path}")
    return hprom_snaps, rel_err


def _main_cli(argv=None):
    parser = argparse.ArgumentParser(description="Run PROM-ANN Case 2 ECSW HPROM.")
    parser.add_argument("--mu1", type=float, default=4.56)
    parser.add_argument("--mu2", type=float, default=0.019)
    parser.add_argument("--pod-dir", default="POD")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--n-primary", type=int, default=10)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--snap-folder", default=None)
    parser.add_argument("--results-dir", default=os.path.join("Results", "PROM-ANN", "Case2HPROM"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compute-ecsw", action="store_true")
    parser.add_argument("--ecsw-snapshot-percent", type=float, default=1.0)
    parser.add_argument("--ecsw-random-seed", type=int, default=42)
    parser.add_argument("--ecm-svd-tol", type=float, default=1e-8)
    parser.add_argument("--ecm-tol", type=float, default=1e-8)
    parser.add_argument("--max-its", type=int, default=20)
    parser.add_argument("--relnorm-cutoff", type=float, default=1e-5)
    parser.add_argument("--min-delta", type=float, default=1e-2)
    parser.add_argument("--linear-solver", choices=("lstsq", "normal_eq"), default="normal_eq")
    parser.add_argument("--normal-eq-reg", type=float, default=1e-12)
    args = parser.parse_args(argv)
    return main(
        mu1=args.mu1,
        mu2=args.mu2,
        pod_dir=args.pod_dir,
        model_path=args.model_path,
        n_primary=args.n_primary,
        dt=args.dt,
        num_steps=args.num_steps,
        snap_folder=args.snap_folder,
        results_dir=args.results_dir,
        device=args.device,
        compute_ecsw=True if args.compute_ecsw else None,
        ecsw_snapshot_percent=args.ecsw_snapshot_percent,
        ecsw_random_seed=args.ecsw_random_seed,
        ecm_svd_tol=args.ecm_svd_tol,
        ecm_tol=args.ecm_tol,
        max_its=args.max_its,
        relnorm_cutoff=args.relnorm_cutoff,
        min_delta=args.min_delta,
        linear_solver=args.linear_solver,
        normal_eq_reg=args.normal_eq_reg,
    )


if __name__ == "__main__":
    _main_cli()
