#!/usr/bin/env python3
"""Run global affine POD-ECM/ECSW-LSPG HPROM for one 1D Burgers point."""

import os
import tempfile
import time
from datetime import datetime

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from burgers.config import DT, GRID_X, NUM_CELLS, NUM_STEPS, TIME_SCHEME, U0
from burgers.core import get_snapshot_params, load_or_compute_snaps, param_to_snap_fn, plot_snaps
from burgers.ecsw_utils import (
    build_ecsw_snapshot_plan,
    hyper_reduction_label,
    normalize_hyper_reduction_method,
    select_hyper_reduction_weights,
)
from burgers.linear_manifold import (
    compute_ecsw_training_matrix_1d,
    inviscid_burgers_implicit1d_lspg_ecsw,
)


def _load_pod_data(pod_dir, state_size):
    basis_path = os.path.join(pod_dir, "basis.npy")
    sigma_path = os.path.join(pod_dir, "sigma.npy")
    u_ref_path = os.path.join(pod_dir, "u_ref.npy")
    metadata_path = os.path.join(pod_dir, "stage1_pod_metadata.npz")

    if not os.path.exists(basis_path):
        raise FileNotFoundError(f"POD basis not found at {basis_path}. Run POD/stage1_build_pod_basis.py first.")
    if not os.path.exists(sigma_path):
        raise FileNotFoundError(f"POD singular values not found at {sigma_path}.")

    basis_full = np.asarray(np.load(basis_path, allow_pickle=False), dtype=np.float64)
    sigma = np.asarray(np.load(sigma_path, allow_pickle=False), dtype=np.float64)
    if basis_full.ndim != 2 or basis_full.shape[0] != state_size:
        raise ValueError(f"Basis/state mismatch: basis shape {basis_full.shape}, state size {state_size}.")

    if os.path.exists(u_ref_path):
        u_ref = np.asarray(np.load(u_ref_path, allow_pickle=False), dtype=np.float64).reshape(-1)
    else:
        u_ref = np.zeros(state_size, dtype=np.float64)
    if u_ref.size != state_size:
        raise ValueError(f"u_ref has size {u_ref.size}, expected {state_size}.")

    metadata = {}
    if os.path.exists(metadata_path):
        data = np.load(metadata_path, allow_pickle=True)
        for key in data.files:
            val = data[key]
            metadata[key] = val.item() if np.asarray(val).shape == () else val

    return basis_full, sigma, u_ref, metadata, basis_path


def _write_report(report_path, sections):
    lines = []
    for section, items in sections:
        lines.append(f"[{section}]")
        for key, value in items:
            lines.append(f"{key}: {value}")
        lines.append("")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines).rstrip() + "\n")


def _save_weights_plot(weights, out_path):
    x = 0.5 * (GRID_X[1:] + GRID_X[:-1])
    sample = np.flatnonzero(weights > 0.0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(x[sample], weights[sample], s=12)
    ax.set_xlabel("x")
    ax.set_ylabel("hyper-reduction weight")
    ax.set_title(f"1D sampled mesh: {sample.size} sampled cells")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _default_results_dir(hyper_reduction_method):
    return os.path.join("Results", f"HPROM-{hyper_reduction_label(hyper_reduction_method)}")


def _weights_file_has_positive_entries(path):
    if not os.path.exists(path):
        return False
    try:
        weights = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(-1)
    except Exception:
        return False
    return bool(np.any(weights > 0.0))


def build_ecsw_weights(
    basis,
    snap_folder,
    weights_path,
    metadata_path,
    plot_path,
    dt=DT,
    num_steps=NUM_STEPS,
    snapshot_percent=1.0,
    random_seed=42,
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
    hyper_reduction_method="ecm",
    nnls_maxiter=None,
    weight_zero_tol=1e-12,
    ecsw_num_subdomains=1,
):
    hyper_reduction_method = normalize_hyper_reduction_method(hyper_reduction_method)
    method_label = hyper_reduction_label(hyper_reduction_method)
    mu_samples = get_snapshot_params()
    plan = build_ecsw_snapshot_plan(
        num_steps=num_steps,
        num_mu=len(mu_samples),
        percent=snapshot_percent,
        random_seed=random_seed,
    )

    print(
        f"[{method_label}] Snapshot selection "
        f"{plan['num_selected_total']} / {plan['num_candidates_total']} candidate pairs "
        f"({snapshot_percent:.3g}%)."
    )
    print(f"[{method_label}] Selected snapshots per mu: {plan['num_selected_per_mu']}")

    blocks = []
    t0 = time.time()
    for imu, mu in enumerate(mu_samples):
        snaps = load_or_compute_snaps(
            mu,
            GRID_X,
            U0,
            dt,
            num_steps,
            snap_folder=snap_folder,
        )
        now_cols = np.asarray(plan["selected_now_cols_by_mu"][imu], dtype=int)
        prev_cols = now_cols - 1
        if now_cols.size == 0:
            continue
        print(f"[{method_label}] Building training block for mu=({mu[0]:.3f}, {mu[1]:.4f}), pairs={now_cols.size}")
        blocks.append(
            compute_ecsw_training_matrix_1d(
                snaps[:, now_cols],
                snaps[:, prev_cols],
                basis,
                GRID_X,
                dt,
                mu,
            )
        )

    if not blocks:
        raise RuntimeError("No hyper-reduction training blocks were generated.")

    C = np.vstack(blocks)
    print(f"[{method_label}] Stacked training matrix C shape: {C.shape}")

    if hyper_reduction_method == "ecm":
        print(f"[{method_label}] Compressing ECM equation space by SVD of C.T")
    else:
        print(f"[{method_label}] Solving Joshua-style scaled NNLS on C")
        if max(1, int(ecsw_num_subdomains)) > 1:
            print(
                f"[{method_label}] Diagnostic local block mode: "
                f"{max(1, int(ecsw_num_subdomains))} subdomains"
            )
    weights, selection_info = select_hyper_reduction_weights(
        C,
        method=hyper_reduction_method,
        ecm_svd_tol=ecm_svd_tol,
        ecm_tol=ecm_tol,
        nnls_maxiter=nnls_maxiter,
        weight_zero_tol=weight_zero_tol,
        ecsw_num_subdomains=ecsw_num_subdomains,
    )
    selected = selection_info["selected_cells"]
    selected_weights = selection_info["selected_weights"]
    residual_basis_shape = selection_info["residual_basis_shape"]
    effective_ecsw_num_subdomains = selection_info["ecsw_num_subdomains"]
    if residual_basis_shape is not None:
        print(f"[{method_label}] ECM residual basis shape: {residual_basis_shape}")

    training_residual = selection_info["training_residual"]
    elapsed = time.time() - t0

    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    np.save(weights_path, weights)
    np.savez(
        metadata_path,
        weights=weights,
        selected_cells=selected,
        selected_weights=selected_weights,
        training_residual=np.asarray(training_residual, dtype=np.float64),
        ecsw_residual=np.asarray(training_residual, dtype=np.float64),
        elapsed_seconds=np.asarray(elapsed, dtype=np.float64),
        C_shape=np.asarray(C.shape, dtype=np.int64),
        residual_basis_shape=np.asarray(residual_basis_shape if residual_basis_shape is not None else (), dtype=np.int64),
        snapshot_percent=np.asarray(float(snapshot_percent), dtype=np.float64),
        random_seed=np.asarray(int(random_seed), dtype=np.int64),
        ecm_svd_tol=np.asarray(float(ecm_svd_tol), dtype=np.float64),
        ecm_tol=np.asarray(float(ecm_tol), dtype=np.float64),
        nnls_maxiter=np.asarray(-1 if nnls_maxiter is None else int(nnls_maxiter), dtype=np.int64),
        weight_zero_tol=np.asarray(float(weight_zero_tol), dtype=np.float64),
        ecsw_num_subdomains=np.asarray(int(effective_ecsw_num_subdomains), dtype=np.int64),
        hyper_reduction_method=np.asarray(hyper_reduction_method),
        num_selected_total=np.asarray(plan["num_selected_total"], dtype=np.int64),
        num_selected_per_mu=np.asarray(plan["num_selected_per_mu"], dtype=np.int64),
    )
    _save_weights_plot(weights, plot_path)

    print(f"[{method_label}] weights saved: {weights_path}")
    print(f"[{method_label}] metadata saved: {metadata_path}")
    print(f"[{method_label}] reduced mesh plot saved: {plot_path}")
    print(f"[{method_label}] nonzero weights: {selected.size}")
    print(f"[{method_label}] training residual: {training_residual:.3e}")
    print(f"[{method_label}] elapsed: {elapsed:.3e}s")

    return weights, {
        "elapsed_ecsw": elapsed,
        "ecsw_residual": training_residual,
        "training_residual": training_residual,
        "num_nonzero_weights": int(selected.size),
        "C_shape": C.shape,
        "residual_basis_shape": residual_basis_shape,
        "hyper_reduction_method": hyper_reduction_method,
        "nnls_maxiter": None if nnls_maxiter is None else int(nnls_maxiter),
        "weight_zero_tol": float(weight_zero_tol),
        "ecsw_num_subdomains": int(effective_ecsw_num_subdomains),
        "plan": plan,
    }


def main(
    mu1=4.56,
    mu2=0.019,
    pod_dir="POD",
    num_modes=None,
    dt=DT,
    num_steps=NUM_STEPS,
    snap_folder=None,
    results_dir=None,
    compute_ecsw=None,
    compute_hyper_reduction=None,
    force_rebuild=False,
    hyper_reduction_method="ecm",
    ecsw_snapshot_percent=1.0,
    ecsw_random_seed=42,
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
    nnls_maxiter=None,
    weight_zero_tol=1e-12,
    ecsw_num_subdomains=1,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
):
    hyper_reduction_method = normalize_hyper_reduction_method(hyper_reduction_method)
    method_label = hyper_reduction_label(hyper_reduction_method)
    if compute_hyper_reduction is None:
        compute_hyper_reduction = compute_ecsw
    if force_rebuild:
        compute_hyper_reduction = True
    if results_dir is None:
        results_dir = _default_results_dir(hyper_reduction_method)
    if snap_folder is None:
        snap_folder = os.path.join("Results", "param_snaps")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    mu = [float(mu1), float(mu2)]
    basis_full, sigma, u_ref, metadata, basis_path = _load_pod_data(pod_dir, U0.size)
    n_available = basis_full.shape[1]
    n_keep = n_available if num_modes is None else int(num_modes)
    if n_keep < 1 or n_keep > n_available:
        raise ValueError(f"Requested num_modes={n_keep}, available modes={n_available}.")
    basis = basis_full[:, :n_keep]

    weights_path = os.path.join(pod_dir, f"hprom_{hyper_reduction_method}_weights_lspg_n{n_keep}.npy")
    ecsw_meta_path = os.path.join(pod_dir, f"hprom_{hyper_reduction_method}_weights_lspg_n{n_keep}_metadata.npz")
    reduced_mesh_plot_path = os.path.join(results_dir, "hprom_reduced_mesh.png")

    if compute_hyper_reduction is None:
        weights_valid = _weights_file_has_positive_entries(weights_path)
        compute_hyper_reduction = not weights_valid
        if os.path.exists(weights_path) and not weights_valid:
            print(f"[{method_label}] Existing weights have no positive entries; rebuilding.")
    elif compute_hyper_reduction and force_rebuild:
        print(f"[{method_label}] Force rebuild requested; rebuilding hyper-reduction weights.")

    if compute_hyper_reduction:
        weights, ecsw_info = build_ecsw_weights(
            basis=basis,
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
            hyper_reduction_method=hyper_reduction_method,
            nnls_maxiter=nnls_maxiter,
            weight_zero_tol=weight_zero_tol,
            ecsw_num_subdomains=ecsw_num_subdomains,
        )
    else:
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"{method_label} weights not found at {weights_path}. Rebuild hyper-reduction weights first.")
        weights = np.asarray(np.load(weights_path, allow_pickle=False), dtype=np.float64)
        ecsw_info = {
            "elapsed_ecsw": None,
            "ecsw_residual": None,
            "training_residual": None,
            "num_nonzero_weights": int(np.sum(weights > 0.0)),
            "C_shape": None,
            "residual_basis_shape": None,
            "hyper_reduction_method": hyper_reduction_method,
            "nnls_maxiter": nnls_maxiter,
            "weight_zero_tol": weight_zero_tol,
            "ecsw_num_subdomains": int(ecsw_num_subdomains),
            "plan": None,
        }
        print(f"[{method_label}] Loaded weights from: {weights_path}")

    hdm_path = param_to_snap_fn(mu, snap_folder=snap_folder)
    hdm_was_cached = os.path.exists(hdm_path)
    print(f"[HPROM-{method_label}] HDM snapshot file: {hdm_path}")
    if hdm_was_cached:
        print(f"[HPROM-{method_label}] HDM snapshots found. Loading before HPROM solve.")
    else:
        print(f"[HPROM-{method_label}] HDM snapshots not found. Computing HDM before HPROM solve.")
    t0 = time.time()
    hdm_snaps = load_or_compute_snaps(mu, GRID_X, U0, dt, num_steps, snap_folder=snap_folder)
    elapsed_hdm = time.time() - t0

    t0 = time.time()
    hprom_snaps, hprom_times = inviscid_burgers_implicit1d_lspg_ecsw(
        grid_x=GRID_X,
        u0=U0,
        dt=dt,
        num_steps=num_steps,
        mu=mu,
        basis=basis,
        weights=weights,
        u_ref=u_ref,
        max_its=max_its,
        relnorm_cutoff=relnorm_cutoff,
        min_delta=min_delta,
        linear_solver=linear_solver,
        normal_eq_reg=normal_eq_reg,
    )
    elapsed_hprom = time.time() - t0
    num_its, jac_time, res_time, ls_time = hprom_times

    denom = np.linalg.norm(hdm_snaps)
    rel_err = np.linalg.norm(hdm_snaps - hprom_snaps) / (denom if denom > 0.0 else 1.0)
    final_rel_err = np.linalg.norm(hdm_snaps[:, -1] - hprom_snaps[:, -1]) / (
        np.linalg.norm(hdm_snaps[:, -1]) or 1.0
    )

    stem = f"hprom_{hyper_reduction_method}_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}"
    hprom_path = os.path.join(results_dir, f"{stem}_snaps.npy")
    np.save(hprom_path, hprom_snaps)
    fig_path = os.path.join(results_dir, f"{stem}.png")
    plot_snaps(
        GRID_X,
        hdm_snaps,
        rom_snaps=hprom_snaps,
        steps=range(0, int(num_steps) + 1, max(1, int(num_steps) // 5)),
        out_path=fig_path,
        title=f"HDM/HPROM-{method_label} 1D Burgers, mu=({mu[0]:.2f}, {mu[1]:.3f})",
    )

    report_path = os.path.join(results_dir, f"{stem}_summary.txt")
    _write_report(
        report_path,
        [
            ("run", [("timestamp", datetime.now().isoformat(timespec="seconds")), ("script", "run_hprom.py")]),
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
                    ("num_modes", int(n_keep)),
                    ("linear_solver", linear_solver),
                    ("normal_eq_reg", f"{float(normal_eq_reg):.8e}"),
                    ("hyper_reduction_method", hyper_reduction_method),
                    ("force_rebuild", bool(force_rebuild)),
                    ("hdm_snapshot_file", hdm_path),
                    ("hdm_loaded_from_cache", bool(hdm_was_cached)),
                ],
            ),
            (
                "hyper_reduction",
                [
                    ("weights_path", weights_path),
                    ("metadata_path", ecsw_meta_path),
                    ("num_nonzero_weights", ecsw_info["num_nonzero_weights"]),
                    ("training_residual", ecsw_info.get("training_residual", ecsw_info["ecsw_residual"])),
                    ("build_time_seconds", ecsw_info["elapsed_ecsw"]),
                    ("snapshot_percent", ecsw_snapshot_percent),
                    ("random_seed", ecsw_random_seed),
                    ("ecm_svd_tol", ecm_svd_tol),
                    ("ecm_tol", ecm_tol),
                    ("nnls_maxiter", nnls_maxiter),
                    ("weight_zero_tol", weight_zero_tol),
                    ("ecsw_num_subdomains", ecsw_num_subdomains),
                ],
            ),
            (
                "results",
                [
                    ("relative_error_all_snapshots", f"{rel_err:.8e}"),
                    ("relative_error_final_snapshot", f"{final_rel_err:.8e}"),
                    ("elapsed_hdm_before_hprom_seconds", f"{elapsed_hdm:.8e}"),
                    ("elapsed_hprom_seconds", f"{elapsed_hprom:.8e}"),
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
                    ("plot_png", fig_path),
                    ("summary_txt", report_path),
                    ("reduced_mesh_png", reduced_mesh_plot_path),
                ],
            ),
        ],
    )

    print(f"[HPROM-{method_label}] Relative error over all snapshots: {rel_err:.3e}")
    print(f"[HPROM-{method_label}] Final snapshot relative error: {final_rel_err:.3e}")
    print(f"[HPROM-{method_label}] Elapsed HPROM time: {elapsed_hprom:.3e}s")
    print(f"[HPROM-{method_label}] Summary saved: {report_path}")
    print(f"[HPROM-{method_label}] Plot saved: {fig_path}")
    return hprom_snaps, rel_err


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run one 1D POD-HPROM test point.")
    parser.add_argument("--mu1", type=float, default=4.56)
    parser.add_argument("--mu2", type=float, default=0.019)
    parser.add_argument("--pod-dir", default="POD")
    parser.add_argument("--num-modes", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--snap-folder", default=None)
    parser.add_argument("--hyper-reduction", choices=("ecm", "ecsw", "nnls"), default="ecm")
    parser.add_argument("--compute-hyper-reduction", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true", help="Explicit alias for rebuilding hyper-reduction weights.")
    parser.add_argument("--compute-ecsw", action="store_true", help="Compatibility alias for --compute-hyper-reduction.")
    parser.add_argument("--ecsw-snapshot-percent", type=float, default=1.0)
    parser.add_argument("--ecsw-random-seed", type=int, default=42)
    parser.add_argument("--ecm-svd-tol", type=float, default=1e-8)
    parser.add_argument("--ecm-tol", type=float, default=1e-8)
    parser.add_argument("--nnls-maxiter", type=int, default=None)
    parser.add_argument("--weight-zero-tol", type=float, default=1e-12)
    parser.add_argument("--ecsw-num-subdomains", type=int, default=1)
    args = parser.parse_args()
    main(
        mu1=args.mu1,
        mu2=args.mu2,
        pod_dir=args.pod_dir,
        num_modes=args.num_modes,
        snap_folder=args.snap_folder,
        results_dir=args.results_dir,
        compute_hyper_reduction=True if (args.compute_hyper_reduction or args.compute_ecsw or args.force_rebuild) else None,
        force_rebuild=args.force_rebuild,
        hyper_reduction_method=args.hyper_reduction,
        ecsw_snapshot_percent=args.ecsw_snapshot_percent,
        ecsw_random_seed=args.ecsw_random_seed,
        ecm_svd_tol=args.ecm_svd_tol,
        ecm_tol=args.ecm_tol,
        nnls_maxiter=args.nnls_maxiter,
        weight_zero_tol=args.weight_zero_tol,
        ecsw_num_subdomains=args.ecsw_num_subdomains,
    )
