#!/usr/bin/env python3
"""Run global affine POD-ECSW-LSPG HPROM for one 1D Burgers point."""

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
    EmpiricalCubatureMethod,
    build_ecsw_snapshot_plan,
    direct_left_singular_vectors,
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
    ax.set_ylabel("ECSW weight")
    ax.set_title(f"1D ECSW reduced mesh: {sample.size} sampled cells")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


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
):
    mu_samples = get_snapshot_params()
    plan = build_ecsw_snapshot_plan(
        num_steps=num_steps,
        num_mu=len(mu_samples),
        percent=snapshot_percent,
        random_seed=random_seed,
    )

    print(
        "[ECSW] Snapshot selection "
        f"{plan['num_selected_total']} / {plan['num_candidates_total']} candidate pairs "
        f"({snapshot_percent:.3g}%)."
    )
    print(f"[ECSW] Selected snapshots per mu: {plan['num_selected_per_mu']}")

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
        print(f"[ECSW] Building training block for mu=({mu[0]:.3f}, {mu[1]:.4f}), pairs={now_cols.size}")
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
        raise RuntimeError("No ECSW training blocks were generated.")

    C = np.vstack(blocks)
    print(f"[ECSW] Stacked training matrix C shape: {C.shape}")

    print("[ECSW] Compressing ECM equation space by SVD of C.T")
    residual_basis = direct_left_singular_vectors(C.T, relative_tolerance=ecm_svd_tol)
    print(f"[ECSW] ECM residual basis shape: {residual_basis.shape}")

    selector = EmpiricalCubatureMethod(ECM_tolerance=ecm_tol)
    selector.SetUp(residual_basis, constrain_sum_of_weights=True)
    selector.Run()
    selected = np.asarray(selector.z, dtype=int).reshape(-1)
    selected_weights = np.asarray(selector.w, dtype=np.float64).reshape(-1)

    weights = np.zeros(NUM_CELLS, dtype=np.float64)
    weights[selected] = selected_weights

    b = C.sum(axis=1)
    denom = np.linalg.norm(b)
    ecsw_residual = float(np.linalg.norm(C @ weights - b) / denom) if denom > 0.0 else np.nan
    elapsed = time.time() - t0

    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    np.save(weights_path, weights)
    np.savez(
        metadata_path,
        weights=weights,
        selected_cells=selected,
        selected_weights=selected_weights,
        ecsw_residual=np.asarray(ecsw_residual, dtype=np.float64),
        elapsed_seconds=np.asarray(elapsed, dtype=np.float64),
        C_shape=np.asarray(C.shape, dtype=np.int64),
        residual_basis_shape=np.asarray(residual_basis.shape, dtype=np.int64),
        snapshot_percent=np.asarray(float(snapshot_percent), dtype=np.float64),
        random_seed=np.asarray(int(random_seed), dtype=np.int64),
        ecm_svd_tol=np.asarray(float(ecm_svd_tol), dtype=np.float64),
        ecm_tol=np.asarray(float(ecm_tol), dtype=np.float64),
        num_selected_total=np.asarray(plan["num_selected_total"], dtype=np.int64),
        num_selected_per_mu=np.asarray(plan["num_selected_per_mu"], dtype=np.int64),
    )
    _save_weights_plot(weights, plot_path)

    print(f"[ECSW] weights saved: {weights_path}")
    print(f"[ECSW] metadata saved: {metadata_path}")
    print(f"[ECSW] reduced mesh plot saved: {plot_path}")
    print(f"[ECSW] nonzero weights: {selected.size}")
    print(f"[ECSW] training residual: {ecsw_residual:.3e}")
    print(f"[ECSW] elapsed: {elapsed:.3e}s")

    return weights, {
        "elapsed_ecsw": elapsed,
        "ecsw_residual": ecsw_residual,
        "num_nonzero_weights": int(selected.size),
        "C_shape": C.shape,
        "residual_basis_shape": residual_basis.shape,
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
    results_dir=os.path.join("Results", "HPROM"),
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
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    mu = [float(mu1), float(mu2)]
    basis_full, sigma, u_ref, metadata, basis_path = _load_pod_data(pod_dir, U0.size)
    n_available = basis_full.shape[1]
    n_keep = n_available if num_modes is None else int(num_modes)
    if n_keep < 1 or n_keep > n_available:
        raise ValueError(f"Requested num_modes={n_keep}, available modes={n_available}.")
    basis = basis_full[:, :n_keep]

    weights_path = os.path.join(pod_dir, f"ecsw_weights_lspg_n{n_keep}.npy")
    ecsw_meta_path = os.path.join(pod_dir, f"ecsw_weights_lspg_n{n_keep}_metadata.npz")
    reduced_mesh_plot_path = os.path.join(results_dir, "hprom_reduced_mesh.png")

    if compute_ecsw is None:
        compute_ecsw = not os.path.exists(weights_path)

    if compute_ecsw:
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
        )
    else:
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"ECSW weights not found at {weights_path}. Run with compute_ecsw=True.")
        weights = np.asarray(np.load(weights_path, allow_pickle=False), dtype=np.float64)
        ecsw_info = {
            "elapsed_ecsw": None,
            "ecsw_residual": None,
            "num_nonzero_weights": int(np.sum(weights > 0.0)),
            "C_shape": None,
            "residual_basis_shape": None,
            "plan": None,
        }
        print(f"[ECSW] Loaded weights from: {weights_path}")

    hdm_path = param_to_snap_fn(mu, snap_folder=snap_folder)
    hdm_was_cached = os.path.exists(hdm_path)
    print(f"[HPROM] HDM snapshot file: {hdm_path}")
    if hdm_was_cached:
        print("[HPROM] HDM snapshots found. Loading before HPROM solve.")
    else:
        print("[HPROM] HDM snapshots not found. Computing HDM before HPROM solve.")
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

    hprom_path = os.path.join(results_dir, f"hprom_snaps_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.npy")
    np.save(hprom_path, hprom_snaps)
    fig_path = os.path.join(results_dir, f"hprom_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.png")
    plot_snaps(
        GRID_X,
        hdm_snaps,
        rom_snaps=hprom_snaps,
        steps=range(0, int(num_steps) + 1, max(1, int(num_steps) // 5)),
        out_path=fig_path,
        title=f"HDM/HPROM 1D Burgers, mu=({mu[0]:.2f}, {mu[1]:.3f})",
    )

    report_path = os.path.join(results_dir, f"hprom_summary_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.txt")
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
                    ("hdm_snapshot_file", hdm_path),
                    ("hdm_loaded_from_cache", bool(hdm_was_cached)),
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

    print(f"[HPROM] Relative error over all snapshots: {rel_err:.3e}")
    print(f"[HPROM] Final snapshot relative error: {final_rel_err:.3e}")
    print(f"[HPROM] Elapsed HPROM time: {elapsed_hprom:.3e}s")
    print(f"[HPROM] Summary saved: {report_path}")
    print(f"[HPROM] Plot saved: {fig_path}")
    return hprom_snaps, rel_err


if __name__ == "__main__":
    main()
