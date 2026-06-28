#!/usr/bin/env python3
"""Run global affine POD-LSPG PROM for one 1D Burgers parameter point."""

import os
import time
from datetime import datetime

import numpy as np

from burgers.config import DT, GRID_X, NUM_CELLS, NUM_STEPS, TIME_SCHEME, U0
from burgers.core import load_or_compute_snaps, param_to_snap_fn, plot_snaps
from burgers.linear_manifold import inviscid_burgers_implicit1d_lspg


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


def main(
    mu1=4.56,
    mu2=0.019,
    pod_dir="POD",
    num_modes=None,
    dt=DT,
    num_steps=NUM_STEPS,
    snap_folder=None,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
    results_dir=os.path.join("Results", "PROM"),
):
    if snap_folder is None:
        snap_folder = os.path.join("Results", "param_snaps")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    mu = [float(mu1), float(mu2)]
    basis_full, sigma, u_ref, metadata, basis_path = _load_pod_data(pod_dir, U0.size)

    hdm_path = param_to_snap_fn(mu, snap_folder=snap_folder)
    hdm_was_cached = os.path.exists(hdm_path)
    print(f"[PROM] HDM snapshot file: {hdm_path}")
    if hdm_was_cached:
        print("[PROM] HDM snapshots found. Loading before PROM solve.")
    else:
        print("[PROM] HDM snapshots not found. Computing HDM before PROM solve.")

    t0 = time.time()
    hdm_snaps = load_or_compute_snaps(mu, GRID_X, U0, dt, num_steps, snap_folder=snap_folder)
    elapsed_hdm = time.time() - t0
    print(
        f"[PROM] HDM {'loaded' if hdm_was_cached else 'computed'} before PROM | "
        f"shape={hdm_snaps.shape} | time={elapsed_hdm:.3e}s"
    )

    n_available = basis_full.shape[1]
    if num_modes is None:
        n_keep = n_available
    else:
        n_keep = int(num_modes)
        if n_keep < 1 or n_keep > n_available:
            raise ValueError(f"Requested num_modes={n_keep}, available modes={n_available}.")
    basis = basis_full[:, :n_keep]

    energy_captured = None
    energy_lost = None
    if sigma.size > 0 and n_keep <= sigma.size:
        sigma_sq = sigma**2
        total_energy = float(np.sum(sigma_sq))
        if total_energy > 0.0:
            energy_captured = float(np.sum(sigma_sq[:n_keep]) / total_energy)
            energy_lost = 1.0 - energy_captured

    print(f"[PROM] Loaded POD basis from: {basis_path}")
    print(f"[PROM] Basis size used: {n_keep}")
    print(f"[PROM] Reduced linear solver: {linear_solver}")
    if energy_captured is not None:
        print(f"[PROM] Estimated captured energy: {energy_captured:.8f}")
        print(f"[PROM] Estimated discarded energy: {energy_lost:.8e}")

    t0 = time.time()
    rom_snaps, rom_times = inviscid_burgers_implicit1d_lspg(
        grid_x=GRID_X,
        u0=U0,
        dt=dt,
        num_steps=num_steps,
        mu=mu,
        basis=basis,
        u_ref=u_ref,
        max_its=max_its,
        relnorm_cutoff=relnorm_cutoff,
        min_delta=min_delta,
        linear_solver=linear_solver,
        normal_eq_reg=normal_eq_reg,
    )
    elapsed_rom = time.time() - t0
    num_its, jac_time, res_time, ls_time = rom_times

    denom = np.linalg.norm(hdm_snaps)
    rel_err = np.linalg.norm(hdm_snaps - rom_snaps) / (denom if denom > 0.0 else 1.0)
    final_rel_err = np.linalg.norm(hdm_snaps[:, -1] - rom_snaps[:, -1]) / (
        np.linalg.norm(hdm_snaps[:, -1]) or 1.0
    )

    rom_path = os.path.join(results_dir, f"prom_snaps_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.npy")
    np.save(rom_path, rom_snaps)

    fig_path = os.path.join(results_dir, f"prom_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.png")
    plot_snaps(
        GRID_X,
        hdm_snaps,
        rom_snaps=rom_snaps,
        steps=range(0, int(num_steps) + 1, max(1, int(num_steps) // 5)),
        out_path=fig_path,
        title=f"HDM/PROM 1D Burgers, mu=({mu[0]:.2f}, {mu[1]:.3f})",
    )

    report_path = os.path.join(results_dir, f"prom_summary_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: run_prom.py\n\n")
        file.write("[configuration]\n")
        file.write(f"mu1: {mu[0]:.8e}\n")
        file.write(f"mu2: {mu[1]:.8e}\n")
        file.write(f"dt: {float(dt):.8e}\n")
        file.write(f"num_steps: {int(num_steps)}\n")
        file.write(f"num_cells: {int(NUM_CELLS)}\n")
        file.write(f"time_scheme: {TIME_SCHEME}\n")
        file.write(f"num_modes: {int(n_keep)}\n")
        file.write(f"linear_solver: {linear_solver}\n")
        file.write(f"relnorm_cutoff: {float(relnorm_cutoff):.8e}\n")
        file.write(f"min_delta: {float(min_delta):.8e}\n")
        file.write(f"normal_eq_reg: {float(normal_eq_reg):.8e}\n")
        file.write(f"hdm_snapshot_file: {hdm_path}\n")
        file.write(f"hdm_loaded_from_cache: {bool(hdm_was_cached)}\n")
        for key, value in metadata.items():
            if np.asarray(value).shape == ():
                file.write(f"pod_metadata_{key}: {value}\n")
        file.write("\n[results]\n")
        file.write(f"relative_error_all_snapshots: {rel_err:.8e}\n")
        file.write(f"relative_error_final_snapshot: {final_rel_err:.8e}\n")
        file.write(f"elapsed_prom_seconds: {elapsed_rom:.8e}\n")
        file.write(f"elapsed_hdm_before_prom_seconds: {elapsed_hdm:.8e}\n")
        file.write(f"gauss_newton_iterations: {int(num_its)}\n")
        file.write(f"jacobian_time_seconds: {jac_time:.8e}\n")
        file.write(f"residual_time_seconds: {res_time:.8e}\n")
        file.write(f"least_squares_time_seconds: {ls_time:.8e}\n")
        if energy_captured is not None:
            file.write(f"energy_captured_used_modes: {energy_captured:.8e}\n")
            file.write(f"energy_lost_used_modes: {energy_lost:.8e}\n")
        file.write("\n[outputs]\n")
        file.write(f"rom_snapshots_npy: {rom_path}\n")
        file.write(f"plot_png: {fig_path}\n")
        file.write(f"summary_txt: {report_path}\n")

    print(f"[PROM] Relative error over all snapshots: {rel_err:.3e}")
    print(f"[PROM] Final snapshot relative error: {final_rel_err:.3e}")
    print(f"[PROM] Summary saved: {report_path}")
    print(f"[PROM] Plot saved: {fig_path}")
    return rom_snaps, rel_err


if __name__ == "__main__":
    main()
