#!/usr/bin/env python3
"""Run 1D HPROM-ANN Case 2 with ECM/ECSW hyper-reduction."""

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
from burgers.core import get_snapshot_params, load_or_compute_snaps, param_to_snap_fn, plot_snaps
from burgers.ecsw_utils import (
    build_ecsw_snapshot_plan,
    hyper_reduction_label,
    normalize_hyper_reduction_method,
    select_hyper_reduction_weights,
)
from burgers.pod_ann_manifold import (
    compute_ecsw_training_matrix_1d_pod_ann_case2,
    inviscid_burgers_implicit1d_lspg_pod_ann_case2_ecsw,
)
from run_hprom import _save_weights_plot, _weights_file_has_positive_entries


DEFAULT_MODEL_PATH = os.path.join("POD-ANN", "models", "qtot_master_n143_case2_5x5.pt")
DEFAULT_RESULTS_DIR = os.path.join("Results", "HPROM-ANN-ECM", "Case2")


def _default_results_dir(hyper_reduction_method):
    return os.path.join("Results", f"HPROM-ANN-{hyper_reduction_label(hyper_reduction_method)}", "Case2")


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


def _load_ecsw_metadata(metadata_path, weights):
    info = {
        "elapsed_ecsw": None,
        "ecsw_residual": None,
        "training_residual": None,
        "num_nonzero_weights": int(np.sum(weights > 0.0)),
        "C_shape": None,
        "residual_basis_shape": None,
        "snapshot_percent": None,
        "random_seed": None,
        "ecm_svd_tol": None,
        "ecm_tol": None,
        "nnls_maxiter": None,
        "weight_zero_tol": None,
        "ecsw_num_subdomains": None,
        "training_source": None,
        "hyper_reduction_method": None,
    }
    if not os.path.exists(metadata_path):
        return info

    data = np.load(metadata_path, allow_pickle=False)
    scalar_fields = {
        "elapsed_seconds": "elapsed_ecsw",
        "ecsw_residual": "ecsw_residual",
        "training_residual": "training_residual",
        "snapshot_percent": "snapshot_percent",
        "random_seed": "random_seed",
        "ecm_svd_tol": "ecm_svd_tol",
        "ecm_tol": "ecm_tol",
        "nnls_maxiter": "nnls_maxiter",
        "weight_zero_tol": "weight_zero_tol",
        "ecsw_num_subdomains": "ecsw_num_subdomains",
    }
    for source_key, target_key in scalar_fields.items():
        if source_key in data:
            value = data[source_key].item()
            if target_key == "random_seed":
                value = int(value)
            elif target_key in ("nnls_maxiter", "ecsw_num_subdomains"):
                value = None if int(value) < 0 else int(value)
            elif value is not None:
                value = float(value)
            info[target_key] = value
    for key in ("C_shape", "residual_basis_shape"):
        if key in data:
            info[key] = tuple(int(x) for x in np.asarray(data[key]).reshape(-1))
    if "training_source" in data:
        info["training_source"] = str(np.asarray(data["training_source"]).item())
    if "hyper_reduction_method" in data:
        info["hyper_reduction_method"] = str(np.asarray(data["hyper_reduction_method"]).item())
    if info["training_residual"] is None:
        info["training_residual"] = info["ecsw_residual"]
    return info


def _case2_ecsw_metadata_is_current(
    metadata_path,
    n_primary,
    n_tot,
    hyper_reduction_method,
    ecsw_num_subdomains=1,
):
    if not os.path.exists(metadata_path):
        return False
    try:
        data = np.load(metadata_path, allow_pickle=False)
    except Exception:
        return False
    if "training_source" not in data:
        return False
    if str(np.asarray(data["training_source"]).item()) != "case2_projected_hdm_snapshots":
        return False
    if "hyper_reduction_method" not in data:
        return False
    if str(np.asarray(data["hyper_reduction_method"]).item()) != normalize_hyper_reduction_method(hyper_reduction_method):
        return False
    if "n_primary" in data and int(np.asarray(data["n_primary"]).item()) != int(n_primary):
        return False
    if "n_tot" in data and int(np.asarray(data["n_tot"]).item()) != int(n_tot):
        return False
    if normalize_hyper_reduction_method(hyper_reduction_method) == "ecsw":
        if "ecsw_num_subdomains" not in data:
            return False
        if int(np.asarray(data["ecsw_num_subdomains"]).item()) != max(1, int(ecsw_num_subdomains)):
            return False
    return True


def build_case2_ecsw_weights(
    model,
    device,
    model_path,
    n_tot,
    n_primary,
    basis_primary,
    basis_secondary,
    u_ref,
    weights_path,
    metadata_path,
    plot_path,
    snap_folder,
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
    """Build ECSW weights from HDM snapshots projected onto the Case 2 manifold."""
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
        f"[HPROM-ANN-{method_label}] Snapshot selection "
        f"{plan['num_selected_total']} / {plan['num_candidates_total']} candidate pairs "
        f"({snapshot_percent:.3g}%)."
    )
    print(f"[HPROM-ANN-{method_label}] Selected snapshots per mu: {plan['num_selected_per_mu']}")
    print(f"[HPROM-ANN-{method_label}] Training source: HDM snapshots projected onto the PROM-ANN Case 2 manifold")

    blocks = []
    t0 = time.time()
    for imu, mu in enumerate(mu_samples):
        now_cols = np.asarray(plan["selected_now_cols_by_mu"][imu], dtype=int)
        prev_cols = now_cols - 1
        if now_cols.size == 0:
            continue

        def secondary_coordinate_fn(t, mu_train=mu):
            q_tot = predict_qtot(model, mu_train, t, device=device)
            if q_tot.size != int(n_tot):
                raise ValueError(f"ANN returned {q_tot.size} coefficients, expected {n_tot}.")
            return q_tot[int(n_primary) : int(n_tot)]

        print(
            f"[HPROM-ANN-{method_label}] Loading/projecting training snapshots "
            f"for mu=({mu[0]:.3f}, {mu[1]:.4f}), pairs={now_cols.size}"
        )
        hdm_snaps = load_or_compute_snaps(
            mu,
            GRID_X,
            U0,
            dt=dt,
            num_steps=num_steps,
            snap_folder=snap_folder,
        )
        t_samples = float(dt) * now_cols.astype(np.float64)
        print(f"[HPROM-ANN-{method_label}] Building training block for mu=({mu[0]:.3f}, {mu[1]:.4f})")
        blocks.append(
            compute_ecsw_training_matrix_1d_pod_ann_case2(
                snaps=hdm_snaps[:, now_cols],
                prev_snaps=hdm_snaps[:, prev_cols],
                t_samples=t_samples,
                basis_primary=basis_primary,
                basis_secondary=basis_secondary,
                secondary_coordinate_fn=secondary_coordinate_fn,
                grid_x=GRID_X,
                dt=dt,
                mu=mu,
                u_ref=u_ref,
            )
        )

    if not blocks:
        raise RuntimeError("No HPROM-ANN hyper-reduction training blocks were generated.")

    C = np.vstack(blocks)
    print(f"[HPROM-ANN-{method_label}] Stacked training matrix C shape: {C.shape}")

    if hyper_reduction_method == "ecm":
        print(f"[HPROM-ANN-{method_label}] Compressing ECM equation space by SVD of C.T")
    else:
        print(f"[HPROM-ANN-{method_label}] Solving Joshua-style scaled NNLS on C")
        if max(1, int(ecsw_num_subdomains)) > 1:
            print(
                f"[HPROM-ANN-{method_label}] Diagnostic local block mode: "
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
        print(f"[HPROM-ANN-{method_label}] ECM residual basis shape: {residual_basis_shape}")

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
        training_source=np.asarray("case2_projected_hdm_snapshots"),
        n_tot=np.asarray(int(n_tot), dtype=np.int64),
        n_primary=np.asarray(int(n_primary), dtype=np.int64),
        n_secondary=np.asarray(int(n_tot) - int(n_primary), dtype=np.int64),
        model_path=np.asarray(os.path.abspath(model_path)),
        training_mu=np.asarray(mu_samples, dtype=np.float64),
    )
    _save_weights_plot(weights, plot_path)

    print(f"[HPROM-ANN-{method_label}] weights saved: {weights_path}")
    print(f"[HPROM-ANN-{method_label}] metadata saved: {metadata_path}")
    print(f"[HPROM-ANN-{method_label}] reduced mesh plot saved: {plot_path}")
    print(f"[HPROM-ANN-{method_label}] nonzero weights: {selected.size}")
    print(f"[HPROM-ANN-{method_label}] training residual: {training_residual:.3e}")
    print(f"[HPROM-ANN-{method_label}] elapsed: {elapsed:.3e}s")

    return weights, {
        "elapsed_ecsw": elapsed,
        "ecsw_residual": training_residual,
        "training_residual": training_residual,
        "num_nonzero_weights": int(selected.size),
        "C_shape": C.shape,
        "residual_basis_shape": residual_basis_shape,
        "snapshot_percent": float(snapshot_percent),
        "random_seed": int(random_seed),
        "ecm_svd_tol": float(ecm_svd_tol),
        "ecm_tol": float(ecm_tol),
        "nnls_maxiter": None if nnls_maxiter is None else int(nnls_maxiter),
        "weight_zero_tol": float(weight_zero_tol),
        "ecsw_num_subdomains": int(effective_ecsw_num_subdomains),
        "hyper_reduction_method": hyper_reduction_method,
        "training_source": "case2_projected_hdm_snapshots",
        "plan": plan,
    }


def main(
    mu1=4.56,
    mu2=0.019,
    pod_dir="POD",
    model_path=None,
    n_primary=10,
    dt=DT,
    num_steps=NUM_STEPS,
    snap_folder=None,
    results_dir=None,
    device="auto",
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
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH

    device = str(device).strip().lower()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[HPROM-ANN Case2] CUDA requested but unavailable; using CPU.")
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

    weights_path = os.path.join(pod_dir, f"hprom_ann_case2_{hyper_reduction_method}_weights_primary_n{n_primary}.npy")
    ecsw_meta_path = os.path.join(pod_dir, f"hprom_ann_case2_{hyper_reduction_method}_weights_primary_n{n_primary}_metadata.npz")
    reduced_mesh_plot_path = os.path.join(results_dir, f"case2_hprom_ann_{hyper_reduction_method}_reduced_mesh_n{n_primary}.png")
    ecsw_metadata_current = _case2_ecsw_metadata_is_current(
        ecsw_meta_path,
        n_primary,
        n_tot,
        hyper_reduction_method,
        ecsw_num_subdomains=ecsw_num_subdomains,
    )

    weights_valid = _weights_file_has_positive_entries(weights_path)
    if compute_hyper_reduction is None:
        compute_hyper_reduction = (not weights_valid) or (not ecsw_metadata_current)
        if os.path.exists(weights_path) and not weights_valid:
            print(f"[HPROM-ANN-{method_label} Case2] Existing weights have no positive entries; rebuilding.")
        elif os.path.exists(weights_path) and not ecsw_metadata_current:
            print(f"[HPROM-ANN-{method_label} Case2] Existing weights are stale or not Case2-trained; rebuilding.")
    elif compute_hyper_reduction and force_rebuild:
        print(f"[HPROM-ANN-{method_label} Case2] Force rebuild requested; rebuilding hyper-reduction weights.")
    elif compute_hyper_reduction is False and ((not weights_valid) or (not ecsw_metadata_current)):
        raise RuntimeError(
            f"Existing Case 2 {method_label} metadata is missing or stale. "
            "Rerun with --force-rebuild to build PROM-ANN-trained HPROM weights."
        )

    if compute_hyper_reduction:
        weights, ecsw_info = build_case2_ecsw_weights(
            model=model,
            device=device,
            model_path=model_path,
            n_tot=n_tot,
            n_primary=n_primary,
            basis_primary=basis_primary,
            basis_secondary=basis_secondary,
            u_ref=u_ref,
            weights_path=weights_path,
            metadata_path=ecsw_meta_path,
            plot_path=reduced_mesh_plot_path,
            snap_folder=snap_folder,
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
            raise FileNotFoundError(f"Case 2 {method_label} weights not found at {weights_path}.")
        weights = np.asarray(np.load(weights_path, allow_pickle=False), dtype=np.float64)
        ecsw_info = _load_ecsw_metadata(ecsw_meta_path, weights)
        print(f"[HPROM-ANN-{method_label} Case2] Loaded weights from: {weights_path}")

    def secondary_coordinate_fn(t):
        q_tot = predict_qtot(model, mu, t, device=device)
        if q_tot.size != n_tot:
            raise ValueError(f"ANN returned {q_tot.size} coefficients, expected {n_tot}.")
        return q_tot[n_primary:n_tot]

    hdm_path = param_to_snap_fn(mu, snap_folder=snap_folder)
    hdm_was_cached = os.path.exists(hdm_path)
    print(f"[HPROM-ANN-{method_label} Case2] HDM snapshot file: {hdm_path}")
    if hdm_was_cached:
        print(f"[HPROM-ANN-{method_label} Case2] HDM snapshots found. Loading before HPROM solve.")
    else:
        print(f"[HPROM-ANN-{method_label} Case2] HDM snapshots not found. Computing before HPROM solve.")
    t0 = time.time()
    hdm_snaps = load_or_compute_snaps(mu, GRID_X, U0, dt, num_steps, snap_folder=snap_folder)
    elapsed_hdm = time.time() - t0

    print(f"[HPROM-ANN-{method_label} Case2] checkpoint = {model_path}")
    print(f"[HPROM-ANN-{method_label} Case2] model output = q_tot, n_tot={n_tot}")
    print(f"[HPROM-ANN-{method_label} Case2] online primary modes n={n_primary}")
    print(f"[HPROM-ANN-{method_label} Case2] injected ANN secondary modes = {n_tot - n_primary}")
    print(f"[HPROM-ANN-{method_label} Case2] sampled cells = {int(np.sum(weights > 0.0))}")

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
    stem = f"case2_hprom_ann_{hyper_reduction_method}_qtot_trimmed_{tag}_n{n_primary}_ntot{n_tot}"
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
        title=f"HDM/HPROM-ANN-{method_label} Case 2, mu=({mu[0]:.2f}, {mu[1]:.3f})",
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
                    ("hyper_reduction_method", hyper_reduction_method),
                    ("force_rebuild", bool(force_rebuild)),
                    ("hdm_snapshot_file", hdm_path),
                    ("hdm_loaded_from_cache", bool(hdm_was_cached)),
                    ("device", device),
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
                    ("snapshot_percent", ecsw_info.get("snapshot_percent", ecsw_snapshot_percent)),
                    ("random_seed", ecsw_info.get("random_seed", ecsw_random_seed)),
                    ("ecm_svd_tol", ecsw_info.get("ecm_svd_tol", ecm_svd_tol)),
                    ("ecm_tol", ecsw_info.get("ecm_tol", ecm_tol)),
                    ("nnls_maxiter", ecsw_info.get("nnls_maxiter", nnls_maxiter)),
                    ("weight_zero_tol", ecsw_info.get("weight_zero_tol", weight_zero_tol)),
                    ("ecsw_num_subdomains", ecsw_info.get("ecsw_num_subdomains", ecsw_num_subdomains)),
                    ("C_shape", ecsw_info.get("C_shape")),
                    ("residual_basis_shape", ecsw_info.get("residual_basis_shape")),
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

    print(f"[HPROM-ANN-{method_label} Case2] Relative error over all snapshots: {rel_err:.3e}")
    print(f"[HPROM-ANN-{method_label} Case2] Final snapshot relative error: {final_rel_err:.3e}")
    print(f"[HPROM-ANN-{method_label} Case2] Elapsed HPROM time: {elapsed_hprom:.3e}s")
    print(f"[HPROM-ANN-{method_label} Case2] Summary saved: {report_path}")
    print(f"[HPROM-ANN-{method_label} Case2] Plot saved: {fig_path}")
    return hprom_snaps, rel_err


def _main_cli(argv=None):
    parser = argparse.ArgumentParser(description="Run HPROM-ANN Case 2 with ECM/ECSW hyper-reduction.")
    parser.add_argument("--mu1", type=float, default=4.56)
    parser.add_argument("--mu2", type=float, default=0.019)
    parser.add_argument("--pod-dir", default="POD")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--n-primary", type=int, default=10)
    parser.add_argument("--dt", type=float, default=DT)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--snap-folder", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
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
        max_its=args.max_its,
        relnorm_cutoff=args.relnorm_cutoff,
        min_delta=args.min_delta,
        linear_solver=args.linear_solver,
        normal_eq_reg=args.normal_eq_reg,
    )


if __name__ == "__main__":
    _main_cli()
