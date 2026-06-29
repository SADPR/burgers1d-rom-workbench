"""1D ECSW/ECM utilities."""

import numpy as np
from scipy.optimize import nnls

from .empirical_cubature_method import EmpiricalCubatureMethod


def normalize_hyper_reduction_method(method):
    aliases = {
        "ecm": "ecm",
        "empirical_cubature": "ecm",
        "empirical-cubature": "ecm",
        "cubature": "ecm",
        "greedy": "ecm",
        "ecsw": "ecsw",
        "nnls": "ecsw",
    }
    key = str(method).strip().lower()
    if key not in aliases:
        raise ValueError(f"Unknown hyper-reduction method '{method}'. Use 'ecm' or 'ecsw'.")
    return aliases[key]


def hyper_reduction_label(method):
    return normalize_hyper_reduction_method(method).upper()


def generate_augmented_mesh_1d(num_cells, sample_inds):
    """Add immediate left stencil neighbors required by the 1D FV residual."""
    sample_inds = np.asarray(sample_inds, dtype=int).reshape(-1)
    augmented = set(int(i) for i in sample_inds)
    for i in sample_inds:
        if int(i) > 0:
            augmented.add(int(i) - 1)
    return np.asarray(sorted(i for i in augmented if 0 <= i < int(num_cells)), dtype=int)


def direct_left_singular_vectors(A, relative_tolerance=1e-8):
    """Return truncated left singular vectors of A by relative discarded energy."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {A.shape}.")
    if A.size == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)

    u, s, _ = np.linalg.svd(A, full_matrices=False)
    if s.size == 0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)

    total = float(np.sum(s**2))
    if total <= 0.0:
        return np.zeros((A.shape[0], 0), dtype=np.float64)

    rel_tol = float(relative_tolerance)
    residual = 1.0 - np.cumsum(s**2) / total
    if rel_tol <= 0.0:
        k = s.size
    else:
        ok = np.flatnonzero(residual <= rel_tol)
        k = int(ok[0] + 1) if ok.size else s.size
    return np.ascontiguousarray(u[:, :k], dtype=np.float64)


def select_hyper_reduction_weights(
    C,
    method="ecm",
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
    nnls_maxiter=None,
    weight_zero_tol=1e-12,
    ecsw_num_subdomains=1,
):
    """Select nonnegative cell weights by ECM or Joshua-style block ECSW/NNLS."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    if C.ndim != 2:
        raise ValueError(f"Expected a 2D training matrix, got shape {C.shape}.")
    if C.size == 0:
        raise ValueError("Cannot select hyper-reduction weights from an empty matrix.")

    method = normalize_hyper_reduction_method(method)
    b = C.sum(axis=1)
    denom = np.linalg.norm(b)

    residual_basis_shape = None
    if method == "ecm":
        residual_basis = direct_left_singular_vectors(C.T, relative_tolerance=ecm_svd_tol)
        residual_basis_shape = residual_basis.shape
        selector = EmpiricalCubatureMethod(ECM_tolerance=ecm_tol)
        selector.SetUp(residual_basis, constrain_sum_of_weights=True)
        selector.Run()

        selected = np.asarray(selector.z, dtype=int).reshape(-1)
        selected_weights = np.asarray(selector.w, dtype=np.float64).reshape(-1)
        weights = np.zeros(C.shape[1], dtype=np.float64)
        weights[selected] = selected_weights
    else:
        num_subdomains = max(1, int(ecsw_num_subdomains))
        weights = np.zeros(C.shape[1], dtype=np.float64)
        for cols in np.array_split(np.arange(C.shape[1], dtype=int), num_subdomains):
            if cols.size == 0:
                continue
            C_block = C[:, cols]
            b_block = C_block.sum(axis=1)
            block_scale = np.linalg.norm(b_block)
            if block_scale <= 0.0:
                continue
            block_weights, _ = nnls(
                np.ascontiguousarray(C_block / block_scale, dtype=np.float64),
                b_block / block_scale,
                maxiter=nnls_maxiter,
            )
            weights[cols] = np.asarray(block_weights, dtype=np.float64).reshape(-1)

        weights[weights < 0.0] = 0.0
        max_weight = float(np.max(weights)) if weights.size else 0.0
        if max_weight > 0.0 and float(weight_zero_tol) > 0.0:
            weights[weights <= float(weight_zero_tol) * max_weight] = 0.0
        selected = np.flatnonzero(weights > 0.0)
        selected_weights = weights[selected]

    residual = float(np.linalg.norm(C @ weights - b) / denom) if denom > 0.0 else np.nan
    return weights, {
        "method": method,
        "selected_cells": selected,
        "selected_weights": selected_weights,
        "num_nonzero_weights": int(selected.size),
        "training_residual": residual,
        "residual_basis_shape": residual_basis_shape,
        "ecm_svd_tol": float(ecm_svd_tol),
        "ecm_tol": float(ecm_tol),
        "nnls_maxiter": None if nnls_maxiter is None else int(nnls_maxiter),
        "weight_zero_tol": float(weight_zero_tol),
        "ecsw_num_subdomains": int(num_subdomains) if method == "ecsw" else int(ecsw_num_subdomains),
    }


def build_ecsw_snapshot_plan(num_steps, num_mu, percent=1.0, random_seed=42):
    """Stratified-in-time ECSW current/previous snapshot selection."""
    candidates = np.arange(1, int(num_steps) + 1, dtype=int)
    if candidates.size == 0:
        raise ValueError("num_steps must be positive for ECSW training.")

    n_per_mu = max(1, int(round(float(percent) / 100.0 * candidates.size)))
    n_per_mu = min(n_per_mu, candidates.size)

    rng = np.random.default_rng(int(random_seed))
    selected_by_mu = []
    for _ in range(int(num_mu)):
        edges = np.linspace(0, candidates.size, n_per_mu + 1, dtype=int)
        picks = []
        for i in range(n_per_mu):
            lo = int(edges[i])
            hi = int(edges[i + 1])
            if hi <= lo:
                picks.append(candidates[min(lo, candidates.size - 1)])
            else:
                picks.append(candidates[int(rng.integers(lo, hi))])
        selected_by_mu.append(np.asarray(sorted(set(picks)), dtype=int))

    return {
        "mode": "stratified_per_mu",
        "percent": float(percent),
        "num_candidates_per_mu": int(candidates.size),
        "num_candidates_total": int(candidates.size * int(num_mu)),
        "selected_now_cols_by_mu": selected_by_mu,
        "num_selected_per_mu": [int(x.size) for x in selected_by_mu],
        "num_selected_total": int(sum(x.size for x in selected_by_mu)),
        "random_seed": int(random_seed),
    }
