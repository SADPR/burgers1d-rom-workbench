"""1D ECSW/ECM utilities."""

import numpy as np

from .empirical_cubature_method import EmpiricalCubatureMethod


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

