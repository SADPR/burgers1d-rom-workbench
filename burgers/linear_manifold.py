"""Global affine linear manifold ROMs for the 1D Burgers problem."""

import numpy as np

from .core import (
    get_ops,
    inviscid_burgers_exact_jac1d,
    inviscid_burgers_exact_jac1d_ecsw,
    inviscid_burgers_res1d,
    inviscid_burgers_res1d_ecsw,
)
from .ecsw_utils import generate_augmented_mesh_1d
from .gauss_newton import gauss_newton_lspg, gauss_newton_lspg_weighted


def _prepare_reference(u_ref, size):
    if u_ref is None:
        return np.zeros(size, dtype=np.float64)
    u_ref = np.asarray(u_ref, dtype=np.float64).reshape(-1)
    if u_ref.size != size:
        raise ValueError(f"u_ref has size {u_ref.size}, expected {size}")
    return u_ref


def _project_reduced_coords(basis, state_offset):
    y, *_ = np.linalg.lstsq(
        np.asarray(basis, dtype=np.float64),
        np.asarray(state_offset, dtype=np.float64).reshape(-1),
        rcond=None,
    )
    return y


def inviscid_burgers_implicit1d_lspg(
    grid_x,
    u0,
    dt,
    num_steps,
    mu,
    basis,
    u_ref=None,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="lstsq",
    normal_eq_reg=1e-12,
    return_red_coords=False,
):
    u0 = np.asarray(u0, dtype=np.float64).reshape(-1)
    basis = np.asarray(basis, dtype=np.float64)
    u_ref = _prepare_reference(u_ref, u0.size)

    Dxec, Eye = get_ops(grid_x)
    nred = basis.shape[1]

    snaps = np.zeros((u0.size, int(num_steps) + 1), dtype=np.float64)
    red_coords = np.zeros((nred, int(num_steps) + 1), dtype=np.float64)

    y0 = _project_reduced_coords(basis, u0 - u_ref)
    u_init = u_ref + basis @ y0
    snaps[:, 0] = u_init
    red_coords[:, 0] = y0

    up = u_init.copy()
    yp = y0.copy()

    num_its = 0
    jac_time = 0.0
    res_time = 0.0
    ls_time = 0.0

    print(f"Running global affine 1D LSPG ROM of size {nred} for mu1={mu[0]}, mu2={mu[1]}")

    for istep in range(int(num_steps)):
        print(f"  PROM timestep {istep + 1}/{num_steps}")

        def res(u):
            return inviscid_burgers_res1d(u, grid_x, dt, up, mu, Dxec)

        def jac(u):
            return inviscid_burgers_exact_jac1d(u, dt, Dxec, Eye)

        y, resnorms, times = gauss_newton_lspg(
            func=res,
            jac=jac,
            basis=basis,
            y0=yp,
            max_its=max_its,
            relnorm_cutoff=relnorm_cutoff,
            min_delta=min_delta,
            u_ref=u_ref,
            linear_solver=linear_solver,
            normal_eq_reg=normal_eq_reg,
        )

        jac_t, res_t, ls_t = times
        num_its += len(resnorms)
        jac_time += jac_t
        res_time += res_t
        ls_time += ls_t

        u = u_ref + basis @ y
        red_coords[:, istep + 1] = y
        snaps[:, istep + 1] = u

        up = u.copy()
        yp = y.copy()

    timings = (num_its, jac_time, res_time, ls_time)
    if return_red_coords:
        return snaps, timings, red_coords
    return snaps, timings


def compute_ecsw_training_matrix_1d(
    snaps,
    prev_snaps,
    basis,
    grid_x,
    dt,
    mu,
):
    """ECSW training matrix for global affine 1D LSPG."""
    snaps = np.asarray(snaps, dtype=np.float64)
    prev_snaps = np.asarray(prev_snaps, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if snaps.shape != prev_snaps.shape:
        raise ValueError(f"snaps and prev_snaps shape mismatch: {snaps.shape} vs {prev_snaps.shape}")
    if snaps.shape[0] != basis.shape[0]:
        raise ValueError(f"state/basis row mismatch: {snaps.shape[0]} vs {basis.shape[0]}")

    n_cells, n_snaps = snaps.shape
    n_red = basis.shape[1]
    C = np.zeros((n_red * n_snaps, n_cells), dtype=np.float64)
    Dxec, Eye = get_ops(grid_x)

    for isnap in range(n_snaps):
        u = snaps[:, isnap]
        up = prev_snaps[:, isnap]
        ires = inviscid_burgers_res1d(u, grid_x, dt, up, mu, Dxec)
        Ji = inviscid_burgers_exact_jac1d(u, dt, Dxec, Eye)
        Wi = Ji @ basis

        row0 = isnap * n_red
        row1 = row0 + n_red
        C[row0:row1, :] = (ires[:, None] * Wi).T

    return C


def inviscid_burgers_implicit1d_lspg_ecsw(
    grid_x,
    u0,
    dt,
    num_steps,
    mu,
    basis,
    weights,
    u_ref=None,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
    return_red_coords=False,
):
    """Global affine ECSW-LSPG ROM for the 1D Burgers equation."""
    u0 = np.asarray(u0, dtype=np.float64).reshape(-1)
    basis = np.asarray(basis, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    u_ref = _prepare_reference(u_ref, u0.size)

    if weights.size != u0.size:
        raise ValueError(f"weights has size {weights.size}, expected {u0.size}.")
    sample_inds = np.flatnonzero(weights > 0.0)
    if sample_inds.size == 0:
        raise ValueError("ECSW weights contain no positive entries.")
    sample_weights = weights[sample_inds]
    augmented_inds = generate_augmented_mesh_1d(u0.size, sample_inds)

    basis_aug = basis[augmented_inds, :]
    u_ref_aug = u_ref[augmented_inds]
    nred = basis.shape[1]
    snaps = np.zeros((u0.size, int(num_steps) + 1), dtype=np.float64)
    red_coords = np.zeros((nred, int(num_steps) + 1), dtype=np.float64)

    y0 = _project_reduced_coords(basis, u0 - u_ref)
    u_init = u_ref + basis @ y0
    u_aug = u_ref_aug + basis_aug @ y0

    snaps[:, 0] = u_init
    red_coords[:, 0] = y0

    up_aug = u_aug.copy()
    yp = y0.copy()

    num_its = 0
    jac_time = 0.0
    res_time = 0.0
    ls_time = 0.0

    print(
        f"Running global affine 1D ECSW-LSPG ROM of size {nred} for "
        f"mu1={mu[0]}, mu2={mu[1]} with {sample_inds.size} sampled cells "
        f"({augmented_inds.size} augmented cells)"
    )

    for istep in range(int(num_steps)):
        print(f"  HPROM timestep {istep + 1}/{num_steps}")

        def res(u_local):
            return inviscid_burgers_res1d_ecsw(
                u_local,
                grid_x,
                dt,
                up_aug,
                mu,
                sample_inds,
                augmented_inds,
            )

        def jac(u_local):
            return inviscid_burgers_exact_jac1d_ecsw(
                u_local,
                dt,
                grid_x,
                sample_inds,
                augmented_inds,
            )

        y, resnorms, times = gauss_newton_lspg_weighted(
            func=res,
            jac=jac,
            basis=basis_aug,
            y0=yp,
            sample_weights=sample_weights,
            max_its=max_its,
            relnorm_cutoff=relnorm_cutoff,
            min_delta=min_delta,
            u_ref=u_ref_aug,
            linear_solver=linear_solver,
            normal_eq_reg=normal_eq_reg,
        )

        jac_t, res_t, ls_t = times
        num_its += len(resnorms)
        jac_time += jac_t
        res_time += res_t
        ls_time += ls_t

        u = u_ref + basis @ y
        u_aug = u_ref_aug + basis_aug @ y

        red_coords[:, istep + 1] = y
        snaps[:, istep + 1] = u

        up_aug = u_aug.copy()
        yp = y.copy()

    timings = (num_its, jac_time, res_time, ls_time)
    if return_red_coords:
        return snaps, timings, red_coords
    return snaps, timings
