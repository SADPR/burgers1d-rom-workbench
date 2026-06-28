"""POD-ANN manifold ROMs for the 1D Burgers problem."""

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
from .linear_manifold import _prepare_reference, _project_reduced_coords


def inviscid_burgers_implicit1d_lspg_pod_ann_case2(
    grid_x,
    u0,
    dt,
    num_steps,
    mu,
    basis_primary,
    basis_secondary,
    secondary_coordinate_fn,
    u_ref=None,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
    return_red_coords=False,
):
    """
    Case-2 POD-ANN closure with primary coordinates solved by LSPG.

    The manifold is

        u(q_p, t; mu) = u_ref + V_p q_p + V_s q_s^ANN(mu, t),

    and the online Jacobian is taken with respect to q_p only, so
    du/dq_p = V_p.
    """
    u0 = np.asarray(u0, dtype=np.float64).reshape(-1)
    basis_primary = np.asarray(basis_primary, dtype=np.float64)
    basis_secondary = np.asarray(basis_secondary, dtype=np.float64)
    u_ref = _prepare_reference(u_ref, u0.size)

    if basis_primary.ndim != 2 or basis_secondary.ndim != 2:
        raise ValueError("basis_primary and basis_secondary must be 2D arrays.")
    if basis_primary.shape[0] != u0.size or basis_secondary.shape[0] != u0.size:
        raise ValueError(
            "Basis/state mismatch: "
            f"primary={basis_primary.shape}, secondary={basis_secondary.shape}, state={u0.size}."
        )

    n_primary = int(basis_primary.shape[1])
    n_secondary = int(basis_secondary.shape[1])
    if n_primary < 1:
        raise ValueError("basis_primary must contain at least one mode.")
    if n_secondary < 1:
        raise ValueError("basis_secondary must contain at least one mode.")

    def secondary_at(t):
        qs = np.asarray(secondary_coordinate_fn(float(t)), dtype=np.float64).reshape(-1)
        if qs.size != n_secondary:
            raise ValueError(f"ANN secondary coordinate size {qs.size}, expected {n_secondary}.")
        return qs

    Dxec, Eye = get_ops(grid_x)

    snaps = np.zeros((u0.size, int(num_steps) + 1), dtype=np.float64)
    primary_coords = np.zeros((n_primary, int(num_steps) + 1), dtype=np.float64)
    secondary_coords = np.zeros((n_secondary, int(num_steps) + 1), dtype=np.float64)

    qs0 = secondary_at(0.0)
    y0 = _project_reduced_coords(
        basis_primary,
        u0 - u_ref - basis_secondary @ qs0,
    )
    u_init = u_ref + basis_primary @ y0 + basis_secondary @ qs0

    snaps[:, 0] = u_init
    primary_coords[:, 0] = y0
    secondary_coords[:, 0] = qs0

    up = u_init.copy()
    yp = y0.copy()

    num_its = 0
    jac_time = 0.0
    res_time = 0.0
    ls_time = 0.0

    print(
        "Running 1D POD-ANN Case 2 LSPG ROM "
        f"with n_primary={n_primary}, n_secondary={n_secondary} "
        f"for mu1={mu[0]}, mu2={mu[1]}"
    )

    for istep in range(int(num_steps)):
        step_id = istep + 1
        t_now = float(step_id) * float(dt)
        qs_now = secondary_at(t_now)
        u_ref_step = u_ref + basis_secondary @ qs_now

        print(f"  POD-ANN Case2 timestep {step_id}/{num_steps}")

        def res(u):
            return inviscid_burgers_res1d(u, grid_x, dt, up, mu, Dxec)

        def jac(u):
            return inviscid_burgers_exact_jac1d(u, dt, Dxec, Eye)

        y, resnorms, times = gauss_newton_lspg(
            func=res,
            jac=jac,
            basis=basis_primary,
            y0=yp,
            max_its=max_its,
            relnorm_cutoff=relnorm_cutoff,
            min_delta=min_delta,
            u_ref=u_ref_step,
            linear_solver=linear_solver,
            normal_eq_reg=normal_eq_reg,
        )

        jac_t, res_t, ls_t = times
        num_its += len(resnorms)
        jac_time += jac_t
        res_time += res_t
        ls_time += ls_t

        u = u_ref_step + basis_primary @ y
        primary_coords[:, step_id] = y
        secondary_coords[:, step_id] = qs_now
        snaps[:, step_id] = u

        up = u.copy()
        yp = y.copy()

    timings = (num_its, jac_time, res_time, ls_time)
    if return_red_coords:
        q_tot = np.vstack([primary_coords, secondary_coords])
        return snaps, timings, primary_coords, q_tot
    return snaps, timings


def compute_ecsw_training_matrix_1d_pod_ann_case2(
    snaps,
    prev_snaps,
    t_samples,
    basis_primary,
    basis_secondary,
    secondary_coordinate_fn,
    grid_x,
    dt,
    mu,
    u_ref=None,
):
    """
    ECSW training matrix for the 1D POD-ANN Case 2 manifold.

    For each selected HDM training snapshot, project the current state onto

        u(y,t;mu) = u_ref + V_p y + V_s q_s^ANN(mu,t),

    then build the LSPG cell contributions using du/dy = V_p.
    """
    snaps = np.asarray(snaps, dtype=np.float64)
    prev_snaps = np.asarray(prev_snaps, dtype=np.float64)
    t_samples = np.asarray(t_samples, dtype=np.float64).reshape(-1)
    basis_primary = np.asarray(basis_primary, dtype=np.float64)
    basis_secondary = np.asarray(basis_secondary, dtype=np.float64)

    if snaps.ndim != 2:
        raise ValueError(f"snaps must be 2D, got shape {snaps.shape}.")
    if prev_snaps.shape != snaps.shape:
        raise ValueError(f"prev_snaps shape {prev_snaps.shape} must match snaps shape {snaps.shape}.")
    if t_samples.size != snaps.shape[1]:
        raise ValueError(f"t_samples length {t_samples.size} must match snapshots {snaps.shape[1]}.")
    if basis_primary.shape[0] != snaps.shape[0] or basis_secondary.shape[0] != snaps.shape[0]:
        raise ValueError(
            "Basis/state mismatch: "
            f"snaps={snaps.shape}, primary={basis_primary.shape}, secondary={basis_secondary.shape}."
        )

    n_cells, n_snaps = snaps.shape
    n_primary = int(basis_primary.shape[1])
    n_secondary = int(basis_secondary.shape[1])
    u_ref = _prepare_reference(u_ref, n_cells)

    C = np.zeros((n_primary * n_snaps, n_cells), dtype=np.float64)
    Dxec, Eye = get_ops(grid_x)

    for isnap in range(n_snaps):
        snap = snaps[:, isnap]
        snap_prev = prev_snaps[:, isnap]
        t_now = float(t_samples[isnap])
        qs = np.asarray(secondary_coordinate_fn(t_now), dtype=np.float64).reshape(-1)
        if qs.size != n_secondary:
            raise ValueError(f"ANN secondary coordinate size {qs.size}, expected {n_secondary}.")

        offset = u_ref + basis_secondary @ qs
        q_primary, *_ = np.linalg.lstsq(basis_primary, snap - offset, rcond=None)
        u_case2 = offset + basis_primary @ q_primary

        ires = inviscid_burgers_res1d(u_case2, grid_x, dt, snap_prev, mu, Dxec)
        Ji = inviscid_burgers_exact_jac1d(u_case2, dt, Dxec, Eye)
        Wi = Ji @ basis_primary

        row0 = isnap * n_primary
        row1 = row0 + n_primary
        C[row0:row1, :] = (ires[:, None] * Wi).T

    return C


def inviscid_burgers_implicit1d_lspg_pod_ann_case2_ecsw(
    grid_x,
    u0,
    dt,
    num_steps,
    mu,
    basis_primary,
    basis_secondary,
    secondary_coordinate_fn,
    weights,
    u_ref=None,
    max_its=20,
    relnorm_cutoff=1e-5,
    min_delta=1e-2,
    linear_solver="normal_eq",
    normal_eq_reg=1e-12,
    return_red_coords=False,
):
    """
    ECSW hyper-reduced Case-2 POD-ANN LSPG solve.

    The online unknown is still the primary coordinate q_p only. ECSW samples
    the residual cells and uses the augmented 1D stencil to evaluate the local
    residual and Jacobian.
    """
    u0 = np.asarray(u0, dtype=np.float64).reshape(-1)
    basis_primary = np.asarray(basis_primary, dtype=np.float64)
    basis_secondary = np.asarray(basis_secondary, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    u_ref = _prepare_reference(u_ref, u0.size)

    if basis_primary.ndim != 2 or basis_secondary.ndim != 2:
        raise ValueError("basis_primary and basis_secondary must be 2D arrays.")
    if basis_primary.shape[0] != u0.size or basis_secondary.shape[0] != u0.size:
        raise ValueError(
            "Basis/state mismatch: "
            f"primary={basis_primary.shape}, secondary={basis_secondary.shape}, state={u0.size}."
        )
    if weights.size != u0.size:
        raise ValueError(f"weights has size {weights.size}, expected {u0.size}.")

    sample_inds = np.flatnonzero(weights > 0.0)
    if sample_inds.size == 0:
        raise ValueError("ECSW weights contain no positive entries.")
    sample_weights = weights[sample_inds]
    augmented_inds = generate_augmented_mesh_1d(u0.size, sample_inds)

    basis_primary_aug = basis_primary[augmented_inds, :]
    basis_secondary_aug = basis_secondary[augmented_inds, :]
    u_ref_aug = u_ref[augmented_inds]

    n_primary = int(basis_primary.shape[1])
    n_secondary = int(basis_secondary.shape[1])
    if n_primary < 1:
        raise ValueError("basis_primary must contain at least one mode.")
    if n_secondary < 1:
        raise ValueError("basis_secondary must contain at least one mode.")

    def secondary_at(t):
        qs = np.asarray(secondary_coordinate_fn(float(t)), dtype=np.float64).reshape(-1)
        if qs.size != n_secondary:
            raise ValueError(f"ANN secondary coordinate size {qs.size}, expected {n_secondary}.")
        return qs

    snaps = np.zeros((u0.size, int(num_steps) + 1), dtype=np.float64)
    primary_coords = np.zeros((n_primary, int(num_steps) + 1), dtype=np.float64)
    secondary_coords = np.zeros((n_secondary, int(num_steps) + 1), dtype=np.float64)

    qs0 = secondary_at(0.0)
    y0 = _project_reduced_coords(
        basis_primary,
        u0 - u_ref - basis_secondary @ qs0,
    )
    u_init = u_ref + basis_primary @ y0 + basis_secondary @ qs0
    u_aug = u_ref_aug + basis_primary_aug @ y0 + basis_secondary_aug @ qs0

    snaps[:, 0] = u_init
    primary_coords[:, 0] = y0
    secondary_coords[:, 0] = qs0

    up_aug = u_aug.copy()
    yp = y0.copy()

    num_its = 0
    jac_time = 0.0
    res_time = 0.0
    ls_time = 0.0

    print(
        "Running 1D POD-ANN Case 2 ECSW-LSPG HPROM "
        f"with n_primary={n_primary}, n_secondary={n_secondary}, "
        f"{sample_inds.size} sampled cells ({augmented_inds.size} augmented cells) "
        f"for mu1={mu[0]}, mu2={mu[1]}"
    )

    for istep in range(int(num_steps)):
        step_id = istep + 1
        t_now = float(step_id) * float(dt)
        qs_now = secondary_at(t_now)
        u_ref_step = u_ref + basis_secondary @ qs_now
        u_ref_step_aug = u_ref_aug + basis_secondary_aug @ qs_now

        print(f"  POD-ANN Case2 HPROM timestep {step_id}/{num_steps}")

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
            basis=basis_primary_aug,
            y0=yp,
            sample_weights=sample_weights,
            max_its=max_its,
            relnorm_cutoff=relnorm_cutoff,
            min_delta=min_delta,
            u_ref=u_ref_step_aug,
            linear_solver=linear_solver,
            normal_eq_reg=normal_eq_reg,
        )

        jac_t, res_t, ls_t = times
        num_its += len(resnorms)
        jac_time += jac_t
        res_time += res_t
        ls_time += ls_t

        u = u_ref_step + basis_primary @ y
        u_aug = u_ref_step_aug + basis_primary_aug @ y

        primary_coords[:, step_id] = y
        secondary_coords[:, step_id] = qs_now
        snaps[:, step_id] = u

        up_aug = u_aug.copy()
        yp = y.copy()

    timings = (num_its, jac_time, res_time, ls_time)
    if return_red_coords:
        q_tot = np.vstack([primary_coords, secondary_coords])
        return snaps, timings, primary_coords, q_tot
    return snaps, timings
