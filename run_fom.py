#!/usr/bin/env python3
"""Run one 1D Burgers HDM case and save a comparison-ready plot/summary."""

import os
import time
from datetime import datetime

import numpy as np

from burgers.config import DT, GRID_X, NUM_CELLS, NUM_STEPS, TIME_SCHEME, U0
from burgers.core import load_or_compute_snaps, plot_snaps


def main(mu1=4.56, mu2=0.019, dt=DT, num_steps=NUM_STEPS, snap_folder=None):
    results_dir = os.path.join("Results", "FOM")
    if snap_folder is None:
        snap_folder = os.path.join("Results", "param_snaps")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    mu = [float(mu1), float(mu2)]
    t0 = time.time()
    snaps = load_or_compute_snaps(mu, GRID_X, U0, dt, num_steps, snap_folder=snap_folder)
    elapsed = time.time() - t0

    fig_path = os.path.join(results_dir, f"hdm_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.png")
    plot_snaps(
        GRID_X,
        snaps,
        steps=range(0, int(num_steps) + 1, max(1, int(num_steps) // 5)),
        out_path=fig_path,
        title=f"HDM 1D Burgers, mu=({mu[0]:.2f}, {mu[1]:.3f})",
    )

    report_path = os.path.join(results_dir, f"fom_summary_mu1_{mu[0]:.2f}_mu2_{mu[1]:.3f}.txt")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: run_fom.py\n\n")
        file.write("[configuration]\n")
        file.write(f"mu1: {mu[0]:.8e}\n")
        file.write(f"mu2: {mu[1]:.8e}\n")
        file.write(f"dt: {float(dt):.8e}\n")
        file.write(f"num_steps: {int(num_steps)}\n")
        file.write(f"num_cells: {int(NUM_CELLS)}\n")
        file.write(f"time_scheme: {TIME_SCHEME}\n\n")
        file.write("[results]\n")
        file.write(f"elapsed_seconds: {elapsed:.8e}\n")
        file.write(f"snapshot_shape: {snaps.shape}\n")
        file.write(f"solution_min: {float(np.min(snaps)):.8e}\n")
        file.write(f"solution_max: {float(np.max(snaps)):.8e}\n\n")
        file.write("[outputs]\n")
        file.write(f"plot_png: {fig_path}\n")
        file.write(f"summary_txt: {report_path}\n")

    print(f"[FOM] Summary saved: {report_path}")
    print(f"[FOM] Plot saved: {fig_path}")
    return snaps


if __name__ == "__main__":
    main()
