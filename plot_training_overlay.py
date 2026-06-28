#!/usr/bin/env python3
"""Plot overlays of the 9 training HDM solutions before POD construction."""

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
from burgers.core import get_snapshot_params, load_or_compute_snaps, param_to_snap_fn


def main(
    times=(0.0, 5.0, 10.0, 15.0, 20.0, 25.0),
    snap_folder=os.path.join("Results", "param_snaps"),
    out_file=os.path.join("Results", "FOMTraining", "training_overlay_times_0_5_10_15_20_25.png"),
    report_file=os.path.join("Results", "FOMTraining", "training_overlay_summary.txt"),
    dt=DT,
    num_steps=NUM_STEPS,
):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    os.makedirs(snap_folder, exist_ok=True)

    step_ids = [int(round(float(t) / float(dt))) for t in times]
    invalid = [(t, k) for t, k in zip(times, step_ids) if k < 0 or k > int(num_steps)]
    if invalid:
        raise ValueError(f"Requested times outside simulated range: {invalid}")

    x = 0.5 * (GRID_X[1:] + GRID_X[:-1])
    mu_list = get_snapshot_params()

    print("\n====================================================")
    print("          1D TRAINING SOLUTION OVERLAY")
    print("====================================================")
    print(f"[OVERLAY] parameters: {len(mu_list)}")
    print(f"[OVERLAY] times: {tuple(float(t) for t in times)}")
    print(f"[OVERLAY] snapshot indices: {tuple(step_ids)}")

    t0 = time.time()
    snapshots = []
    loaded_or_computed = []
    for mu in mu_list:
        snap_path = param_to_snap_fn(mu, snap_folder=snap_folder)
        was_cached = os.path.exists(snap_path)
        snaps = load_or_compute_snaps(
            mu,
            GRID_X,
            U0,
            dt,
            num_steps,
            snap_folder=snap_folder,
            verbose=False,
        )
        snapshots.append(snaps)
        loaded_or_computed.append("cache" if was_cached else "computed")
        print(
            f"[OVERLAY] mu=({mu[0]:.3f}, {mu[1]:.4f}) | "
            f"{loaded_or_computed[-1]} | shape={snaps.shape}"
        )

    elapsed = time.time() - t0

    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    axes = axes.ravel()

    global_min = min(float(np.min(snaps[:, step_ids])) for snaps in snapshots)
    global_max = max(float(np.max(snaps[:, step_ids])) for snaps in snapshots)
    pad = 0.04 * (global_max - global_min if global_max > global_min else 1.0)

    for ax, t, step in zip(axes, times, step_ids):
        for i, (mu, snaps) in enumerate(zip(mu_list, snapshots)):
            ax.plot(
                x,
                snaps[:, step],
                color=colors[i % len(colors)],
                linewidth=1.5,
                alpha=0.9,
                label=fr"$\mu_1={mu[0]:.3f},\ \mu_2={mu[1]:.4f}$",
            )
        ax.set_title(f"t = {float(t):.1f}")
        ax.grid(True, alpha=0.25)
        ax.set_ylim(global_min - pad, global_max + pad)

    for ax in axes[3:]:
        ax.set_xlabel("x")
    for ax in axes[::3]:
        ax.set_ylabel("u")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("1D Burgers HDM training solutions: 9-parameter overlay", y=0.98)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.95))
    fig.savefig(out_file, dpi=220)
    plt.close(fig)

    with open(report_file, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: plot_training_overlay.py\n\n")
        file.write("[configuration]\n")
        file.write(f"dt: {float(dt):.8e}\n")
        file.write(f"num_steps: {int(num_steps)}\n")
        file.write(f"num_cells: {int(NUM_CELLS)}\n")
        file.write(f"time_scheme: {TIME_SCHEME}\n")
        file.write(f"times: {tuple(float(t) for t in times)}\n")
        file.write(f"snapshot_indices: {tuple(int(k) for k in step_ids)}\n")
        file.write(f"snap_folder: {snap_folder}\n\n")
        file.write("[parameters]\n")
        for mu, status in zip(mu_list, loaded_or_computed):
            file.write(f"mu1_{mu[0]:.3f}_mu2_{mu[1]:.4f}: {status}\n")
        file.write("\n[results]\n")
        file.write(f"elapsed_seconds: {elapsed:.8e}\n")
        file.write(f"plotted_solution_min: {global_min:.8e}\n")
        file.write(f"plotted_solution_max: {global_max:.8e}\n\n")
        file.write("[outputs]\n")
        file.write(f"overlay_png: {out_file}\n")
        file.write(f"summary_txt: {report_file}\n")

    print(f"[OVERLAY] Saved overlay PNG: {out_file}")
    print(f"[OVERLAY] Saved summary: {report_file}")
    return out_file


if __name__ == "__main__":
    main()
