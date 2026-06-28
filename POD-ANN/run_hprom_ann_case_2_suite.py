#!/usr/bin/env python3
"""Run the standard 1D HPROM-ANN Case 2 comparison points."""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from run_hprom_ann_case_2 import DEFAULT_RESULTS_DIR, main as run_case2_hprom


TEST_POINTS = (
    (4.56, 0.019),
    (4.75, 0.020),
    (5.19, 0.026),
)


def main(
    test_points=TEST_POINTS,
    results_dir=DEFAULT_RESULTS_DIR,
    n_primary=10,
    model_path=None,
    device="auto",
    compute_ecsw=False,
    ecsw_snapshot_percent=1.0,
    ecsw_random_seed=42,
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
):
    os.makedirs(results_dir, exist_ok=True)
    rows = []

    print("\n====================================================")
    print("              1D HPROM-ANN CASE 2 SUITE")
    print("====================================================")

    for i, (mu1, mu2) in enumerate(test_points, start=1):
        print("\n----------------------------------------------------")
        print(f"[HPROM-ANN-SUITE] Case {i}/{len(test_points)}: mu1={mu1:.3f}, mu2={mu2:.4f}")
        print("----------------------------------------------------")
        t0 = time.time()
        _, rel_err = run_case2_hprom(
            mu1=mu1,
            mu2=mu2,
            results_dir=results_dir,
            n_primary=n_primary,
            model_path=model_path,
            device=device,
            compute_ecsw=True if (compute_ecsw and i == 1) else False if compute_ecsw else None,
            ecsw_snapshot_percent=ecsw_snapshot_percent,
            ecsw_random_seed=ecsw_random_seed,
            ecm_svd_tol=ecm_svd_tol,
            ecm_tol=ecm_tol,
        )
        elapsed = time.time() - t0
        rows.append(
            {
                "mu1": f"{mu1:.8e}",
                "mu2": f"{mu2:.8e}",
                "n_primary": int(n_primary),
                "relative_error_all_snapshots": f"{rel_err:.8e}",
                "elapsed_seconds": f"{elapsed:.8e}",
            }
        )

    csv_path = os.path.join(results_dir, "case2_hprom_ann_suite_summary.csv")
    txt_path = os.path.join(results_dir, "case2_hprom_ann_suite_summary.txt")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["mu1", "mu2", "n_primary", "relative_error_all_snapshots", "elapsed_seconds"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: POD-ANN/run_hprom_ann_case_2_suite.py\n\n")
        file.write("[cases]\n")
        for row in rows:
            file.write(
                "mu1={mu1}, mu2={mu2}, n_primary={n_primary}, "
                "relative_error_all_snapshots={relative_error_all_snapshots}, "
                "elapsed_seconds={elapsed_seconds}\n".format(**row)
            )
        file.write("\n[outputs]\n")
        file.write(f"summary_csv: {csv_path}\n")
        file.write(f"summary_txt: {txt_path}\n")

    print(f"\n[HPROM-ANN-SUITE] Summary CSV saved: {csv_path}")
    print(f"[HPROM-ANN-SUITE] Summary TXT saved: {txt_path}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the standard 1D HPROM-ANN Case 2 points.")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--n-primary", type=int, default=10)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--compute-ecsw",
        action="store_true",
        help="Rebuild Case 2 ECSW weights on the first suite case, then reuse them for the remaining cases.",
    )
    parser.add_argument("--ecsw-snapshot-percent", type=float, default=1.0)
    parser.add_argument("--ecsw-random-seed", type=int, default=42)
    parser.add_argument("--ecm-svd-tol", type=float, default=1e-8)
    parser.add_argument("--ecm-tol", type=float, default=1e-8)
    args = parser.parse_args()
    main(
        results_dir=args.results_dir,
        n_primary=args.n_primary,
        model_path=args.model_path,
        device=args.device,
        compute_ecsw=args.compute_ecsw,
        ecsw_snapshot_percent=args.ecsw_snapshot_percent,
        ecsw_random_seed=args.ecsw_random_seed,
        ecm_svd_tol=args.ecm_svd_tol,
        ecm_tol=args.ecm_tol,
    )
