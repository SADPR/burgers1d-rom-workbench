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

PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from burgers.ecsw_utils import hyper_reduction_label, normalize_hyper_reduction_method
from run_hprom_ann_case_2 import _default_results_dir, main as run_case2_hprom


TEST_POINTS = (
    (4.56, 0.019),
    (4.75, 0.020),
    (5.19, 0.026),
)


def main(
    test_points=TEST_POINTS,
    results_dir=None,
    n_primary=10,
    model_path=None,
    device="auto",
    compute_ecsw=False,
    compute_hyper_reduction=False,
    force_rebuild=False,
    hyper_reduction_method="ecm",
    ecsw_snapshot_percent=1.0,
    ecsw_random_seed=42,
    ecm_svd_tol=1e-8,
    ecm_tol=1e-8,
    nnls_maxiter=None,
    weight_zero_tol=1e-12,
    ecsw_num_subdomains=1,
):
    hyper_reduction_method = normalize_hyper_reduction_method(hyper_reduction_method)
    method_label = hyper_reduction_label(hyper_reduction_method)
    if compute_hyper_reduction is False and compute_ecsw:
        compute_hyper_reduction = True
    if force_rebuild:
        compute_hyper_reduction = True
    if results_dir is None:
        results_dir = _default_results_dir(hyper_reduction_method)
    os.makedirs(results_dir, exist_ok=True)
    rows = []

    print("\n====================================================")
    print(f"              1D HPROM-ANN-{method_label} CASE 2 SUITE")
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
            compute_hyper_reduction=True if (compute_hyper_reduction and i == 1) else False if compute_hyper_reduction else None,
            force_rebuild=bool(force_rebuild and i == 1),
            hyper_reduction_method=hyper_reduction_method,
            ecsw_snapshot_percent=ecsw_snapshot_percent,
            ecsw_random_seed=ecsw_random_seed,
            ecm_svd_tol=ecm_svd_tol,
            ecm_tol=ecm_tol,
            nnls_maxiter=nnls_maxiter,
            weight_zero_tol=weight_zero_tol,
            ecsw_num_subdomains=ecsw_num_subdomains,
        )
        elapsed = time.time() - t0
        rows.append(
            {
                "method": method_label,
                "mu1": f"{mu1:.8e}",
                "mu2": f"{mu2:.8e}",
                "n_primary": int(n_primary),
                "relative_error_all_snapshots": f"{rel_err:.8e}",
                "elapsed_seconds": f"{elapsed:.8e}",
            }
        )

    csv_path = os.path.join(results_dir, f"case2_hprom_ann_{hyper_reduction_method}_suite_summary.csv")
    txt_path = os.path.join(results_dir, f"case2_hprom_ann_{hyper_reduction_method}_suite_summary.txt")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["method", "mu1", "mu2", "n_primary", "relative_error_all_snapshots", "elapsed_seconds"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: POD-ANN/run_hprom_ann_case_2_suite.py\n\n")
        file.write("[configuration]\n")
        file.write(f"hyper_reduction_method: {hyper_reduction_method}\n")
        file.write(f"force_rebuild: {bool(force_rebuild)}\n")
        file.write(f"results_dir: {results_dir}\n\n")
        file.write("[cases]\n")
        for row in rows:
            file.write(
                "method={method}, mu1={mu1}, mu2={mu2}, n_primary={n_primary}, "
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
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--n-primary", type=int, default=10)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--hyper-reduction", choices=("ecm", "ecsw", "nnls"), default="ecm")
    parser.add_argument(
        "--compute-hyper-reduction",
        action="store_true",
        help="Rebuild Case 2 weights on the first suite case, then reuse them for the remaining cases.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Explicit alias for rebuilding Case 2 weights on the first suite case.",
    )
    parser.add_argument("--compute-ecsw", action="store_true", help="Compatibility alias for --compute-hyper-reduction.")
    parser.add_argument("--ecsw-snapshot-percent", type=float, default=1.0)
    parser.add_argument("--ecsw-random-seed", type=int, default=42)
    parser.add_argument("--ecm-svd-tol", type=float, default=1e-8)
    parser.add_argument("--ecm-tol", type=float, default=1e-8)
    parser.add_argument("--nnls-maxiter", type=int, default=None)
    parser.add_argument("--weight-zero-tol", type=float, default=1e-12)
    parser.add_argument("--ecsw-num-subdomains", type=int, default=1)
    args = parser.parse_args()
    main(
        results_dir=args.results_dir,
        n_primary=args.n_primary,
        model_path=args.model_path,
        device=args.device,
        compute_hyper_reduction=args.compute_hyper_reduction or args.compute_ecsw or args.force_rebuild,
        force_rebuild=args.force_rebuild,
        hyper_reduction_method=args.hyper_reduction,
        ecsw_snapshot_percent=args.ecsw_snapshot_percent,
        ecsw_random_seed=args.ecsw_random_seed,
        ecm_svd_tol=args.ecm_svd_tol,
        ecm_tol=args.ecm_tol,
        nnls_maxiter=args.nnls_maxiter,
        weight_zero_tol=args.weight_zero_tol,
        ecsw_num_subdomains=args.ecsw_num_subdomains,
    )
