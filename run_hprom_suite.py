#!/usr/bin/env python3
"""Run the standard 1D POD-ECSW-LSPG HPROM comparison points."""

import csv
import os
import time
from datetime import datetime

from run_hprom import main as run_hprom


TEST_POINTS = (
    (4.56, 0.019),
    (4.75, 0.020),
    (5.19, 0.026),
)


def main(test_points=TEST_POINTS, results_dir=os.path.join("Results", "HPROM")):
    os.makedirs(results_dir, exist_ok=True)
    rows = []

    print("\n====================================================")
    print("          1D POD-ECSW-LSPG HPROM TEST SUITE")
    print("====================================================")

    for i, (mu1, mu2) in enumerate(test_points, start=1):
        print("\n----------------------------------------------------")
        print(f"[HPROM-SUITE] Case {i}/{len(test_points)}: mu1={mu1:.3f}, mu2={mu2:.4f}")
        print("----------------------------------------------------")
        t0 = time.time()
        _, rel_err = run_hprom(mu1=mu1, mu2=mu2, results_dir=results_dir)
        elapsed = time.time() - t0
        rows.append(
            {
                "mu1": f"{mu1:.8e}",
                "mu2": f"{mu2:.8e}",
                "relative_error_all_snapshots": f"{rel_err:.8e}",
                "elapsed_seconds": f"{elapsed:.8e}",
            }
        )

    csv_path = os.path.join(results_dir, "hprom_suite_summary.csv")
    txt_path = os.path.join(results_dir, "hprom_suite_summary.txt")

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["mu1", "mu2", "relative_error_all_snapshots", "elapsed_seconds"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with open(txt_path, "w", encoding="utf-8") as file:
        file.write("[run]\n")
        file.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        file.write("script: run_hprom_suite.py\n\n")
        file.write("[cases]\n")
        for row in rows:
            file.write(
                "mu1={mu1}, mu2={mu2}, relative_error_all_snapshots={relative_error_all_snapshots}, "
                "elapsed_seconds={elapsed_seconds}\n".format(**row)
            )
        file.write("\n[outputs]\n")
        file.write(f"summary_csv: {csv_path}\n")
        file.write(f"summary_txt: {txt_path}\n")

    print(f"\n[HPROM-SUITE] Summary CSV saved: {csv_path}")
    print(f"[HPROM-SUITE] Summary TXT saved: {txt_path}")
    return rows


if __name__ == "__main__":
    main()
