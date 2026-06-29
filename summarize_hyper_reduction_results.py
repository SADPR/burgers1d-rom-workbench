#!/usr/bin/env python3
"""Collect ECM/ECSW HPROM suite summaries into one table."""

import argparse
import csv
import glob
import os

import numpy as np


SUMMARY_SPECS = (
    (
        "HPROM-ECM",
        os.path.join("HPROM-ECM", "hprom_ecm_suite_summary.csv"),
        os.path.join("POD", "hprom_ecm_weights_lspg_n*_metadata.npz"),
    ),
    (
        "HPROM-ECSW",
        os.path.join("HPROM-ECSW", "hprom_ecsw_suite_summary.csv"),
        os.path.join("POD", "hprom_ecsw_weights_lspg_n*_metadata.npz"),
    ),
    (
        "HPROM-ANN-ECM Case2",
        os.path.join("HPROM-ANN-ECM", "Case2", "case2_hprom_ann_ecm_suite_summary.csv"),
        os.path.join("POD", "hprom_ann_case2_ecm_weights_primary_n*_metadata.npz"),
    ),
    (
        "HPROM-ANN-ECSW Case2",
        os.path.join("HPROM-ANN-ECSW", "Case2", "case2_hprom_ann_ecsw_suite_summary.csv"),
        os.path.join("POD", "hprom_ann_case2_ecsw_weights_primary_n*_metadata.npz"),
    ),
)


def _read_weight_metadata(project_root, rel_glob):
    matches = sorted(glob.glob(os.path.join(project_root, rel_glob)))
    if not matches:
        return {
            "sampled_cells": "",
            "training_residual": "",
            "weights_metadata": "",
        }

    path = matches[-1]
    data = np.load(path, allow_pickle=False)
    if "selected_cells" in data:
        sampled_cells = str(np.asarray(data["selected_cells"]).reshape(-1).size)
    elif "weights" in data:
        sampled_cells = str(int(np.sum(np.asarray(data["weights"]).reshape(-1) > 0.0)))
    else:
        sampled_cells = ""

    residual = ""
    for key in ("training_residual", "ecsw_residual"):
        if key in data:
            residual = f"{float(np.asarray(data[key]).item()):.8e}"
            break

    return {
        "sampled_cells": sampled_cells,
        "training_residual": residual,
        "weights_metadata": _display_path(path, project_root),
    }


def _display_path(path, project_root):
    try:
        return os.path.relpath(path, project_root)
    except ValueError:
        return path


def _read_rows(project_root, results_root):
    rows = []
    missing = []
    for family, rel_path, metadata_glob in SUMMARY_SPECS:
        path = os.path.join(results_root, rel_path)
        if not os.path.exists(path):
            missing.append(_display_path(path, project_root))
            continue
        weight_info = _read_weight_metadata(project_root, metadata_glob)
        with open(path, newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                method = row.get("method", "")
                if not method:
                    method = "ECM" if "ECM" in family else "ECSW"
                rows.append(
                    {
                        "family": family,
                        "method": method,
                        "mu1": row.get("mu1", ""),
                        "mu2": row.get("mu2", ""),
                        "n_primary": row.get("n_primary", ""),
                        "sampled_cells": weight_info["sampled_cells"],
                        "training_residual": weight_info["training_residual"],
                        "relative_error_all_snapshots": row.get("relative_error_all_snapshots", ""),
                        "elapsed_seconds": row.get("elapsed_seconds", ""),
                        "weights_metadata": weight_info["weights_metadata"],
                    }
                )
    return rows, missing


def _write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "family",
        "method",
        "mu1",
        "mu2",
        "n_primary",
        "sampled_cells",
        "training_residual",
        "relative_error_all_snapshots",
        "elapsed_seconds",
        "weights_metadata",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows, missing, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write("# Hyper-Reduction Summary\n\n")
        if rows:
            file.write(
                "| Family | Method | mu1 | mu2 | n primary | Sampled cells | "
                "Training residual | Rel. error | Elapsed [s] |\n"
            )
            file.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for row in rows:
                file.write(
                    "| {family} | {method} | {mu1} | {mu2} | {n_primary} | "
                    "{sampled_cells} | {training_residual} | "
                    "{relative_error_all_snapshots} | {elapsed_seconds} |\n".format(**row)
                )
        else:
            file.write("No suite summaries were found yet.\n")

        if missing:
            file.write("\n## Missing Inputs\n\n")
            for path_i in missing:
                file.write(f"- `{path_i}`\n")


def main(project_root=".", results_root="Results", out_csv=None, out_md=None):
    project_root = os.path.abspath(project_root)
    if not os.path.isabs(results_root):
        results_root = os.path.join(project_root, results_root)
    if out_csv is None:
        out_csv = os.path.join(results_root, "hyper_reduction_summary.csv")
    if out_md is None:
        out_md = os.path.join(results_root, "hyper_reduction_summary.md")

    rows, missing = _read_rows(project_root, results_root)
    _write_csv(rows, out_csv)
    _write_markdown(rows, missing, out_md)

    print(f"[summary] rows: {len(rows)}")
    print(f"[summary] csv: {out_csv}")
    print(f"[summary] markdown: {out_md}")
    if missing:
        print(f"[summary] missing suite summaries: {len(missing)}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect ECM/ECSW HPROM suite summaries.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--results-root", default="Results")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()
    main(project_root=args.project_root, results_root=args.results_root, out_csv=args.out_csv, out_md=args.out_md)
