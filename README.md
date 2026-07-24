# burgers1d-rom-workbench

1D version of the Burgers ROM workbench, initially scoped to the POD-linear
global affine LSPG case.

## Current baseline

- 1D inviscid Burgers equation on `x in [0, 100]`.
- Implicit finite-volume backward-Euler HDM with sparse Newton solves.
- 5000 finite-volume cells by default.
- `dt = 0.05`, `num_steps = 500`.
- Same 3x3 training parameter grid as the 2D workbench:
  - `mu1 in [4.25, 5.50]`
  - `mu2 in [0.015, 0.030]`
- Global centered POD basis.
- Global affine POD-LSPG PROM.
- Global affine POD-ECM-LSPG and POD-ECSW-LSPG HPROM.
  - `ECM` is the empirical cubature greedy selector copied from the 2D workbench.
  - `ECSW` is the Joshua-style nonnegative least-squares weighting
    `min ||Cw - C1||` using `scipy.optimize.nnls`.

This is a proof-of-concept 1D implementation. The HDM/FOM is already very fast,
so the code has not been fully vectorized or optimized for a runtime speed-up
study. The useful check here is that ECM gives a reduced sampled mesh, while
ECSW provides the NNLS comparison used in Joshua's workflow. For this 1D setup
the ECSW NNLS can return nearly unit weights on all cells, so it should not be
interpreted as the sparse result unless the printed sampled-cell count confirms
that reduction happened.

The initial trapezoidal time discretization was removed because it produced
nonphysical oscillations near the sharp Burgers fronts. The HDM now uses the
monotone first-order implicit finite-volume baseline before POD.

## Workflow

Run all commands from the repository root:

```bash
cd /home/kratos/burgers1d-rom-workbench
```

Generated outputs are kept under `Results/`:

- `Results/param_snaps/`: shared HDM snapshot cache.
- `Results/FOMTraining/`: training HDM summaries and overlays.
- `Results/FOM/`: single HDM test plots/summaries.
- `Results/PROM/`: linear POD-LSPG PROM outputs.
- `Results/HPROM-ECM/`: linear POD-ECM-LSPG HPROM outputs.
- `Results/HPROM-ECSW/`: linear POD-ECSW-LSPG HPROM outputs.
- `Results/PROM-ANN/`: ANN training/evaluation and full-residual Case 2 PROM-ANN outputs.
- `Results/HPROM-ANN-ECM/`: ECM hyper-reduced Case 2 HPROM-ANN outputs.
- `Results/HPROM-ANN-ECSW/`: ECSW Case 2 HPROM-ANN outputs.

Generated binary arrays, plots, trained models, and datasets are intentionally
not committed to the repository to keep it lightweight. Recreate them with the
commands below.

## Linear PROM/HPROM

Minimal commands to reproduce the linear POD-PROM and POD-HPROM comparison:

```bash
python3 -B run_fom_training.py
python3 -B POD/stage1_build_pod_basis.py
python3 -B run_prom_suite.py
python3 -B run_hprom_suite.py --hyper-reduction ecm
python3 -B run_hprom_suite.py --hyper-reduction ecsw
```

`run_hprom_suite.py` builds the requested ECM/ECSW weights automatically if they
are missing, then runs the three standard HPROM test points. The two methods
write separate outputs, so they can be run in any order.

Optional diagnostics and one-case sanity checks:

```bash
python3 -B plot_training_overlay.py
python3 -B POD/stage2_pod_diagnostics.py
python3 -B run_fom.py
python3 -B run_prom.py
python3 -B run_hprom.py --hyper-reduction ecm
python3 -B run_hprom.py --hyper-reduction ecsw
```

These optional commands are useful when debugging or inspecting one case, but
they are not mandatory if the goal is to reproduce the suite results.

The standard PROM/HPROM suite test points are:

- `(mu1=4.56, mu2=0.019)`
- `(mu1=4.75, mu2=0.020)`
- `(mu1=5.19, mu2=0.026)`

`run_hprom.py` first checks whether the mode-specific weights exist in
`POD/hprom_ecm_weights_lspg_n*.npy` or
`POD/hprom_ecsw_weights_lspg_n*.npy`. If they are missing, it builds them before
the online HPROM solve for one test point. The suite uses the same logic, so
running `run_hprom.py` first is optional.

Use `--force-rebuild` when you want to ignore cached hyper-reduction weights and
rebuild them once before the suite. This works for both `ecm` and `ecsw`; the
remaining two suite cases then reuse the freshly built weights.

```bash
python3 -B run_hprom_suite.py --hyper-reduction ecm --force-rebuild
```

For Joshua-style ECSW/NNLS, use the same force flag. The implementation scales
the NNLS system internally before calling `scipy.optimize.nnls`; the
mathematical target is still Joshua's `min ||Cw - C1||` problem.

```bash
python3 -B run_hprom_suite.py --hyper-reduction ecsw --force-rebuild
```

`--compute-hyper-reduction` remains accepted as an older alias for
`--force-rebuild`.

The default hyper-reduction training selection uses 1% of the available
parameter-time snapshot pairs, with seeded stratified time randomness per
training parameter. The empirical cubature selector itself lives in
`burgers/empirical_cubature_method.py` and is copied from the 2D Burgers
workbench.

## Operator Inference

The OpInf and nonlinear-manifold experiments have been moved to the separate
`/home/kratos/manifold-opinf-lab` repository. This workbench now stays focused
on the Burgers FOM/POD/PROM/HPROM workflows.

## PROM-ANN Case 2

The PROM-ANN Case 2 workflow follows the `Project_YvonMaday` idea:

1. Build a PROM-solved coefficient dataset with the full POD dimension
   `q_tot in R^143`.
2. Train a master ANN
   `(mu1, mu2, t) -> q_tot`.
3. Run Case 2 online with `n = 10` primary coordinates, using
   `du/dq = V[:, 0:10]` and injecting ANN-predicted secondary coordinates
   `q_11, ..., q_143`.

PROM-ANN code and learned data live under `POD-ANN/`:

- `POD-ANN/datasets/`: PROM coefficient datasets.
- `POD-ANN/models/`: trained ANN checkpoints.

Generated PROM-ANN run outputs live under:

- `Results/PROM-ANN/Training/`: ANN training logs and summaries.
- `Results/PROM-ANN/Evaluation/`: coefficient evaluation summaries.
- `Results/PROM-ANN/Case2PROM/`: full-residual Case 2 PROM runs.

Generated HPROM-ANN run outputs live under:

- `Results/HPROM-ANN-ECM/Case2/`: ECM hyper-reduced Case 2 HPROM-ANN runs.
- `Results/HPROM-ANN-ECSW/Case2/`: ECSW Case 2 HPROM-ANN runs.

Minimal commands for the current Case 2 PROM-ANN/HPROM-ANN test:

```bash
python3 -B POD-ANN/stage2_build_qtot_dataset.py \
  --source prom \
  --training-preset 5x5

python3 -B POD-ANN/stage3_train_qtot_ann.py \
  --dataset-dir POD-ANN/datasets/qtot_n143_prom_5x5 \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --loss-space secondary_relative \
  --secondary-start 10 \
  --batch-size 64 \
  --epochs 8000

python3 -B POD-ANN/run_prom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10

python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecm

python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecsw
```

Build the original exact PROM-solved `q_tot` dataset on the 9-parameter
`3x3` training grid. The teacher coefficients are full 143-mode linear PROM
solutions. This is the baseline dataset command:

```bash
python3 -B POD-ANN/stage2_build_qtot_dataset.py \
  --source prom \
  --training-preset 3x3
```

For the current Case 2 test, use this temporary 5x5 PROM-teacher coefficient
grid instead:

```bash
python3 -B POD-ANN/stage2_build_qtot_dataset.py \
  --source prom \
  --training-preset 5x5
```

This 5x5 command solves only the full linear PROM teacher trajectories needed
for `q_tot(mu,t)` and stores `q_tot.npy`, `mu.npy`, `t.npy`, and small PROM
stats. It does not compute extra HDM/FOM snapshots by default, because ANN
training only needs the coefficient targets. Add `--compare-hdm` only if you
explicitly want PROM-vs-HDM state errors; add `--plot` only if you also want
HDM comparison plots. Both options populate `Results/param_snaps/`.

Note for the student: the physically clean baseline is the original
9-parameter `3x3` grid. We were not able to find an ANN architecture that maps
`(mu1, mu2, t) -> q_tot` accurately enough on that sparse grid for the very
sharp Case 2 reconstruction, so the 5x5 grid is a temporary test dataset built
from linear PROM coefficients. It is not an additional HDM training campaign.
Add `--recompute-existing` only when you explicitly want to rebuild cached
teacher coefficients.

Train the master ANN with architecture `32, 64, 128, 256, 256`, ELU activation,
AdamW, `ReduceLROnPlateau`, and the secondary-relative objective on
`q_11, ..., q_143`, which is the block injected by Case 2:

```bash
python3 -B POD-ANN/stage3_train_qtot_ann.py \
  --dataset-dir POD-ANN/datasets/qtot_n143_prom_5x5 \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --loss-space secondary_relative \
  --secondary-start 10 \
  --batch-size 64 \
  --epochs 8000
```

Optional: check the trained `q_tot` and secondary-block coefficient errors
before the online solve:

```bash
python3 -B POD-ANN/evaluate_qtot_ann.py \
  --dataset-dir POD-ANN/datasets/qtot_n143_prom_5x5 \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --secondary-start 10
```

Run the standard three full-residual PROM-ANN Case 2 PROM points:

```bash
python3 -B POD-ANN/run_prom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10
```

Run the standard three ECM hyper-reduced HPROM-ANN Case 2 points:

```bash
python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecm \
  --force-rebuild
```

Run the standard three Joshua-style ECSW/NNLS HPROM-ANN Case 2 comparison
points. As in the linear case, check the printed sampled-cell count because the
NNLS weights may be dense for this 1D setup:

```bash
python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecsw \
  --force-rebuild
```

The first HPROM-ANN Case 2 run builds method-specific weights at
`POD/hprom_ann_case2_ecm_weights_primary_n10.npy` or
`POD/hprom_ann_case2_ecsw_weights_primary_n10.npy` if they are missing or stale.
For ECSW, stale includes weights built with a different `--ecsw-num-subdomains`
setting. Use `--force-rebuild` for either ECM or ECSW when you want to ignore
all cached Case 2 weights explicitly. The weights are trained from the cached 9
baseline HDM training trajectories, but
each selected current snapshot is first projected onto the PROM-ANN Case 2
manifold

```text
u = u_ref + V[:, 0:10] q_primary + V[:, 10:143] q_secondary_ANN(mu,t)
```

and the hyper-reduction rows use `du/dq_primary = V[:, 0:10]`. This follows the
2D workbench pattern and avoids rerunning the 9 full PROM-ANN Case 2
trajectories just to build weights. Existing old weights without this Case 2
metadata are treated as stale and rebuilt automatically. Later runs reuse valid
Case 2 weights automatically.

The default HPROM-ANN build uses 1% of the 9 training parameter-time pairs.
That is the intended workflow for this repository.

## Summary Table

To refresh all rows that feed the final comparison table, run the two linear
HPROM suites and the two HPROM-ANN Case 2 suites:

```bash
python3 -B run_hprom_suite.py --hyper-reduction ecm --force-rebuild
python3 -B run_hprom_suite.py --hyper-reduction ecsw --force-rebuild
python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecm \
  --force-rebuild
python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10 \
  --hyper-reduction ecsw \
  --force-rebuild
```

After running any subset of the ECM/ECSW suites, collect the available results
into one table:

```bash
python3 -B summarize_hyper_reduction_results.py
```

This writes:

- `Results/hyper_reduction_summary.csv`
- `Results/hyper_reduction_summary.md`

Latest local summary after the current runs:

| Family | Method | mu1 | mu2 | n primary | Sampled cells | Training residual | Rel. error | Elapsed [s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HPROM-ECM | ECM | 4.560 | 0.019 |  | 3832 | 4.125e-04 | 7.817e-03 | 4.715e+02 |
| HPROM-ECM | ECM | 4.750 | 0.020 |  | 3832 | 4.125e-04 | 1.061e-02 | 6.543e+01 |
| HPROM-ECM | ECM | 5.190 | 0.026 |  | 3832 | 4.125e-04 | 1.735e-02 | 6.709e+01 |
| HPROM-ECSW | ECSW | 4.560 | 0.019 |  | 4280 | 2.970e-05 | 7.950e-03 | 2.680e+03 |
| HPROM-ECSW | ECSW | 4.750 | 0.020 |  | 4280 | 2.970e-05 | 9.777e-03 | 5.994e+01 |
| HPROM-ECSW | ECSW | 5.190 | 0.026 |  | 4280 | 2.970e-05 | 1.318e-02 | 6.141e+01 |
| HPROM-ANN-ECM Case2 | ECM | 4.560 | 0.019 | 10 | 266 | 5.640e-04 | 1.097e-02 | 3.879e+00 |
| HPROM-ANN-ECM Case2 | ECM | 4.750 | 0.020 | 10 | 266 | 5.640e-04 | 1.248e-02 | 3.089e+00 |
| HPROM-ANN-ECM Case2 | ECM | 5.190 | 0.026 | 10 | 266 | 5.640e-04 | 1.546e-02 | 3.151e+00 |
| HPROM-ANN-ECSW Case2 | ECSW | 4.560 | 0.019 | 10 | 318 | 2.474e-05 | 1.097e-02 | 7.523e+00 |
| HPROM-ANN-ECSW Case2 | ECSW | 4.750 | 0.020 | 10 | 318 | 2.474e-05 | 1.248e-02 | 5.915e+00 |
| HPROM-ANN-ECSW Case2 | ECSW | 5.190 | 0.026 | 10 | 318 | 2.474e-05 | 1.546e-02 | 4.592e+00 |

The table includes the method, test point, sampled-cell count, offline training
residual, online relative error, and elapsed time when the corresponding suite
and weight metadata exist. Missing suite summaries are listed at the bottom of
the Markdown file, so it is clear which experiments still need to be launched.
The elapsed times are included for bookkeeping only: these runs were launched on
a workstation while other jobs were also running, and the implementation has not
been vectorized or optimized enough to support a serious speed-up study.
