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
- Global affine POD-ECSW-LSPG HPROM using the same empirical cubature
  implementation as the 2D workbench.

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
- `Results/HPROM/`: linear POD-ECSW-LSPG HPROM outputs.
- `Results/PROM-ANN/`: ANN-assisted Case 2 PROM/HPROM outputs.

Generate or load the 9 training FOM snapshot sets:

```bash
python3 -B run_fom_training.py
```

Plot the 9 training HDM solutions before POD:

```bash
python3 -B plot_training_overlay.py
```

Build the POD basis:

```bash
python3 -B POD/stage1_build_pod_basis.py
```

Run projection diagnostics:

```bash
python3 -B POD/stage2_pod_diagnostics.py
```

Run one HDM test case:

```bash
python3 -B run_fom.py
```

Run the POD-linear PROM test case:

```bash
python3 -B run_prom.py
```

By default this uses all available POD modes and the normal-equations reduced
least-squares solve.

Run the standard three PROM comparison points:

```bash
python3 -B run_prom_suite.py
```

Each PROM case first loads or computes the matching HDM snapshots, then solves
the PROM and writes the comparison plot/summary.

Build/load ECSW weights and run one POD-ECSW-LSPG HPROM case:

```bash
python3 -B run_hprom.py
```

Run the standard three HPROM comparison points:

```bash
python3 -B run_hprom_suite.py
```

The standard PROM/HPROM suite test points are:

- `(mu1=4.56, mu2=0.019)`
- `(mu1=4.75, mu2=0.020)`
- `(mu1=5.19, mu2=0.026)`

`run_hprom.py` first checks whether the mode-specific ECSW weights exist in
`POD/ecsw_weights_lspg_n*.npy`. If they are missing, it builds them before the
online HPROM solve. It also checks whether the matching HDM snapshots exist for
the requested test point; if not, it computes them before the HPROM comparison.

To force a fresh ECM/ECSW build once and then reuse those weights for the other
two standard HPROM test points:

```bash
python3 -B -c "from run_hprom import main; main(mu1=4.56, mu2=0.019, compute_ecsw=True)"
python3 -B -c "from run_hprom import main; main(mu1=4.75, mu2=0.020, compute_ecsw=False)"
python3 -B -c "from run_hprom import main; main(mu1=5.19, mu2=0.026, compute_ecsw=False)"
```

The default ECSW training selection uses 1% of the available parameter-time
snapshot pairs, with seeded stratified time randomness per training parameter.
The empirical cubature selector itself lives in
`burgers/empirical_cubature_method.py` and is copied from the 2D Burgers
workbench.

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
- `Results/PROM-ANN/Case2HPROM/`: ECSW hyper-reduced Case 2 HPROM runs.

Build the temporary exact PROM-solved `q_tot` dataset on a 5x5 parameter grid.
The teacher coefficients are full 143-mode linear PROM solutions:

```bash
python3 -B POD-ANN/stage2_build_qtot_dataset.py \
  --source prom \
  --training-preset 5x5
```

For this temporary 5x5 run, the old Q2/Q4 coordinates lie on the training grid,
so they are no longer an independent validation split. Add
`--recompute-existing` only when you explicitly want to rebuild cached teacher
coefficients.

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

Check the trained `q_tot` and secondary-block coefficient errors before the
online solve:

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

Run the standard three ECSW hyper-reduced PROM-ANN Case 2 HPROM points:

```bash
python3 -B POD-ANN/run_hprom_ann_case_2_suite.py \
  --model-path POD-ANN/models/qtot_master_n143_case2_5x5.pt \
  --n-primary 10
```

The first Case 2 HPROM run builds the ECSW weights at
`POD/ecsw_weights_case2_primary_n10.npy` if they are missing. Later runs reuse
those weights automatically.
