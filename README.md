# RiceJoule

Class-wise image-size allocation for paddy disease classification under a fixed **GPU Joule budget**.
Main question: with the same GPU energy, does giving larger (`224×224`) input to the diseases that benefit most, and smaller (`112×112`) input to the rest, give better recognition than fixed or random size mixes?

> Status: **plan, verification tooling, and dev notebook only; no formal experimental result is claimed yet.** Update this line once formal runs and held-out test evaluations are completed.

Project period: 13 Dec 2026 – 8 Jan 2027. Dataset: Paddy Doctor (Kaggle competition subset, 10 classes). Models: ResNet-18 (core), MobileNetV3-Small (optional).

## Four strategies (same model, data split, Joule budget)

| Strategy     | Training input                                                                                                                                                                                        |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `small_only` | all `112×112`                                                                                                                                                                                         |
| `large_only` | all `224×224`                                                                                                                                                                                         |
| `random_mix` | 50% small / 50% large, random per class                                                                                                                                                               |
| `ricejoule`  | 50% / 50% overall; top 5 classes with highest validation recall gain (`recall@224 − recall@112`) receive more `224×224` images (`48` large / `16` small), remaining 5 receive `16` large / `48` small |

## Repository layout

```text
.gitignore                         Excludes raw images, checkpoints (*.pt), and scratch outputs
README.md                          Project overview, workflow, and verification instructions
Nootbook/
  ricejoule-01-energy-pilot-dev.ipynb   Kaggle energy preflight, pilot, calibration, and dev runs
src/
  verify_splits.py                 CPU-only dataset split & data-leakage auditor (70/15/15 + val_panel)
  evaluate.py                      Per-class Precision/Recall/F1, Worst-Class Recall, Confusion Matrix,
                                   seed-wise Mean ± Std, paired differences, and Macro-F1 vs Joule plots
templates/
  run_registry_template.csv        Standardized run-tracking schema (owner, hardware, energy, metrics)
tests/
  test_policy.py                   CPU-only unit tests verifying adaptive_policy.py from the notebook
```

_(Planned additions after protocol freeze: `data/` for final split CSVs & audit notes, `results/` for formal CSV/JSON/PNG outputs, and `docs/` for frozen protocol documentation.)_

## Local CPU-only verification (no GPU or model training required)

Run these checks locally before starting or freezing formal Kaggle runs:

```bash
python src/verify_splits.py --self-test
python src/evaluate.py --self-test
python tests/test_policy.py
```

Once the final dataset splits (`train.csv`, `val.csv`, `test.csv`, and optional `val_panel.csv`) are ready, audit them for leakage and stratification:

```bash
python src/verify_splits.py --split-dir path/to/splits --out split_qc_report.json
```

To aggregate completed run folders into `run_registry.csv`, seed-wise summaries, paired differences, and plots:

```bash
python src/evaluate.py --runs-dir path/to/runs --out-dir results/
```

## How to reproduce (Kaggle)

1. Accept the Paddy Doctor competition rules on Kaggle and add it as notebook input.
2. Prepare and audit the fixed `70/15/15` stratified splits (with duplicate/group leakage checks) and verify them using `src/verify_splits.py`.
3. Run `Nootbook/ricejoule-01-energy-pilot-dev.ipynb` on Kaggle GPU: verify NVML energy counter/power telemetry, run the 20-epoch reference pilot (`E_reference`), calibrate three budgets (`25% / 50% / 100%` of `E_reference`), and validate dev runs.
4. After the team protocol freeze: run formal matched blocks (`model × budget × seed`, all 4 strategies in the same GPU session).
5. Evaluate final stopping checkpoints **once** on the locked `224×224` held-out test set and generate final tables/figures with `src/evaluate.py`.

## Energy measurement

GPU board energy only (NVML total-energy counter, or integrated live power). It is **not** whole-server electricity; CPU and RAM energy are not included in the primary GPU budget. Pilot, calibration, and final test evaluation energy are logged separately from training budgets.

## Rules

- Held-out test set is evaluated **once**, after the protocol freeze. No model or policy selection on test.
- Changing frozen settings after the freeze requires rerunning affected matched blocks and documenting the change.
- Failed or invalid runs are never marked `finished`.
- Raw images and `.pt` checkpoints are never committed to Git.

## Team

- **Taj** — Data audit, duplicate/group-aware splits, class counts, data & report QC.
- **Sawan** — Common Kaggle pipeline, model setup, reproducibility, MobileNetV3-Small queue.
- **Sadik** — GPU energy meter, budget calibration, stop controller, energy audit.
- **Yusuf** — Baselines, split/policy QC, evaluation & statistics (`src/verify_splits.py`, `src/evaluate.py`, `tests/test_policy.py`), ResNet-18 formal queue.
- **Nur** — Adaptive method, integration, methodology, final report & delivery.

## Data and license

Paddy Doctor data belongs to its authors and the Kaggle competition; follow its rules and license. This repository stores only code, split manifests, and derived statistics—never raw dataset images.
