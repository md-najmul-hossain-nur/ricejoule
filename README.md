# RiceJoule

Class-wise image-size allocation for paddy disease classification under a fixed **GPU Joule budget**.
Main question: with the same GPU energy, does giving larger (224) input to the diseases that benefit most, and smaller (112) input to the rest, give better recognition than fixed or random size mixes?

> Status: **plan and code only; no result is claimed yet.** Update this line when results exist.

Project period: 13 Dec 2026 – 8 Jan 2027. Dataset: Paddy Doctor (Kaggle competition subset, 10 classes). Models: ResNet-18 (core), MobileNetV3-Small (optional).

## Four strategies (same model, data split, Joule budget)
| Strategy | Training input |
|---|---|
| `small_only` | all 112x112 |
| `large_only` | all 224x224 |
| `random_mix` | 50% small / 50% large, random |
| `ricejoule` | 50% / 50% overall; 5 classes with highest validation recall gain (recall@224 - recall@112) get more large images |

## Repository layout
```
notebooks/   00 data audit | 01 energy+pilot+dev | 02 formal block | 03 test eval | 04 analysis
src/         adaptive_policy.py  (canonical copy; notebooks embed the same file)
data/        split CSVs + audit note (small). Images are NOT stored here.
results/     pilot, dev, formal, final, figures (small CSV/JSON/PNG only)
docs/        protocol (frozen settings), run registry template, workflow rules
```

## How to reproduce (Kaggle)
1. Accept the Paddy Doctor competition rules on Kaggle and add it as notebook input.
2. Run `notebooks/00` (or use the shared split) -> Kaggle Dataset `ricejoule-splits`.
3. Run `notebooks/01`: energy check, 20-epoch reference pilot, three budgets (25/50/100 % of E_reference), development runs.
4. After the protocol freeze (`docs/protocol.md`): run `notebooks/02` once per block (model x budget x seed).
5. Run `notebooks/03` (final test, once) and `notebooks/04` (tables and figures).

## Energy measurement
GPU board energy only (NVML total-energy counter, or integrated live power). It is **not** whole-server electricity. CPU/RAM are not included. Pilot, calibration and final test energy are reported separately from training budgets.

## Rules
- Test set is used once, after the protocol freeze. No model/policy selection on test.
- Frozen settings are listed in `docs/protocol.md`; changing them after the freeze requires rerunning affected blocks and documenting it.
- Failed/invalid runs are never marked finished.
- Checkpoints and images are not committed.

## Team
Nur - adaptive method, integration, methodology, final report/delivery. Others: see `docs/WORKFLOW.md`.

## Data and license
Paddy Doctor data belongs to its authors/Kaggle competition; follow its rules and license. This repo stores only split lists and derived statistics. See `data/README.md`.
