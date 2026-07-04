# CogniMax: Project Guide

## What this is
Chess engine research testing whether predicting opponent blunders improves win rate across skill levels.
Core engine: `build_notebook.py`, generates `CogniMax_Experiment.ipynb` (copy into `notebooks/` after regenerating).
Run locally: `local_analysis/.venv-maia/bin/python run_experiment.py`

## Key docs
| File | Purpose |
|---|---|
| `README.md` | Project overview and quick-start |
| `RESEARCH.md` | Full research lifecycle, every run, config, result, finding |
| `report/out/CogniMax_Research_Report.pdf` | Full written report with all charts and results |
| `docs/INSTRUCTIONS.md` | Original experiment instructions (historical) |
| `docs/plan.md` | Research plan |
| `docs/continuation_plan.md` | Continuation plan, Runs 5-8, phases 1-6, checklist |
| `docs/speed_optimization_plan.md` | Per-move latency analysis (CogniMax vs control) and a ranked, evidence-cited catalog of speedup levers for a future powered experiment |

## Data
All experiment results in `cognimax_run/`: `run1` `run2` `run3` `run4` `run5` `run6` `sweep1` `sweep2`

## Analysis scripts
`local_analysis/analysis/` - re-runnable tools (hypothesis tests, CIs, power analysis).
`local_analysis/validation/` - engine parameter validation studies (already run).
All outputs in `local_analysis/out/`.
Key outputs: `FINDINGS.md`, `EVIDENCE_AUDIT.md`, `RUN3_DESIGN.md`

## Future experiments
Planned runs in `experiments/` (run7, run8).
