# CogniMax — Project Guide

## What this is
Chess engine research testing whether predicting opponent blunders improves win rate across skill levels.
Core engine: `build_notebook.py` → generates `notebooks/CogniMax_Experiment.ipynb`.
Run locally: `local_analysis/.venv-maia/bin/python run_experiment.py`

## Key docs
| File | Purpose |
|---|---|
| `README.md` | Project overview and quick-start |
| `RESEARCH.md` | Full research lifecycle — every run, config, result, finding |
| `REPORT.html` | Visual report with all charts and results |
| `docs/INSTRUCTIONS.md` | Original experiment instructions |
| `docs/plan.md` | Research plan |

## Data
All experiment results in `cognimax_run/`: `run1` `run2` `run3` `run4` `sweep1` `sweep2`

## Analysis scripts
`local_analysis/analysis/` — re-runnable tools (hypothesis tests, CIs, power analysis).
`local_analysis/validation/` — engine parameter validation studies (already run).
All outputs in `local_analysis/out/`.
Key outputs: `FINDINGS.md`, `EVIDENCE_AUDIT.md`, `RUN3_DESIGN.md`

## Future experiments
Planned runs in `experiments/` (run5–run8).
