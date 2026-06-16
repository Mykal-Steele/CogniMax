# local_analysis — CPU-side verification campaign (run while sweep2 occupies Colab)

Self-contained; touches **nothing** in the main project. Inputs come from
`~/Downloads/cognimax_results_run2` (read-only) and a private Stockfish copy
in `local_analysis/stockfish/`. All outputs land in `local_analysis/out/`.

**Status (2026-06-12):** all run2-based studies done and independently audited;
study E and R6–R8 blocked on the maia3 install; sweep2 still running on Colab.
Open items: `out/FINDINGS.md` §6.

## Key documents (single source of truth)

- `out/FINDINGS.md` — consolidated findings (status-tagged) + the preregistered sweep2 predictions (§5).
- `out/EVIDENCE_AUDIT.md` — one-line verdict per engine constant / claim / design decision.
- `out/RUN3_DESIGN.md` — run3 configuration decisions, endpoints, execution checklist.
- `out/verification_pass.md` — independent adversarial audit of the campaign's numbers.

## Scripts → reports

| Script | Study | Output | Status |
|---|---|---|---|
| `predictor_calibration.py` | A — reply coverage & blunder calibration | `out/predictor_calibration.md` | done |
| `power_analysis.py` | B — variance & power | `out/power_analysis.md` | done |
| `stockfish_studies.py` | C+D — leaf-eval fidelity & candidate-pool coverage | `out/stockfish_studies.md`, `out/stockfish_studies_v2.md` | done (two independent samples) |
| `blend_calibration.py` | E — 600-Elo blend-baseline calibration | — | **CANCELLED** (2026-06-12 design decision: matched-depth control at every band; no weakened Stockfish) |
| `induced_errors.py` | F — induced opponent errors | `out/induced_errors.md` | done |
| `decision_replay.py` | R1/R7a — exact replay of run2 decisions; EV_TIEBREAK / TRAP_MARGIN / PROB_THRESHOLD grids | `out/decision_replay.md` | done |
| `bootstrap_ab.py` | R2a — cluster-bootstrap CIs for studies A and F | `out/bootstrap_ab.md` | done |
| `pool_ablation.py` | R3 — MAX_SACRIFICE × ROOT_MULTIPV ablation | `out/pool_ablation.md` | done |
| `quickeval_fidelity.py` | R4 — QUICK_EVAL_NODES fidelity for the induced-error label | `out/quickeval_fidelity.md` | done |
| `r5_reconciliation.py` | R5 — sweep1 vs run2 discrepancy | `out/r5_reconciliation.md` | done |
| `verify_pass.py` | adversarial re-derivation of every headline number | `out/verification_pass.md` | done |
| `sweep_crosscheck.py` | T3 — scores the preregistered predictions when sweep2 lands | — | waiting on sweep2 |
| `check_code_cells.py` | utility — notebook code-cell integrity checks | — | utility |

## One-time setup

Stockfish (same release the notebook uses):

```sh
curl -sL -o local_analysis/sf.tar https://github.com/official-stockfish/Stockfish/releases/latest/download/stockfish-ubuntu-x86-64-avx2.tar
tar -xf local_analysis/sf.tar -C local_analysis/
```

maia3 CPU venv (only for study E and R6–R8; ~2 GB torch download):

```sh
python3 -m venv local_analysis/.venv-maia
local_analysis/.venv-maia/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
local_analysis/.venv-maia/bin/pip install git+https://github.com/CSSLab/maia3.git pandas python-chess
```

## Run

```sh
.venv/bin/python local_analysis/<script>.py     # any study above; C+D ~5-10 min on 14 cores
local_analysis/.venv-maia/bin/python local_analysis/blend_calibration.py   # E, ~1-2 h CPU, resumable (once maia3 installs)
```
