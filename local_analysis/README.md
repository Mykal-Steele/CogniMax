# local_analysis

Analysis scripts for the CogniMax experiment. All results are in `out/`.
Run any script with: `local_analysis/.venv-maia/bin/python local_analysis/<script>.py`

Stockfish is at `local_analysis/stockfish/stockfish-ubuntu-x86-64-avx2`.

---

## Analysis tools — run against any experiment's results

| Script | What it does | Output |
|---|---|---|
| `hypothesis_tests.py` | Tests H1/H2/H3: does CogniMax win faster, and does the advantage change with Elo? | `out/hypothesis_tests.md` |
| `induced_errors.py` | Checks whether CogniMax causes more opponent blunders than the baseline | `out/induced_errors.md` |
| `bootstrap_ab.py` | Calculates confidence intervals for win-rate and induced-error differences | `out/bootstrap_ab.md` |
| `power_analysis.py` | Works out how many games are needed to detect a given effect | `out/power_analysis.md` |
| `predictor_calibration.py` | Checks how well the engine's blunder predictions match what actually happened | `out/predictor_calibration.md` |
| `decision_replay.py` | Replays engine decisions from a moves.csv to test parameter changes offline | `out/decision_replay.md` |
| `verify_pass.py` | Re-derives all headline numbers from scratch as an independent check | `out/verification_pass.md` |

## Validation studies — engine parameter checks (already run, can re-run)

| Script | What it checks | Output |
|---|---|---|
| `pool_ablation.py` | How many candidate moves to keep (MAX_SACRIFICE × ROOT_MULTIPV) | `out/pool_ablation.md` |
| `quickeval_fidelity.py` | Whether the fast 10k-node eval agrees with a deep 200k-node eval | `out/quickeval_fidelity.md` |
| `stockfish_studies.py` | Leaf-eval stability and candidate pool coverage at different node budgets | `out/stockfish_studies_v2.md` |
| `risk_factor_study.py` | Validates that the λ (lambda) dial controls risk the way the math says it should | `out/risk_factor_study.md` |
| `trap_threshold_experiment.py` | Tests whether RISK_FACTOR acts like a blunder-probability threshold on real positions | `out/trap_threshold_experiment.md` |

---

## Key findings documents

- `out/FINDINGS.md` — every finding, tagged verified/provisional/refuted
- `out/EVIDENCE_AUDIT.md` — verdict on each engine constant and design claim
- `out/RUN3_DESIGN.md` — how run3 config was decided from the evidence
- `out/verification_pass.md` — independent numeric re-derivation
