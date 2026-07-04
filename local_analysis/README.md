# local_analysis

Analysis scripts for the CogniMax experiment. All results are in `out/`.
Run any script with: `local_analysis/.venv-maia/bin/python local_analysis/<script>.py`

Stockfish is at `local_analysis/stockfish/stockfish-ubuntu-x86-64-avx2`.

Most scripts hardcode an absolute path to the run they read (e.g.
`RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"`) near the top of the file.
Edit that constant if running on a different machine or against a different run.

---

## Analysis tools, Run 2 (first valid baseline)

These ran against Run 2 and are kept as-is, they're a distinct historical dataset, not drafts of the Run 4+ scripts below.

| Script | What it does | Output |
|---|---|---|
| `hypothesis_tests.py` | Tests H1/H2/H3: does CogniMax win faster, and does the advantage change with Elo? | `out/hypothesis_tests.md` |
| `induced_errors.py` | Checks whether CogniMax causes more opponent blunders than the baseline | `out/induced_errors.md` |
| `bootstrap_ab.py` | Confidence intervals for win-rate and induced-error differences | `out/bootstrap_ab.md` |
| `power_analysis.py` | Works out how many games are needed to detect a given effect | `out/power_analysis.md` |
| `predictor_calibration.py` | Checks how well the engine's blunder predictions match what actually happened | `out/predictor_calibration.md` |
| `decision_replay.py` | Replays engine decisions from a moves.csv to test parameter changes offline | `out/decision_replay.md` |
| `verify_pass.py` | Re-derives all headline numbers from scratch as an independent check | `out/verification_pass.md` |

## Analysis tools, Run 4/5/6

| Script | What it does | Output |
|---|---|---|
| `hypothesis_tests_run4.py`, `_run5.py`, `_run6.py` | Same H1/H2/H3 tests, run on Run 4, 5, and 6 data respectively | `out/hypothesis_tests_run{4,5,6}[_interim].md` |
| `decision_replay_run4.py` | EV precision and pre-pruning checks on Run 4 decisions | `out/decision_replay_run4.md` |
| `bootstrap_ab_run4.py`* | Confidence intervals for Run 4 | `out/bootstrap_ab_run4.md` |
| `power_analysis_run4.py`* | Sample size analysis for Run 4 | `out/power_analysis_run4.md` |
| `predictor_calibration_run4.py`* | Calibration check on Run 4 | `out/predictor_calibration_run4.md` |
| `coverage_vs_advantage.py` | Does maia3's prediction coverage track the win-speed advantage across Elo bands? | `out/coverage_vs_advantage.md` |
| `objectivity_loss_run4.py` | How much objective evaluation CogniMax gives up per move, and whether it pays off | `out/objectivity_loss_run4.md` |
| `win_rate_and_survival.py` | Win rate plus Kaplan-Meier survival curves | `out/win_rate_and_survival_run4.md` |
| `lambda_sweep_mtw.py` | Moves-to-win by lambda setting from the internal risk-factor sweep | `out/lambda_sweep_mtw.md` |
| `lichess_offline_eval.py` | Retrospective check against real Lichess games (currently runs in **simulation mode** with a planted effect, not real Lichess data yet, see `docs/continuation_plan.md`) | `out/lichess_offline_eval.md` |

*`bootstrap_ab.py`, `power_analysis.py`, and `predictor_calibration.py` were updated in place to point at Run 4, run the same file for either run by editing the `RUN` constant at the top.

## Validation studies, engine parameter checks (already run, can re-run)

| Script | What it checks | Output |
|---|---|---|
| `pool_ablation.py` | How many candidate moves to keep (MAX_SACRIFICE x ROOT_MULTIPV) | `out/pool_ablation.md` |
| `quickeval_fidelity.py` | Whether the fast 10k-node eval agrees with a deep 200k-node eval | `out/quickeval_fidelity.md` |
| `stockfish_studies.py` | Leaf-eval stability and candidate pool coverage at different node budgets | `out/stockfish_studies_v2.md` |
| `risk_factor_study.py` | Validates that the lambda (risk factor) dial controls risk the way the math says it should | `out/risk_factor_study.md` |
| `trap_threshold_experiment.py` | Tests whether RISK_FACTOR acts like a blunder-probability threshold on real positions | `out/trap_threshold_experiment.md` |

---

## Key findings documents

- `out/FINDINGS.md`, every finding, tagged verified/provisional/refuted (Run 2/3 era)
- `out/EVIDENCE_AUDIT.md`, verdict on each engine constant and design claim
- `out/RUN3_DESIGN.md`, how run3 config was decided from the evidence
- `out/verification_pass.md`, independent numeric re-derivation
- `out/design_audit.md`, design consistency check ahead of Run 4/5

For the current headline numbers, see `report/out/CogniMax_Research_Report.pdf` instead, it's built from these scripts' output plus Run 5/6 data.
