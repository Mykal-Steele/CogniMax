# CogniMax: Skill-Conditioned Exploitative Chess Search (SCES)

Conventional chess engines assume the opponent always plays the objectively best move. CogniMax doesn't. Given a target Elo, it asks maia3 (a transformer trained on hundreds of millions of real Lichess games) what a player at that skill level is actually likely to play, then uses Stockfish to score each possible outcome. The search picks whichever move maximizes expected value against that predicted opponent, even if a conventional engine would call a different move objectively stronger. That's how it ends up setting traps a real player at that level is statistically likely to fall into.

The question this project tests: does exploiting a predicted opponent win games faster than an equally-resourced engine that assumes perfect play, and does that advantage change across skill levels?

**Status:** Runs 1 to 5 complete. Run 6 (adaptive risk schedule) stopped at 1,003 of 1,600 planned games after an out-of-memory crash, interim results only. Full write-up is in `report/out/CogniMax_Research_Report.pdf`.

## Results

- CogniMax wins in fewer moves than a matched-depth Stockfish control at all 8 Elo bands tested (600 to 2000). Run 4 (1,600 games) found this significant at 6 of 8 bands. A paired follow-up, Run 5, confirmed the other two (Elo 600 and 1000).
- The advantage grows with opponent strength instead of shrinking, the opposite of what the project expected going in. Cliff's delta goes from 0.12 at Elo 600 to 0.59 at Elo 2000. Two explanations fit the data so far: low-Elo opponents blunder regardless of pressure, so there's less to exploit, or maia3 just predicts stronger players more accurately. Neither is ruled out yet.
- The secondary hypotheses don't hold up. Trap rate doesn't fall with Elo, and a played trap's success rate doesn't decline with Elo either, both stay flat. The engine does demand less predicted certainty before playing a trap at higher Elo, but that's about its own risk calibration, not about traps landing less often. Section 5.3 of the report walks through why those two are easy to conflate.
- Win rate isn't a useful metric here. Both engines win 95%+ of games against maia3 opponents at every band. Moves to win is what actually separates them.

## The big caveat

maia3 is both the predictor CogniMax uses and the model actually playing the opponent's moves, in every game run so far. Beating an opponent whose exact policy you already know isn't surprising by itself, expectimax against a known stochastic opponent should beat minimax regardless of whether the "human blunder" framing means anything. Whether the same advantage holds against an opponent the predictor wasn't built from, or against real humans, is still open. That's what the next experiments test (X0, X1, X2, X6, X7, described in the report).

## Running it

Built for Google Colab. maia3 needs a GPU, Stockfish runs fine on CPU.

1. Clone this repo.
2. Edit `build_notebook.py` for config changes (`GAMES_PER_CONDITION`, `ELO_BANDS`, `RISK_FACTOR`, etc). Don't hand-edit the `.ipynb`.
3. Regenerate the notebook: `python build_notebook.py`
4. Run local smoke tests, no GPU or network needed: `python test_local.py`
5. Upload `notebooks/CogniMax_Experiment.ipynb` to Colab, pick a GPU runtime, run all cells.
6. Mount Google Drive so a Colab disconnect doesn't lose progress. The run is resumable and picks up from the last completed game.

Each run writes to `cognimax_run/<run_id>/`: `results.csv`, `moves.csv`, per-game PGNs, an interactive `dashboard.html`, `summary.json`, and a chart of the advantage curve.

## Layout

```
CogniMax/
├── build_notebook.py, build_sweep_notebook.py   engine and notebook generators, edit these not the .ipynb
├── run_experiment.py, test_local.py             local CPU runner and smoke tests
├── configure_run7.py, run_after_run6.sh         orchestration for the next run
├── RESEARCH.md                                  full research log, every run, config, finding
├── CLAUDE.md                                    project map
│
├── report/                    the full written report
│   ├── out/                     CogniMax_Research_Report.docx and .pdf, start here
│   ├── prose.py, data_aggregate.py, build_docx_report.py, generate_report_charts.py
│   └── charts/                  the figures used in the report
│
├── notebooks/
│   ├── CogniMax_Experiment.ipynb   generated, upload this to Colab
│   └── CogniMax_Sweep.ipynb
│
├── cognimax_run/               raw data, one folder per run
│   ├── run1/                     discarded pilot, control was confounded
│   ├── run2/ run3/                first valid baseline, then validation-scale retest
│   ├── run4/                     the primary dataset, 1,600 games, 8 Elo bands
│   ├── run5/                     paired retest at Elo 600/1000
│   ├── run6/                     adaptive lambda schedule, in progress
│   └── sweep1/ sweep2/            hyperparameter sweeps
│
├── local_analysis/             independent verification campaign
│   ├── analysis/                  re-runnable hypothesis tests, CIs, calibration checks
│   ├── validation/                one-off engine parameter validation studies
│   └── out/                       every finding, recomputed from raw logs
│
├── experiments/                 planned/in-progress runs 5-8, one README each
├── sample_run/                  small fixture dataset used by the tests
└── docs/                        research plan, original brief, speed-optimization notes
```

## Where to look

- Just the result: abstract and Section 5 of `report/out/CogniMax_Research_Report.pdf`.
- Full experimental history, including what didn't work: `RESEARCH.md`.
- Raw numbers to check something yourself: `cognimax_run/run4/results.csv` and `moves.csv` are the primary dataset. `local_analysis/analysis/` has the scripts that turned them into the report's numbers.
