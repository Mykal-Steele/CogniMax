# CogniMax — Skill-Conditioned Exploitative Chess Search (SCES)

CogniMax is a research chess engine that replaces the standard minimax assumption — that the opponent always plays perfectly — with a human-behavior model. Given a target opponent Elo, the engine queries maia3 (a neural network trained on 600-million Lichess games, ICLR 2026) for the probability distribution over the opponent's likely replies, then uses Stockfish 18 to evaluate each outcome. The resulting expectimax policy, called Skill-Conditioned Exploitative Search (SCES), picks the move with the highest expected value against that specific skill level, even if it is objectively inferior — setting traps that a player at the target Elo is likely to walk into. The primary research question is whether this exploitative strategy wins games in measurably fewer moves than an equally-resourced standard Stockfish, and how that advantage varies across the 600–2000 Elo range.

## How to run the experiment

The notebook runs on Google Colab (GPU runtime required for maia3's neural network inference); Stockfish runs on the CPU.

1. Clone or download this repository.
2. Edit `build_notebook.py` to adjust any configuration constants (e.g. `GAMES_PER_CONDITION`, `ELO_BANDS`, `RISK_FACTOR`). Never edit the `.ipynb` directly.
3. Regenerate the notebook: `python build_notebook.py`
4. Sanity-check locally (no GPU/network needed): `python test_local.py`
5. Upload `CogniMax_Experiment.ipynb` to Google Colab, select a GPU runtime, and run all cells top-to-bottom.
6. Mount Google Drive to survive Colab disconnects — the run is fully resumable; re-running the simulation cell picks up from the last completed game ID.

Output artifacts are written to `cognimax_run/<RUN_ID>/`: `results.csv`, `moves.csv`, annotated PGN files, `dashboard.html` (interactive, no server needed), `summary.json`, and `advantage_curve.png`.

## Key results (Run 4 — 100 games per arm, 8 Elo bands, 1,600 games total)

- CogniMax wins games faster than matched-depth Stockfish at every Elo band tested (600–2000), with median moves-to-win 1.5–13.5 moves shorter depending on band.
- The advantage is statistically significant (Mann-Whitney, Holm-corrected) at five of eight bands: 800 (p=0.002), 1200 (p=0.001), 1400 (p<0.001), 1600 (p<0.001), 2000 (p<0.001); 600 and 1000 show the right direction but fall just short of the Holm threshold (p=0.071 and p=0.096).
- Contrary to the original hypothesis (advantage decays with Elo), the exploitative advantage curve grows with opponent strength — consistent across Run 2, Run 3, the local paired pilot (120 real-engine games), and Run 4. The RISK_FACTOR dial experiment explains the mechanism: at low Elo opponents blunder regardless of provocation, so exploitation adds little; at high Elo the engine's selective trap-setting is the primary source of induced errors.
- The SCES engine maintained a 99–100% win rate across all conditions; the control (Stockfish at matched depth) dropped to 95–99% at higher bands. Both engines were playing far stronger than any maia3 opponent, so speed of victory is the discriminating metric.
- Local analysis (studies A–F, 15 findings, 15/15 independently verified) confirmed: blunder-probability calibration is accurate (ECE 0.013–0.025), candidate-pool integrity is high (97.1% deep-best retention), and leaf-evaluation at 10k nodes is sufficient (MAE 0.005 vs 200k-node reference) — the engine's mathematical foundations are sound.

## File structure

```
CogniMax/
├── build_notebook.py          # Canonical source — edit this, not the .ipynb
├── build_sweep_notebook.py    # Generates the lambda-sweep variant notebook
├── dashboard_template.html    # HTML dashboard template (injected at build time)
├── run_experiment.py          # Local experiment runner (CPU, for testing)
├── test_local.py              # Stub tests (no GPU/network required)
├── README.md                  # This file
├── CLAUDE.md                  # Project guide for Claude Code
├── RESEARCH.md                # Full research lifecycle — every run, config, finding
├── REPORT.html                # Visual report with all charts (open in browser)
│
├── notebooks/
│   ├── CogniMax_Experiment.ipynb  # Generated notebook — upload to Colab to run
│   └── CogniMax_Sweep.ipynb       # Generated sweep notebook
│
├── docs/
│   ├── plan.md                # Codebase map and design decisions
│   ├── essay.md               # Plain-English research narrative
│   ├── INSTRUCTIONS.md        # Original brief (historical; some claims stale — see plan.md §4)
│   ├── build_report2.py       # Report generation script
│   └── CogniMax — Research Proposal final.pdf
│
├── cognimax_run/
│   ├── run1/                  # 5 Elo bands, 100 games/arm (Colab)
│   ├── run2/                  # 8 Elo bands, 100 games/arm (Colab)
│   ├── run3/                  # 8 Elo bands, 10 games/arm — quick validation
│   ├── run4/                  # 8 Elo bands, 100 games/arm — definitive run
│   ├── sweep1/                # Stage-1 OFAT parameter sweep (Elo 800)
│   └── sweep2/                # Stage-2 sweep with refined parameters
│
├── local_analysis/            # Local verification campaign (June 2026)
│   ├── analysis/              # Re-runnable analysis tools (hypothesis tests, CIs, etc.)
│   ├── validation/            # One-time engine parameter validation studies
│   └── out/                   # All outputs: FINDINGS.md, EVIDENCE_AUDIT.md,
│                              #   per-study CSVs, markdown reports, RUN3_DESIGN.md
│
└── experiments/               # Planned future runs
    ├── run5_topup_600_1000/   # Top-up 600 & 1000 Elo to n=600 for significance
    ├── run6_adaptive_lambda/  # Elo-scheduled RISK_FACTOR
    ├── run7_higher_elo/       # Extend to Elo 2200–2600
    └── run8_curated_openings/ # Tactically rich opening suite
```
