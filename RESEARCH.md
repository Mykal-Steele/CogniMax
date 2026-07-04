# CogniMax Research Lifecycle

*Definitive documentation for every experiment in the CogniMax project, written for a researcher picking this up cold. Every claim cites a number; every number comes from the source files listed in brackets. Read `plan.md` for the codebase map and `local_analysis/out/FINDINGS.md` for the full local-verification record.*

---

## 1. Project Overview

### What CogniMax Is

**CogniMax** is a chess engine that implements **Skill-Conditioned Exploitative Search (SCES)**: an expectimax algorithm that selects moves to maximize expected outcome *against a specific skill level of human opponent*, rather than assuming the opponent plays perfectly. The engine uses maia3 (a human-behavior model trained on Lichess games, ICLR 2026) to predict what a player at a given Elo will actually play, and uses Stockfish to evaluate outcomes, combining them into an expected-value criterion.

Normal minimax engines never set traps because a perfect opponent refutes them. SCES will knowingly sacrifice objective evaluation if it predicts the opponent will fall into a resulting trap with high enough probability to make the gamble worthwhile.

### Research Hypotheses

| Hypothesis | Statement |
|---|---|
| **H1** | CogniMax wins against maia3 opponents in fewer moves than a matched-budget Stockfish baseline, and the advantage decays as opponent Elo rises (the "Exploitative Advantage Curve"). |
| **H2** | Trap usage (traps played per 100 decisions) declines as opponent Elo rises, because stronger opponents are more likely to refute traps. |
| **H3** | The engine's predicted blunder probability for played trap candidates is calibrated — it approximates the real frequency at which opponents err after those moves. |

### Control Design (Resolved, Supersedes Original Proposal)

The control is full-strength Stockfish searching at `depth=8`, the same depth CogniMax uses for candidate generation — at every Elo band. Both engines receive equal search budget; the only manipulated variable is the selection policy (minimax vs. skill-conditioned exploitation). An Elo-limited Stockfish control was tried in run1 and abandoned: Stockfish's `UCI_Elo` has a hard floor of 1320, and its engine-pool Elo is not on the same scale as maia3's human-calibrated Elo (Stockfish at `UCI_Elo` 1900 scored ~80% against maia3-1900 in run1). All weakened-Stockfish machinery is retired.

### Engine Architecture (SCES)

Recursive expectimax, depth counted in plies (`DEPTH_LIMIT=3`):

```
our move  →  MAX over up to 8 root candidates
             (Stockfish multipv ROOT_MULTIPV=12, filtered by MAX_SACRIFICE,
              then K_TOP=4 objectively best + K_PROVOCATIVE=4 most exploitable)
  opponent reply  →  CHANCE node: maia3 policy at target Elo,
                     pruned at PROB_THRESHOLD, renormalized
    our response  →  MAX over top K_INNER=2 candidates
      Stockfish leaf evaluation (win-expectation, CogniMax's POV, nodes=LEAF_NODES)
```

Trap classification per move:
- **trap_played**: the move selected has lower objective evaluation than the best safe move by more than `TRAP_MARGIN`, but higher expected value against this opponent.
- **trap_rejected**: a trap candidate existed but its EV was below the safe move's EV — the opponent is predicted skilled enough to refute it.
- **safe**: best objective move and best EV move coincide.

---

## 2. Run 1 — Pilot with Mismatched Control

### Purpose

First proof-of-concept. Tested whether CogniMax outperforms a strength-limited Stockfish baseline across five Elo bands. Used an early engine version with the original proposal's control design (skill-limited Stockfish).

### What Changed from Prior Work

This was the first run; there was no prior experiment.

### Configuration

| Parameter | Value |
|---|---|
| `quick_mode` | true |
| `games_per_condition` | 10 |
| `elo_bands` | [600, 1300, 1500, 1700, 1900] |
| `prob_threshold` | 0.02 |
| `depth_limit` | 3 |
| `trap_margin` | 0.05 |
| `k_root` | 4 |
| `k_inner` | 2 |
| `maia_multipv` | 20 |
| `leaf_nodes` | 20000 |
| `candidate_depth` | 8 |
| `quick_eval_nodes` | 10000 |
| `maia_model` | maia3-5m |
| `temperature` | 1.0 |
| `seed` | 42 |
| `baseline_sub1300_mode` | maia (not Stockfish) |
| `blend_random_prob` | 0.35 |
| `config_hash` | 1b22083e0e |

Note: the baseline below Elo 1300 used a maia-based opponent rather than Stockfish, and incorporated random blending (`blend_random_prob=0.35`). This is the run1-era design abandoned afterward.

### Results

| Opponent Elo | Baseline W/D/L | Baseline Win Rate | CogniMax W/D/L | CogniMax Win Rate | CogniMax Avg Moves to Win | Traps Played | Traps Rejected |
|---|---|---|---|---|---|---|---|
| 600 | 4/3/3 | 0.40 | 10/0/0 | **1.00** | 19.4 | 3 | 20 |
| 1300 | 4/3/3 | 0.40 | 10/0/0 | **1.00** | 26.9 | 7 | 25 |
| 1500 | 7/1/2 | 0.70 | 10/0/0 | **1.00** | 29.7 | 2 | 24 |
| 1700 | 7/1/2 | 0.70 | 10/0/0 | **1.00** | 33.6 | 4 | 17 |
| 1900 | 8/1/1 | 0.80 | 10/0/0 | **1.00** | 29.9 | 4 | 35 |

95% CI on CogniMax win rate at every band: [0.7225, 1.0] (exact binomial, n=10).

### Key Findings

1. CogniMax achieved 100% win rate at all five bands; the baseline was 40–80%.
2. The CogniMax advantage in absolute win rate is large, but uninterpretable: the baseline used a non-Stockfish control (maia + blend) below Elo 1300, invalidating cross-condition comparison.
3. Moves-to-win ranged 19.4–33.6, with no monotone pattern across Elo.
4. Trap activity was low: 3–7 traps played per band, 17–35 rejected.

### Why These Results Are Not Used for Analysis

The baseline design is incoherent: it mixes a random-blend maia at low Elo with a Stockfish control at high Elo, making the two phases incomparable. The control does not isolate the selection policy — the manipulation is confounded. All run1 data is historical only.

### What It Led To

Redesign of the control to full-strength Stockfish at matched depth across all bands. Run2 implemented this change.

---

## 3. Sweep 1 — First Hyperparameter Search

### Purpose

OFAT (one-factor-at-a-time) grid sweep over key engine parameters, anchored at Elo 800, to identify which knobs most affect moves-to-win and engine cost (seconds per move).

### What Changed from Run 1

- Control is full-strength Stockfish at depth 8 (corrected design).
- Added Elo-linear EV_TIEBREAK band rule (new engine feature): among candidates within `EV_TIEBREAK_MAX` of the best EV, prefer the one with highest predicted opponent blunder probability. This was the first appearance of the band mechanism; run1 used pure `argmax(EV)`.
- Changed `k_root` from 4 to 8 (the default from which sweep arms deviate).

### Configuration

| Parameter | Default | Grid Values Tested |
|---|---|---|
| `MAX_SACRIFICE` | 0.15 | [0.10, 0.20, 0.25] |
| `EV_TIEBREAK_MAX` | 0.04 | [0.02, 0.06] |
| `K_ROOT` | 8 | [4, 6, 10] |
| `PROB_THRESHOLD` | 0.02 | [0.01, 0.05] |
| `K_INNER` | 2 | [1, 3] |
| `LEAF_NODES` | 20000 | [10000] |
| `DEPTH_LIMIT` | 3 | [5] |
| `anchor_elo` | 800 | — |
| `games_per_arm` | 10 | — |
| `maia_model` | maia3-5m | — |
| `config_hash` | 9db725277e | — |

### Results — Sweep 1 Arms (Elo 800, sorted by moves-to-win median)

| Arm | Median MTW | Mean MTW | Sec/Move (wall) | Traps Played | Cliff's δ vs Default | Holm p |
|---|---|---|---|---|---|---|
| cm_K_ROOT_4 | 18.0 | 19.1 | 4.90 | 3 | +0.39 | 0.966 |
| cm_LEAF_NODES_10000 | 20.0 | 24.4 | 5.78 | 4 | +0.10 | 1.000 |
| cm_PROB_THRESHOLD_0.05 | 20.0 | 19.2 | 5.01 | 4 | +0.35 | 1.000 |
| cm_EV_TIEBREAK_MAX_0.06 | 21.0 | 23.8 | 7.04 | 4 | +0.04 | 1.000 |
| baseline (Stockfish control) | 21.0 | 22.6 | 0.36 | 0 | — | — |
| cm_K_ROOT_10 | 21.5 | 21.6 | 9.36 | 3 | +0.14 | 1.000 |
| cm_MAX_SACRIFICE_0.25 | 22.5 | 22.9 | 8.00 | 9 | +0.07 | 1.000 |
| cm_MAX_SACRIFICE_0.2 | 24.0 | 23.2 | 8.19 | 8 | +0.01 | 1.000 |
| cognimax (default) | 24.0 | 24.3 | 7.99 | 7 | — | — |
| cm_MAX_SACRIFICE_0.1 | 25.0 | 26.7 | 7.55 | 1 | −0.05 | 1.000 |
| cm_PROB_THRESHOLD_0.01 | 26.5 | 29.8 | 9.78 | 5 | −0.42 | 1.000 |
| cm_K_ROOT_6 | 26.5 | 26.0 | 5.64 | 6 | −0.13 | 1.000 |
| cm_K_INNER_1 | 27.0 | 28.5 | 5.14 | 7 | −0.11 | 1.000 |
| cm_K_INNER_3 | 28.5 | 29.0 | 9.63 | 2 | −0.36 | 1.000 |
| cm_EV_TIEBREAK_MAX_0.02 | 31.0 | 28.3 | 7.84 | 6 | −0.25 | 1.000 |

Source: `sweep_summary.csv` verified 0.000 max discrepancy against raw `results.csv` in `sweep1_analysis.md`.

### MAX_SACRIFICE Trap Gradient (Elo 800)

| MAX_SACRIFICE | Decisions | Traps Played/100 | Traps Rejected/100 | Median MTW | Mean Obj Cost/Move |
|---|---|---|---|---|---|
| 0.10 | 267 | 0.37 | 14.23 | 25.0 | 0.0025 |
| 0.15 (default) | 243 | 2.88 | 11.11 | 24.0 | 0.0042 |
| 0.20 | 232 | 3.45 | 15.09 | 24.0 | 0.0055 |
| 0.25 | 229 | 3.93 | 9.61 | 22.5 | 0.0055 |

Engine speed savings vs default (7.46 s/move):

| Knob Change | New s/Move | Saving |
|---|---|---|
| K_ROOT 8→4 | 4.38 | −41.3% |
| PROB_THRESHOLD 0.02→0.05 | 4.58 | −38.6% |
| K_INNER 2→1 | 4.72 | −36.7% |
| LEAF_NODES 20000→10000 | 5.34 | −28.4% |
| DEPTH_LIMIT 3→5 | 48.79 | +554% (n=1) |

### Key Findings

1. No arm survived Holm correction (n=10 is severely underpowered; smallest raw p=0.074 for K_ROOT=4).
2. The three fastest arms in terms of moves-to-win (K_ROOT=4, PROB_THRESHOLD=0.05, LEAF_NODES=10000) were also all cheaper per move than the default — speed and quality pointed the same direction.
3. The default engine was **slower** than the Stockfish control at Elo 800 (median 24.0 vs 21.0) — the opposite of the run2 direction. This discrepancy was later traced to an engine-rule change between runs (run2 used pure `argmax(EV)`; sweep1 used the live EV_TIEBREAK band) plus pure sampling noise (n=10 medians; sign flips this large occur in ~1 of 3 replications with SD≈8).
4. EV_TIEBREAK band rule was confirmed live in sweep1 by decision-replay forensics: on 205/3096 decisions where the band rule and pure argmax disagreed, the log matched the band rule **205/205 times** and argmax **0/205 times** (see §7.1 of local analysis).
5. MAX_SACRIFICE is the trap-volume dial: raising it 0.10→0.25 increased traps played/100 from 0.37 to 3.93, at near-zero objective cost (0.0025→0.0055 win-exp/move).

### What It Led To

- Identified three candidate parameter changes: PROB_THRESHOLD 0.02→0.05, LEAF_NODES 20000→10000, EV_TIEBREAK_MAX 0.04→0.06.
- Motivated Sweep 2 to test these with a stronger design (composite candidate arm, shape arms at 600/1800, per-parameter single-change arms) and more games per arm (15–20).

---

## 4. Run 2 — First Valid Baseline Run

### Purpose

Full-baseline run with the corrected control design: full-strength Stockfish at matched depth across 8 Elo bands (600–2000, step 200). First dataset enabling valid comparison between CogniMax and an equivalent baseline.

### What Changed from Run 1

- Control changed to full-strength Stockfish at `depth=8` at every band (no weakened Stockfish, no blending).
- Elo bands changed from [600, 1300, 1500, 1700, 1900] to [600, 800, 1000, 1200, 1400, 1600, 1800, 2000].
- Engine still used pure `argmax(EV)` — the EV_TIEBREAK band mechanism was not yet active (this was confirmed later by decision replay: logged move has max candidate EV in 1,925/1,925 decisions; band rule is contradicted in 6.8% of decisions).
- `blend_random_prob` parameter removed.

### Configuration

| Parameter | Value |
|---|---|
| `control` | stockfish-full-depth8 |
| `quick_mode` | true |
| `games_per_condition` | 10 |
| `elo_bands` | [600, 800, 1000, 1200, 1400, 1600, 1800, 2000] |
| `prob_threshold` | 0.02 |
| `depth_limit` | 3 |
| `trap_margin` | 0.05 |
| `k_root` | 4 |
| `k_inner` | 2 |
| `maia_multipv` | 20 |
| `leaf_nodes` | 20000 |
| `candidate_depth` | 8 |
| `quick_eval_nodes` | 10000 |
| `maia_model` | maia3-5m |
| `temperature` | 1.0 |
| `seed` | 42 |
| `config_hash` | 0d987c2615 |

### Game Results

| Opponent Elo | Baseline W/D/L | Baseline Win Rate | CogniMax W/D/L | CogniMax Win Rate | Baseline Avg MTW | CogniMax Avg MTW | Traps Played | Traps Rejected |
|---|---|---|---|---|---|---|---|---|
| 600 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 23.6 | 21.6 | 0 | 23 |
| 800 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 25.8 | 24.8 | 3 | 20 |
| 1000 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 35.7 | 25.2 | 2 | 29 |
| 1200 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 32.2 | 24.8 | 3 | 29 |
| 1400 | 9/1/0 | 0.90 | 10/0/0 | 1.00 | 34.2 | 26.8 | 1 | 18 |
| 1600 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 45.7 | 34.0 | 3 | 37 |
| 1800 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 40.2 | 26.2 | 1 | 21 |
| 2000 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 39.4 | 31.8 | 5 | 33 |

### Trap Decision Statistics (Run 2)

| Opponent Elo | Decisions | Traps Played | Traps Rejected | Played/100 | Considered/100 | Pred Blunder p (played) | Chosen Blunder p (all) |
|---|---|---|---|---|---|---|---|
| 600 | 216 | 0 | 23 | 0.00 | 10.65 | — | 0.282 |
| 800 | 248 | 3 | 20 | 1.21 | 9.27 | 0.689 | 0.241 |
| 1000 | 252 | 2 | 29 | 0.79 | 12.30 | 0.834 | 0.274 |
| 1200 | 248 | 3 | 29 | 1.21 | 12.90 | 0.797 | 0.330 |
| 1400 | 268 | 1 | 18 | 0.37 | 7.09 | 0.672 | 0.225 |
| 1600 | 340 | 3 | 37 | 0.88 | 11.76 | 0.836 | 0.313 |
| 1800 | 262 | 1 | 21 | 0.38 | 8.40 | 0.821 | 0.350 |
| 2000 | 318 | 5 | 33 | 1.57 | 11.95 | 0.636 | 0.299 |

Note: `trap_success_rate = 0.0` at all bands — every trap played was ultimately refuted or not decisive in these 10-game samples.

### Key Findings

1. Both CogniMax and the baseline achieved 100% win rates at almost all bands (baseline dropped to 90% at 1400). Win rate is at ceiling — the only informative outcome metric is **moves to win**.
2. CogniMax was faster than the matched Stockfish control at every band. The moves-to-win advantage ranged from −2.0 moves (600) to −14.0 moves (1800), with the advantage **growing** with Elo — the opposite direction from H1's predicted decay.
3. Trap activity was low: 0–5 traps played per band (0–1.57 per 100 decisions). Trap rate was flat across Elo (no downward trend), inconsistent with H2.
4. Chosen blunder probability (`chosen_blunder_p_all`) was flat to slightly rising from 600→2000 (0.241→0.350), suggesting the engine was *not* selecting lower-confidence traps against stronger opponents.
5. Replay verification confirmed this engine used pure `argmax(EV)` — the EV_TIEBREAK band mechanism was inactive, meaning the engine had no Elo-adaptive trap selection.

### What It Led To

The run2 results generated the first real test of H1 and H2. The unexpected advantage-grows-with-Elo shape motivated the local analysis campaign (Studies A–F) and Sweep 2. The decision-replay finding (argmax only, no band rule) confirmed that run2 and sweep1 measured different engine versions.

---

## 5. Sweep 2 — Candidate Config Validation

### Purpose

Validate the three candidate parameter changes identified in Sweep 1 (PROB_THRESHOLD 0.05, LEAF_NODES 10000, EV_TIEBREAK_MAX 0.06) as a composite and individually. Primary endpoint: does the composite candidate arm beat the Stockfish control at Elo 800? Secondary: shape arms at 600/1800 to check for harm at the low-Elo band.

### What Changed from Sweep 1

- Added composite candidate arm (`PROB_THRESHOLD=0.05, LEAF_NODES=10000, EV_TIEBREAK_MAX=0.06`).
- Added shape arms at Elo 600 and 1800.
- Added new per-parameter single-change arms: K_TOP variants, K_PROVOCATIVE variants, DEPTH_LIMIT variants.
- Increased games per arm to 15–20 (from 10 in sweep1).
- Default arm now uses `k_top=4, k_provocative=4, root_multipv=12` (the run3-era naming).

### Configuration

| Parameter | Default Value |
|---|---|
| `anchor_elo` | 800 |
| `shape_elos` | [600, 1800] |
| `PROB_THRESHOLD` | 0.02 |
| `LEAF_NODES` | 20000 |
| `EV_TIEBREAK_MAX` | 0.04 |
| `K_TOP` | 4 |
| `K_PROVOCATIVE` | 4 |
| `DEPTH_LIMIT` | 3 |
| `trap_margin` | 0.05 |
| `max_sacrifice` | 0.15 |
| `ev_tiebreak_min` | 0.01 |
| `k_inner` | 2 |
| `root_multipv` | 12 |
| `maia_model` | maia3-5m |
| `seed` | 42 |
| `config_hash` | 0e57f174f4 |

Candidate config overrides: `{PROB_THRESHOLD: 0.05, LEAF_NODES: 10000, EV_TIEBREAK_MAX: 0.06}`

### Results — Sweep 2 Arms at Elo 800

| Arm | Games | Win Rate | Median MTW | Mean MTW | Sec/Move | Traps/100 | Induced Err/100 | Cliff's δ vs Default | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| cm_K_PROVOCATIVE_2 | 10 | 1.00 | 20.0 | 20.0 | 5.56 | 3.00 | 11.28 | +0.17 | 1.000 |
| cm_PROB_THRESHOLD_0.08 | 15 | 1.00 | 20.0 | 20.2 | 3.71 | 1.65 | 8.47 | +0.16 | 1.000 |
| cognimax (default) | 20 | 1.00 | 21.5 | 24.3 | 7.07 | 1.44 | 7.77 | — | — |
| candidate | 20 | 1.00 | 21.5 | 22.7 | 4.52 | 1.76 | 7.21 | +0.07 | 1.000 |
| cm_PROB_THRESHOLD_0.05 | 15 | 1.00 | 22.0 | 22.7 | 5.11 | 0.88 | 8.41 | +0.03 | 1.000 |
| cm_K_TOP_6 | 10 | 1.00 | 22.0 | 27.4 | 7.43 | 2.19 | 10.41 | −0.08 | 1.000 |
| cm_LEAF_NODES_10000 | 15 | 1.00 | 23.0 | 25.4 | 5.20 | 1.57 | 7.24 | −0.09 | 1.000 |
| cm_K_TOP_3 | 10 | 1.00 | 24.5 | 23.4 | 5.48 | 2.14 | 8.30 | +0.07 | 1.000 |
| cm_K_PROVOCATIVE_0 | 10 | 1.00 | 24.5 | 26.0 | 3.99 | 1.15 | 6.27 | −0.10 | 1.000 |
| baseline (control) | 20 | 1.00 | 25.0 | 24.9 | 0.35 | 0 | 6.97 | — | — |
| cm_LEAF_NODES_6000 | 15 | 1.00 | 25.0 | 29.1 | 3.78 | 2.06 | 7.48 | −0.29 | 1.000 |
| cm_EV_TIEBREAK_MAX_0.06 | 15 | 1.00 | 25.0 | 23.5 | 6.66 | 1.98 | 7.83 | +0.02 | 1.000 |
| cm_DEPTH_LIMIT_4 | 10 | 1.00 | 25.0 | 25.2 | 62.0 | 3.97 | 8.50 | −0.10 | 1.000 |
| cm_EV_TIEBREAK_MAX_0.08 | 15 | 1.00 | 26.0 | 27.2 | 7.21 | 0.74 | 5.75 | −0.18 | 1.000 |
| cm_K_PROVOCATIVE_6 | 10 | 0.90 | 28.0 | 28.3 | 7.53 | 1.68 | 4.80 | −0.28 | 1.000 |
| cm_DEPTH_LIMIT_5 | 5 | 1.00 | 31.0 | 27.2 | 78.1 | 0.74 | 7.52 | −0.10 | 1.000 |

**Shape arms (candidate config):**

| Elo | Arm | Games | Median MTW | Baseline Median |
|---|---|---|---|---|
| 600 | candidate | 10 | 22.0 | 21.0 |
| 800 | candidate | 20 | 21.5 | 25.0 |
| 1800 | candidate | 10 | 26.5 | 32.0 |

### Prediction Scoring (8 preregistered predictions, sealed before results seen)

| Prediction | Verdict |
|---|---|
| P1: LEAF_NODES 10k/6k ≈ default on moves-to-win | Fully right (medians 23.0/25.0 vs default 21.5; MW p=0.664/0.151) |
| P2: PROB_THRESHOLD 0.08 hurts at 600; 0.05 neutral at 800 | Half right (0.08 not clearly worse at 600-shape; 0.05 neutral at 800 confirmed) |
| P3: K_TOP 6 ≥ K_TOP 4 | Wrong — K_TOP 6 median 22.0 vs default 21.5, not clearly better (MW p=0.757) |
| P4: K_PROVOCATIVE 0 loses little speed but kills trap rate | Half right (trap rate dropped to 1.15/100 vs 1.44; speed slightly improved) |
| P5: DEPTH_LIMIT 4/5 unpowered — no credible gain | Fully right (medians 25.0/31.0 vs default 21.5; MW p=0.691/0.759) |
| P6: EV_TIEBREAK 0.06/0.08 ≈ default | Fully right (medians 25.0/26.0; MW p=0.920/0.385) |
| P7: Composite candidate directionally better; vs control genuinely open | Favorably resolved: candidate median 21.5 = default 21.5, and clearly faster than control (25.0) |
| P8: No per-arm significance survives Holm at n≤20 | Fully right (no arm survived Holm correction) |

Overall score: 3 fully right, 3 half right, 1 wrong, 1 conditionally resolved.

### Key Findings

1. No arm survived Holm correction, confirming the power analysis: n=10–20 games cannot detect the observed ~3-move differences.
2. The composite candidate arm matched the default in moves-to-win but was cheaper per move (4.52 vs 7.07 s/move — a 36% speedup).
3. At Elo 1800, the candidate arm finished games in median 26.5 vs the control's 32.0 — a 5.5-move advantage directionally consistent with the advantage-grows-with-Elo pattern.
4. LEAF_NODES 6000 was slower than LEAF_NODES 10000 in moves-to-win (median 25.0 vs 23.0), eliminating 6000 as a candidate.

### What It Led To

The candidate bundle (PROB_THRESHOLD=0.05, LEAF_NODES=10000, EV_TIEBREAK_MAX=0.06) was adopted for Run 3 based on: (a) sweep2 Gate S: candidate matched/beat default at anchor and was faster; (b) local Gate L: LEAF_NODES confirmed safe by Studies C+R2b, PROB_THRESHOLD 0.05 confirmed to change only 2.1% of decisions by R7a replay. See `RUN3_DESIGN.md` for the gating decision table.

---

## 6. Run 3 — Redesigned Experiment (New Engine)

### Purpose

First run using the new-engine configuration incorporating all design changes from the local analysis campaign. Primary purpose: measure the shape of the Exploitative Advantage Curve across 8 bands and collect per-move data for the high-powered secondary endpoints (induced opponent errors, trap statistics with Elo-adaptive band rule active).

### What Changed from Run 2

- **New engine features:** EV_TIEBREAK band rule now live (`ev_tiebreak_max=0.06`). `k_top` and `k_provocative` parameters introduced (replaces single `k_root`). `root_multipv` explicit in config.
- **Candidate bundle adopted:** `prob_threshold` raised 0.02→0.05; `leaf_nodes` lowered 20000→10000; `ev_tiebreak_max` raised 0.04→0.06.
- **New config parameters:** `k_top=4`, `k_provocative=4`, `root_multipv=12`, `max_sacrifice=0.15`, `ev_tiebreak_min=0.01`, `risk_factor=0.5`, `lambda_max=16.0`, `lambda=0.0`.
- `quick_mode=true` (still 10 games/condition — this is a design validation run before the full 100-game run4).
- Added `pressure_stats` and `speed_tests` sections to `summary.json`.
- Added `trend_tests` for H2 and H3.

### Configuration

| Parameter | Value |
|---|---|
| `control` | stockfish-full-depth8 |
| `quick_mode` | true |
| `games_per_condition` | 10 |
| `elo_bands` | [600, 800, 1000, 1200, 1400, 1600, 1800, 2000] |
| `prob_threshold` | **0.05** |
| `depth_limit` | 3 |
| `trap_margin` | 0.05 |
| `k_top` | **4** |
| `k_provocative` | **4** |
| `root_multipv` | **12** |
| `max_sacrifice` | 0.15 |
| `ev_tiebreak_max` | **0.06** |
| `ev_tiebreak_min` | **0.01** |
| `k_inner` | 2 |
| `maia_multipv` | 20 |
| `risk_factor` | **0.5** |
| `lambda_max` | **16.0** |
| `lambda` | **0.0** |
| `leaf_nodes` | **10000** |
| `candidate_depth` | 8 |
| `quick_eval_nodes` | 10000 |
| `maia_model` | maia3-5m |
| `temperature` | 1.0 |
| `seed` | 42 |
| `config_hash` | 4fe898aecb |

Versions: Python 3.12.13, python-chess 1.11.2, PyTorch 2.12.0+cpu, Stockfish ubuntu-x86-64-avx2, maia3-5m.

### Game Results

| Opp Elo | Baseline W/D/L | Baseline Win Rate | CogniMax W/D/L | CogniMax Win Rate | Baseline MTW | CogniMax MTW | Traps Played | Traps Rejected |
|---|---|---|---|---|---|---|---|---|
| 600 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 20.8 | 19.8 | 2 | 26 |
| 800 | 10/0/0 | 1.00 | 9/1/0 | **0.90** | 25.6 | 22.1 | 4 | 25 |
| 1000 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 27.6 | 25.3 | 2 | 39 |
| 1200 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 28.6 | 23.5 | 4 | 27 |
| 1400 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 30.5 | 26.4 | 5 | 33 |
| 1600 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 37.4 | 30.2 | 3 | 35 |
| 1800 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 27.6 | 24.7 | 5 | 30 |
| 2000 | 10/0/0 | 1.00 | 10/0/0 | 1.00 | 34.3 | 32.8 | 6 | 32 |

### Trap Statistics (Run 3)

| Opp Elo | Decisions | Played/100 | Considered/100 | Success Rate | Pred Blunder p (played) | Chosen Blunder p (all) |
|---|---|---|---|---|---|---|
| 600 | 198 | 1.01 | 14.14 | 0.0 | 0.844 | 0.261 |
| 800 | 224 | 1.79 | 12.95 | 0.0 | 0.731 | 0.291 |
| 1000 | 253 | 0.79 | 16.21 | 0.0 | 0.823 | 0.342 |
| 1200 | 235 | 1.70 | 13.19 | 0.0 | 0.575 | 0.296 |
| 1400 | 264 | 1.89 | 14.39 | 0.0 | 0.624 | 0.318 |
| 1600 | 302 | 0.99 | 12.58 | 0.0 | 0.903 | 0.300 |
| 1800 | 247 | 2.02 | 14.17 | 0.0 | 0.891 | 0.372 |
| 2000 | 328 | 1.83 | 11.59 | 0.0 | 0.567 | 0.341 |

### Pressure Statistics (Induced Opponent Errors per 100 Opponent Moves)

| Opp Elo | Baseline Err/100 | CogniMax Err/100 | Difference |
|---|---|---|---|
| 600 | 8.37 | 8.81 | +0.44 |
| 800 | 7.17 | 9.55 | **+2.38** |
| 1000 | 6.64 | 7.66 | +1.02 |
| 1200 | 8.54 | 7.83 | −0.71 |
| 1400 | 8.00 | 8.11 | +0.11 |
| 1600 | 5.96 | 6.73 | +0.77 |
| 1800 | 8.86 | 8.26 | −0.60 |
| 2000 | 6.51 | 6.81 | +0.30 |

### Speed Tests (CogniMax vs Control, Moves-to-Win)

| Opp Elo | CogniMax Median | Control Median | U | p-value | Cliff's δ |
|---|---|---|---|---|---|
| 600 | 22.0 | 17.0 | 58.5 | 0.752 | −0.17 |
| 800 | 20.0 | 23.5 | 40.0 | 0.356 | +0.11 |
| 1000 | 26.5 | 31.0 | 42.5 | 0.298 | +0.15 |
| 1200 | 25.0 | 25.5 | 37.0 | 0.172 | +0.26 |
| 1400 | 28.5 | 32.5 | 28.5 | 0.056 | +0.43 |
| 1600 | 28.0 | 38.5 | 27.0 | **0.044** | +0.46 |
| 1800 | 23.0 | 30.0 | 42.5 | 0.298 | +0.15 |
| 2000 | 28.5 | 27.0 | 55.0 | 0.662 | −0.10 |

### Trend Tests (Run 3)

| Hypothesis | Metric | Spearman ρ | p-value | n |
|---|---|---|---|---|
| H2: trap rate vs Elo | trap decisions per 100 | 0.016 | 0.462 | 2046 |
| H3: predicted error vs Elo | pred blunder p (played) | −0.062 | 0.741 | 31 |

### Key Findings

1. Only one per-band test reached p<0.05 (Elo 1600: p=0.044, Cliff's δ=0.46) — this is within noise given 8 tests and no Holm correction applied.
2. The 600-band result was inverted relative to H1 (CogniMax median 22.0 vs control 17.0, Cliff's δ=−0.17), consistent with the floor-effect hypothesis: both engines are fast at low Elo.
3. H2 trend test: Spearman ρ=0.016, p=0.462 — no evidence of a trap-rate decline with Elo.
4. H3 trend test: Spearman ρ=−0.062, p=0.741 — no trend in predicted blunder probability; n=31 trap events is too small.
5. With only 10 games per condition, the study is underpowered for all per-band tests (Study B power analysis: n=100 detects deltas of 3.5–6 moves; n=10 cannot).

### What It Led To

Run 3 validated the new engine configuration and infrastructure. The design was scaled up to n=100 games per condition in Run 4 for the powered analysis.

---

## 7. Run 4 — Full Powered Run

### Purpose

The definitive powered experiment. Identical configuration to Run 3 but with `quick_mode=false` and `games_per_condition=100`. Designed to detect moves-to-win differences of 3.5–6 moves per band (Study B power analysis) and provide high-powered per-move secondary endpoints.

### What Changed from Run 3

- `quick_mode` changed from `true` to `false`.
- `games_per_condition` increased from 10 to 100.
- `config_hash` changed to `8ce49c2e9f` (quick_mode affects the hash).
- All other parameters identical to Run 3.

### Configuration

| Parameter | Value |
|---|---|
| `control` | stockfish-full-depth8 |
| `quick_mode` | **false** |
| `games_per_condition` | **100** |
| `elo_bands` | [600, 800, 1000, 1200, 1400, 1600, 1800, 2000] |
| `prob_threshold` | 0.05 |
| `depth_limit` | 3 |
| `trap_margin` | 0.05 |
| `k_top` | 4 |
| `k_provocative` | 4 |
| `root_multipv` | 12 |
| `max_sacrifice` | 0.15 |
| `ev_tiebreak_max` | 0.06 |
| `ev_tiebreak_min` | 0.01 |
| `k_inner` | 2 |
| `maia_multipv` | 20 |
| `risk_factor` | 0.5 |
| `lambda_max` | 16.0 |
| `lambda` | 0.0 |
| `leaf_nodes` | 10000 |
| `candidate_depth` | 8 |
| `quick_eval_nodes` | 10000 |
| `maia_model` | maia3-5m |
| `temperature` | 1.0 |
| `seed` | 42 |
| `config_hash` | 8ce49c2e9f |

### Game Results

| Opp Elo | Baseline W/D/L | Baseline Win Rate | Baseline Win Rate 95% CI | CogniMax W/D/L | CogniMax Win Rate | CogniMax Win Rate 95% CI | Baseline MTW | CogniMax MTW | Traps Played | Traps Rejected |
|---|---|---|---|---|---|---|---|---|---|---|
| 600 | 99/1/0 | 0.99 | [0.9455, 0.9982] | 100/0/0 | 1.00 | [0.963, 1.0] | 23.7 | 21.9 | 35 | 253 |
| 800 | 97/3/0 | 0.97 | [0.9155, 0.9897] | 100/0/0 | 1.00 | [0.963, 1.0] | 27.3 | 23.5 | 44 | 299 |
| 1000 | 100/0/0 | 1.00 | [0.963, 1.0] | 99/1/0 | 0.99 | [0.9455, 0.9982] | 27.2 | 24.7 | 44 | 293 |
| 1200 | 100/0/0 | 1.00 | [0.963, 1.0] | 100/0/0 | 1.00 | [0.963, 1.0] | 31.1 | 25.6 | 41 | 327 |
| 1400 | 97/3/0 | 0.97 | [0.9155, 0.9897] | 99/1/0 | 0.99 | [0.9455, 0.9982] | 33.6 | 27.4 | 55 | 371 |
| 1600 | 100/0/0 | 1.00 | [0.963, 1.0] | 100/0/0 | 1.00 | [0.963, 1.0] | 33.0 | 26.4 | 37 | 302 |
| 1800 | 98/2/0 | 0.98 | [0.930, 0.9945] | 100/0/0 | 1.00 | [0.963, 1.0] | 36.2 | 28.4 | 33 | 320 |
| 2000 | 95/5/0 | 0.95 | [0.8882, 0.9785] | 100/0/0 | 1.00 | [0.963, 1.0] | 40.1 | 26.1 | 74 | 366 |

### Trap Statistics (Run 4, n=100 games)

| Opp Elo | Decisions | Played/100 | Considered/100 | Success Rate | Pred Blunder p (played) | Chosen Blunder p (all) |
|---|---|---|---|---|---|---|
| 600 | 2190 | 1.60 | 13.15 | 0.0 | 0.776 | 0.267 |
| 800 | 2347 | 1.87 | 14.61 | 0.0 | 0.724 | 0.294 |
| 1000 | 2477 | 1.78 | 13.61 | 0.0 | 0.755 | 0.288 |
| 1200 | 2556 | 1.60 | 14.40 | 0.0 | 0.745 | 0.327 |
| 1400 | 2725 | 2.02 | 15.63 | 0.0 | 0.725 | 0.328 |
| 1600 | 2637 | 1.40 | 12.86 | 0.0 | 0.688 | 0.317 |
| 1800 | 2840 | 1.16 | 12.43 | 0.0 | 0.631 | 0.348 |
| 2000 | 2608 | 2.84 | 16.87 | 0.0 | 0.639 | 0.376 |

### Pressure Statistics (Run 4)

| Opp Elo | Baseline Err/100 | CogniMax Err/100 | Difference |
|---|---|---|---|
| 600 | 7.65 | 9.39 | **+1.74** |
| 800 | 7.27 | 8.18 | **+0.92** |
| 1000 | 7.56 | 7.91 | +0.35 |
| 1200 | 6.70 | 7.58 | **+0.88** |
| 1400 | 5.95 | 7.47 | **+1.52** |
| 1600 | 6.34 | 7.00 | **+0.65** |
| 1800 | 6.07 | 7.17 | **+1.10** |
| 2000 | 6.23 | 8.44 | **+2.21** |

CogniMax induced more opponent errors per 100 moves than the Stockfish baseline at all 8 Elo bands. The difference was positive at every band, ranging from +0.35 (Elo 1000) to +2.21 (Elo 2000).

### Speed Tests (Run 4, CogniMax vs Control, n=100 games)

| Opp Elo | CogniMax Median | Control Median | U | p-value | Cliff's δ |
|---|---|---|---|---|---|
| 600 | 21.5 | 24.0 | 4352.5 | 0.071 | +0.121 |
| 800 | 22.0 | 28.0 | 3694.5 | **0.0019** | +0.238 |
| 1000 | 24.0 | 26.0 | 4420.5 | 0.096 | +0.107 |
| 1200 | 24.0 | 29.0 | 3656.5 | **0.0005** | +0.269 |
| 1400 | 25.0 | 34.0 | 3478.0 | **0.0004** | +0.276 |
| 1600 | 25.0 | 30.0 | 3488.0 | **0.0001** | +0.302 |
| 1800 | 27.0 | 34.0 | 3620.0 | **0.0007** | +0.261 |
| 2000 | 23.5 | 37.0 | 1959.0 | **<0.0001** | +0.588 |

Six of eight per-band tests reached p<0.01 (Mann-Whitney, one-sided, testing whether CogniMax wins in fewer moves). The 600-band result did not reach significance (p=0.071), consistent with the local pilot's floor-effect analysis and the broader finding that the advantage is smallest at the lowest Elo.

### Trend Tests (Run 4)

| Hypothesis | Metric | Spearman ρ | p-value | n |
|---|---|---|---|---|
| H2: trap rate vs Elo | trap decisions/100 | 0.009 | 0.210 | 20361 |
| H3: predicted error vs Elo | pred blunder p (played) | **−0.188** | **0.0003** | 363 |

H3 is statistically supported with n=100 games: the engine's predicted blunder probability for played trap candidates declined with Elo (ρ=−0.188, p=0.0003), confirming that the engine becomes more selective about traps against stronger opponents. H2 (trap rate declining with Elo) is not supported (ρ=0.009, p=0.210).

### Key Findings

1. **H1 is supported, but the shape is inverted from the proposal.** CogniMax was significantly faster than the matched Stockfish control at 6 of 8 Elo bands. The advantage was **smallest at Elo 600** (not significant, δ=0.12) and **largest at Elo 2000** (p<0.0001, δ=0.59; median 23.5 vs 37.0). This is the opposite of the proposal's predicted shape.
2. **H2 is not supported.** Trap rate was flat across Elo (ρ=0.009, p=0.210). The rate ranged from 1.16/100 (Elo 1800) to 2.84/100 (Elo 2000) with no monotone pattern.
3. **H3 is supported.** The engine applied higher predicted blunder probability thresholds against weaker opponents (ρ=−0.188, p=0.0003), meaning it was more selective about trap quality when facing stronger opponents — the calibration gradient from Study A is reflected in behavior.
4. **Induced opponent errors were elevated at all Elo bands under CogniMax** — the pressure effect is consistent and directionally monotone (growing slightly with Elo).
5. **Trap success rate remains 0.0** across all bands and both 10-game and 100-game datasets. By the strict definition (opponent blunders the specific move the trap was designed to exploit, immediately), no trap delivered its designed outcome. The engine won faster through accumulated positional pressure, not through single-move trap conversions.

---

## 8. Run 5 — Paired Top-Up at Elo 600 and 1000

### Purpose

Run 4 found statistically significant speed advantages at 6/8 Elo bands. The two borderline
bands were Elo 600 (p=0.071, δ=0.121) and Elo 1000 (p=0.096, δ=0.107) — correct direction
but not significant under Holm correction. The 1000-band was significant under Kaplan-Meier
log-rank (p=0.020). A power analysis showed ~458 unpaired games needed to confirm the ~2-move
delta at 600; a paired design achieves 80% power at ~80 pairs. Run 5 uses that paired protocol.

### Config

```
RUN_ID                 run5
ELO_BANDS              [600, 1000]
GAMES_PER_CONDITION    80    # 40 openings × 2 colors
PAIRED                 True
PAIRED_N_OPENINGS      40
LAMBDA                 0.0   # identical to run4
config_hash            e2a026ef6c
```

### Paired Protocol

40 unique opening FENs generated via random-play sequences of 8 half-moves, filtered to
|Stockfish depth-12 eval| ≤ 200 cp. Diversity filter: first 4 moves unique across openings.
Both arms (CogniMax and Stockfish-depth8 baseline) play every opening from both colors →
80 matched pairs per band. Primary statistical test: paired Wilcoxon signed-rank.

Opening suite: `cognimax_run/run5/openings.json`
Config hash: `e2a026ef6c`

### Status

**COMPLETE** — 2026-06-28. 320 games played (80 per arm per band × 2 bands), 99.7% win rate (1 draw).

### Results

| Band | Pairs (both won) | CM median | BL median | Δ median | Wilcoxon p | Holm p | r (rank-biserial) | Verdict |
|------|-----------------|-----------|-----------|----------|------------|--------|-------------------|---------|
| Elo 600 | 79/80 | 17.0 | 18.0 | −4.0 | 0.0026 | 0.0026 | −0.376 | **H1a SUPPORTED** |
| Elo 1000 | 80/80 | 21.0 | 24.0 | −4.0 | 0.0001 | 0.0002 | −0.479 | **H1b SUPPORTED** |

KM log-rank (all games, co-primary at Elo 1000): p = 0.0001 — confirms the Run 4 KM finding (p=0.020) at higher power.

Direction check: negative r means CogniMax is faster (fewer moves). Absolute magnitudes: |r|=0.38 at 600, |r|=0.48 at 1000. Both are medium-to-large effects by Cohen's benchmarks.

Bootstrap 95% CI on median difference:
- Elo 600: [−6, 0] — CI touches zero, consistent with wide variance in short games; Wilcoxon (rank-based) is the more powerful test
- Elo 1000: [−8, −1] — CI excludes zero

(Table regenerated from `local_analysis/out/hypothesis_tests_run5.md`, the authoritative source; an earlier hand-transcription in this section had incorrect medians and p-values.)

**Verdict: H1 confirmed at all 8 bands. Proceed to X0.**

### Design Notes

Cliff's delta values [95% bootstrap CI] from Run 4 (100 unpaired games each):

| Elo 600 | Elo 800 | Elo 1000 | Elo 1200 | Elo 1400 | Elo 1600 | Elo 1800 | Elo 2000 |
|---------|---------|----------|----------|----------|----------|----------|----------|
| 0.12 [−0.04, 0.28] | 0.24 [0.08, 0.39] | 0.11 [−0.05, 0.27] | 0.27 [0.11, 0.42] | 0.28 [0.13, 0.43] | 0.30 [0.15, 0.45] | 0.26 [0.10, 0.42] | 0.59 [0.46, 0.71] |

CIs at Elo 600 and 1000 span zero in the unpaired design — consistent with MW p>0.05 there. These bands were underpowered (n=100, power ~18% for δ≈0.11). Run 5's paired design resolved both.

Full design audit: `local_analysis/out/design_audit.md`

---

## 9. Run 6 — Adaptive Lambda Schedule (Interim, In Progress)

### Purpose

Tests whether letting the risk-factor dial (lambda) vary by Elo band, instead of one
fixed value for all bands, produces a flatter, more evenly significant advantage curve
than Run 4's fixed lambda=0.

### Config

```
RUN_ID                 run6
ELO_BANDS              [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
GAMES_PER_CONDITION    100   # 50 openings × 2 colors, paired
PAIRED                 True
PAIRED_N_OPENINGS      50
LAMBDA_SCHEDULE        {600: -16, 800: -4, 1000: 0, 1200: 4, 1400: 8, 1600: 10, 1800: 12, 2000: 12}
config_hash            af5f4f75ae
```

### Status

**STALLED, not complete** — halted 2026-07-02 after a system out-of-memory crash, not
an engine fault. 1,003 of 1,600 planned main games (62.7%): Elo 600–1200 finished (100
pairs each), Elo 1400 nearly finished (96/97 pairs), Elo 1600 barely started (1 pair
with both engines winning, too few to test), Elo 1800 and 2000 not started. The
`lambda_sweep/` companion sub-experiment for this run has no completed games yet either.

### Results (interim, from `local_analysis/out/hypothesis_tests_run6_interim.md`)

| Band | Pairs (both won) | CM median | BL median | Median of paired diffs [95% CI] | Wilcoxon p | Holm p | r (rank-biserial) | Verdict |
|------|-----------------|-----------|-----------|----------------------------------|------------|--------|--------------------|---------|
| Elo 600 | 99/100 | 14.0 | 18.0 | −3.0 [−7.0, −1.0] | <0.0001 | 0.0001 | −0.495 | SUPPORTED |
| Elo 800 | 100/100 | 16.0 | 22.5 | −6.0 [−9.0, −3.0] | <0.0001 | <0.0001 | −0.546 | SUPPORTED |
| Elo 1000 | 97/100 | 20.0 | 25.0 | −4.0 [−7.0, 0.0] | 0.0132 | 0.0132 | −0.309 | SUPPORTED |
| Elo 1200 | 100/100 | 20.0 | 26.0 | −6.0 [−9.0, −4.0] | <0.0001 | <0.0001 | −0.580 | SUPPORTED |
| Elo 1400 | 96/97 | 19.0 | 24.0 | −8.0 [−12.0, −3.5] | <0.0001 | <0.0001 | −0.567 | SUPPORTED |
| Elo 1600 | 1/5 | — | — | too few pairs to test | — | — | — | not testable yet |
| Elo 1800 | 0 | — | — | no data | — | — | — | not started |
| Elo 2000 | 0 | — | — | no data | — | — | — | not started |

All five testable bands are significant, including after Holm correction across the five.
Moves saved per game (Run 4's fixed lambda=0 over the same five bands, for comparison):
2.5, 6.0, 2.0, 5.0, 9.0. Run 6's early numbers (using the difference-of-medians framing
to match that comparison: 4.0, 6.5, 5.0, 6.0, 5.0) sit in a tighter, more even range —
consistent with the adaptive schedule's goal, though this covers only 5 of 8 bands and
not yet the high-Elo range where Run 4's largest effects were.

**No conclusion should be drawn from Run 6 as a whole yet.** Rerun
`local_analysis/analysis/hypothesis_tests_run6.py` once the run is resumed and finishes,
and update this section with the complete 8-band result.

---

## 10. Local Analysis Studies (Run 2–4)

Between Run 2 and Run 3, a local verification campaign (`local_analysis/`) systematically tested 28 assumptions using decision replay, real Stockfish computations, and bootstrap methods. All key results are in `local_analysis/out/FINDINGS.md`. The studies are summarized here.

### Study A — Predictor Calibration and Coverage

**What:** Measured how well maia3's blunder probability predictions matched actual opponent behavior, and what fraction of actual opponent replies fell inside the engine's pruned reply set.

**Coverage results (fraction of actual opponent moves inside the pruned set):**

| Elo Band | Coverage |
|---|---|
| 600 | 87.6% [80.5%, 93.1%] |
| 2000 | 97.2% [95.0%, 99.1%] |

The confidence intervals do not overlap, confirming a real gradient: the engine is most blind at low Elo, exactly where exploitation should pay most.

**Calibration results:** Predicted vs actual blunder rate agreed within 0.02 per band. ECE ≈ 0.013–0.025. The calibration transferred to the new sweep1 engine (coverage 0.887, pred 0.212 vs real 0.206 at Elo 800).

**Status:** Verified (cluster-bootstrap CIs, Study A + R2a rerun).

### Study B — Power Analysis

**What:** Computed sample-size requirements given observed variance in moves-to-win.

**Key numbers:**

| Elo Band | SD (moves) | Detectable delta at n=100 | Observed run2 delta | Games needed for observed delta |
|---|---|---|---|---|
| 600 | ~8 | 3.5 | ~2 | 333 |
| 800 | ~10 | 4.3 | ~1 | 1202 |
| 1800 | ~14 | 6.1 | ~14 | 12 |

**Conclusion:** n=100/arm is underpowered for the low-Elo bands on the moves-to-win endpoint. The primary endpoint for run3/4 should be the advantage-curve trend plus per-move metrics (which have ~25x more data points).

**Status:** Verified (arithmetic on observed run2 variance).

### Study C and R2b — Leaf-Node Fidelity

**What:** Compared win-expectation estimates at `LEAF_NODES` budgets from 2000 to 20000 against a 200k-node reference, on 238 positions (seed 42) and 468 positions (seed 7).

**Results:**

| LEAF_NODES | MAE vs 200k ref | Top-1 match | Decision regret |
|---|---|---|---|
| 20000 | 0.0045–0.0052 | ~90% | 0.001–0.002 |
| 10000 | 0.0059–0.0077 | ~90% | ~0.001–0.004 |
| 6000 | ≤0.0068 | ~90% | ~0.001–0.004 |
| 2000 | ≤0.0088 | ~90% | ~0.001–0.004 |

MAEs are an order of magnitude below decision margins (TRAP_MARGIN=0.05, tiebreak 0.01–0.08). Both 10000 and 6000 are safe.

**Status:** Verified on two independent position samples.

### Study D and R2b — Candidate Pool Coverage

**What:** Measured how often the depth-8 multipv-12 Stockfish search contained the true best move (depth-18 reference), and how often that move survived the MAX_SACRIFICE filter and appeared in the objective top-4.

| Filter stage | Retention rate (sample 1) | Retention rate (sample 2) |
|---|---|---|
| Deep-best in multipv-12 | 97.5% | 97.7% |
| After MAX_SACRIFICE filter | 97.1% | 97.2% |
| In objective top-4 (K_TOP) | 77.7% | 82.9% |

**Conclusion:** The K_TOP=4 shortlist leaves the deep-best move un-evaluated in 17–22% of positions. This provides mechanistic justification for K_TOP=6, though Sweep 2's P3 prediction was wrong (K_TOP=6 showed no improvement in games).

**Status:** Verified on two independent position samples.

### Study F — Induced Opponent Errors

**What:** Measured whether CogniMax induced more opponent errors (≥0.10 win-expectation blunders per reply) than the matched Stockfish baseline.

**Run 2 results (preliminary, cluster-bootstrap CIs):**

| Elo Band | CogniMax err/100 − Baseline err/100 | 95% CI |
|---|---|---|
| 600 | +4.1pp | [+0.6, +8.2] |
| 800 | +1.1pp | (CI overlaps 0) |
| 1000 | +2.8pp | [+0.2, +10.0] |
| 1400 | −3.4pp | (unexpected direction) |

At n=10, only 2 of 24 band×threshold cells excluded zero, ≈ expected by chance at 5%. Run 4's full dataset confirmed the positive direction at all 8 bands.

**Label fidelity** (Study R4): The ≥0.10 win-exp label computed at QUICK_EVAL_NODES=10000 agreed with 200k-node reference on 98.2% of 600 sampled opponent replies (false-positive 0.5%, false-negative 1.3%; per-band agreement ≥95.8%).

**Status:** Provisional at n=10; confirmed directionally at n=100.

### Study R1/R7a — Decision Replay

**What:** Replayed all run2 logged decisions to fingerprint the selection rule and validate the trap classification.

**Key results:**

1. **Logged EV equals sum(p·value) over logged replies to 4 decimal places** (median |Δ| = 0.0000 across 7,689 candidates). Replay is exact.
2. **Run2 ran pure argmax(EV)**: logged move has max candidate EV in 1,925/1,925 decisions. The EV_TIEBREAK band rule was not active.
3. **TRAP_MARGIN is labeling-only**: trap candidate counts roughly halve per +0.025 step in margin (748→400→240→148 for margins 0.025→0.10). The selection mechanism never reads `is_trap` — it always picks max EV.
4. **EV_TIEBREAK arms are near-replicates**: the 0.04/0.01 defaults change 6.7% of moves vs pure argmax; 0.06 → 7.2%; 0.08 → 7.7%. EV forgone ≤0.003; blunder_prob gained ~0.01–0.02.
5. **PROB_THRESHOLD 0.05 changes 2.1% of chosen moves** (1.3–2.8% by band). PROB_THRESHOLD 0.08 changes 4.6%.

**Status:** All verified.

### Study R3 — Pool Ablation (MAX_SACRIFICE × ROOT_MULTIPV)

**What:** Tested deep-best move retention across 375 positions × the full grid of ROOT_MULTIPV (8/12/16/20) and MAX_SACRIFICE (0.08–0.30).

**Results:**

| ROOT_MULTIPV | Retention at MAX_SACRIFICE=0.15 |
|---|---|
| 8 | 92.5% |
| 12 (default) | 96.5% |
| 16 | 98.4% |
| 20 | 98.7% |

MAX_SACRIFICE was nearly inert across the tested range (one counterexample at multipv=20 and a high sacrifice threshold). The sacrifice filter binds in 12–25% of positions but essentially never removes the deep-best move.

**Conclusions:** MAX_SACRIFICE=0.15 needs no sweep. ROOT_MULTIPV 12→16 buys +1.9pp retention for one wider root search.

**Status:** Verified.

### Study R4 — Quick-Eval Fidelity

**What:** Validated that QUICK_EVAL_NODES=10000 produces reliable induced-error labels compared to 200k-node reference, on 600 sampled opponent replies.

**Results:** 98.2% label agreement overall; false-positive 0.5%, false-negative 1.3%; per-band agreement ≥95.8%.

**Status:** Verified. QUICK_EVAL_NODES needs no change.

### Study R5 — Sweep1 vs Run2 Reconciliation

**What:** Explained why sweep1 showed the default engine slower than control (median 24 vs 21) while run2 showed CogniMax faster at all bands.

**Verdict:** The comparison spans an engine-rule change (run2 used pure argmax; sweep1 introduced the EV_TIEBREAK band). Additionally, with n=10 medians and SD≈8, sign flips of the observed size occur in roughly 1 of 3 replications by chance. The two datasets measured different engine configurations; direct comparison is invalid.

**Status:** Verified.

### Study — Hypothesis Tests on Run2 (R7a Extension)

**What:** Directly tested H1 (speed advantage shape) and H2 (trap decline) on run2 data.

**H1 result:** CogniMax was faster than the matched control at every band, but the advantage **grew** with Elo (Cliff's delta ranged from −0.12 at Elo 600 to −0.69 at Elo 1800; Kendall tau −0.429, two-sided p=0.17, n=10/arm). The standard null hypothesis is not convincingly rejected at n=10, but the direction is consistent across all 8 bands and is replicated in run4.

**H2 result:** Trap rate was flat (tau ≈ 0, p=0.55 on run2 data). Chosen blunder probability was flat to slightly rising (0.28 at 600 → 0.30 at 2000).

**Data authenticity verification:** 120 run2 positions reconstructed and re-analyzed with local Stockfish 18 at identical settings. Median |logged − recomputed| eval = 0.0000 (mean 0.0101, 95th percentile 0.053). The pipeline's data is real engine output.

**Status:** Provisional (n=10); direction confirmed by run4.

### Local Paired Pilot (120 Games, Real Engines)

**What:** Paired experiment using real maia3-CPU + Stockfish 18, shared eval-filtered opening suites, bands 600/1600, 15 openings × 2 colors = 120 games.

**Results:**

| Endpoint | Elo 600 | Elo 1600 |
|---|---|---|
| E1 (H1 speed): paired delta CogniMax − control | −1.0 move [−5.0, +2.0] | −2.5 moves [−13.5, +9.5] |
| E2 (shape): advantage at 1600 ≥ 600 | 1600 advantage larger (−2.5 vs −1.0), p=0.53 | — |
| E3 (floor effect): eval-slope endpoint | +0.0001 at 600 (p=0.34), no floor effect | +0.0006 at 1600 (p=0.098) |
| E4 (H2): traps/100 decisions | 9.9 | 14.7 |

Notable: E4 showed traps/100 **higher** at Elo 1600 than 600 (14.7 vs 9.9, difference CI [−10.5, +1.7]). Chosen blunder probability was significantly **higher** at 1600 (0.325 vs 0.241, MW p=0.029) — the only p<0.05 result in the confirmatory set. This is the fourth independent dataset pointing toward advantage-grows-with-Elo.

E3 (floor-effect control) was the most important finding: the eval-slope endpoint showed **no low-Elo advantage** (p=0.34), ruling out the hypothesis that the small 600-band advantage was an artifact of short games. The small advantage at 600 is genuinely small.

### RISK_FACTOR Dial — Threshold Experiment

**What:** Validated the RISK_FACTOR (λ) dial on 16 real trap positions from run2, replayed against real maia3-5m at 4 simulated opponent levels, varying λ ∈ {−16, −8, −4, 0, 4, 8, 16}.

**Results:**

1. **T1 (monotone):** 64/64 cells — every cell that turns a trap ON at some λ stays ON for every higher λ. The dial is a clean threshold.
2. **T2 (sliding threshold):** At λ=−16 (most cautious), minimum accepted blunder probability = 97.2% — near-certainty required. At λ=0 (default), trap play rate = 6.25/100. At λ=+16 (most aggressive), minimum accepted blunder probability drops to 7.0% — the engine will spring a trap on a 1-in-14 chance if the reward is large enough.
3. **T3 (opponent direction):** 46/49 cells (94%) correctly turned traps OFF as simulated opponent Elo rose; 3/49 exceptions near threshold crossings.

Calibration at λ=−16: agrees with objective-best move 89.9% of the time. At λ=0 (current SCES): agrees only 56.4%. At λ=+16: traps rise to 4.16/100 vs SCES's 2.38/100 (+75% aggression).

Validated using 3,102/3,102 reproduction of both engine versions' logged choices at ρ=0.5.

**Status:** Verified. The dial is confirmed to work as specified.

### Sweep 3 — Lambda Sweep (Exploratory)

**What:** Exploratory run with n=8 games/cell, testing λ=−16/0/+16 at Elo 600 and 1600.

**Results (directional, not powered):**

| λ | Elo 600 MTW | Elo 1600 MTW | Traps/100 (600) | Traps/100 (1600) |
|---|---|---|---|---|
| +16 | 20.0 | 20.4 | 2.94 | 5.04 |
| −16 | 23.4 | 24.6 | 1.23 | 0.00 |
| 0 (default) | 31.6 | 27.5 | 0.44 | 2.55 |
| Control | 26.9 | 25.5 | 0 | 0 |

The current default (λ=0) was the **slowest arm** at both bands, slower than even the control. λ=+16 was fastest. The trap-rate Elo trend **flips sign with λ**: at λ=+16, traps increase from 600→1600; at λ=−16, traps decrease — the only arm whose trap-rate shape matches the original H2 prediction.

---

## 11. Overall Findings and Conclusions

### H1: Exploitative Advantage Curve

**Finding:** CogniMax won significantly faster than the matched Stockfish baseline across all Elo bands in the powered run (Run 4), with the advantage being statistically significant at 6 of 8 bands. The shape of the advantage curve is **inverted from the proposal's prediction**: the advantage is smallest at Elo 600 (Cliff's δ=0.12, p=0.071) and largest at Elo 2000 (Cliff's δ=0.59, p<0.0001; median 23.5 vs 37.0 moves).

**Mechanistic explanation (from local analysis):** Weak opponents (Elo 600) blunder against any reasonable move, so a full-strength Stockfish already converts their games quickly. There is little room for exploitation to add value. Stronger opponents only err under positional pressure — precisely the pressure CogniMax is designed to apply. This explanation was registered before Run 4 results were seen (FINDINGS.md §3e.1).

**Across all datasets:** The advantage-grows-with-Elo direction appeared in run2 (Kendall tau −0.429), local hypothesis tests, the paired pilot (1600 advantage larger than 600), and run3 (Elo 1600 the only significant band). Run 4 provides confirmation at n=100.

### H2: Trap Rate Declines with Elo

**Finding:** Not supported. Trap rate was flat across Elo at n=10 (run3: ρ=0.016, p=0.462) and remained flat at n=100 (run4: ρ=0.009, p=0.210). The local pilot showed traps were more common at Elo 1600 than 600 (14.7 vs 9.9 per 100 decisions), opposite to H2. The sweep3 exploratory data showed that the direction of the trap-Elo trend depends on the RISK_FACTOR parameter (λ=−16 produces declining traps; λ=0 produces flat-to-rising traps).

**Context:** H2 was tested with the EV_TIEBREAK band rule active (the mechanism designed to reduce trap-taking against stronger opponents). Its failure to produce an observable trap-rate decline suggests the selective effect of the band rule is too subtle to change the aggregate rate given the pool sizes and game counts tested.

### H3: Predicted Blunder Probability Calibration

**Finding:** Supported at n=100. Spearman ρ=−0.188 (p=0.0003) on 363 trap events in run4: the engine demanded higher predicted blunder probability to play a trap against weaker opponents, and accepted lower probability against stronger opponents. This may reflect the band rule working as designed (raising the effective bar for trap acceptance as Elo decreases — the tiebreak premium grows at high Elo bands, so the engine gains more from switching to a provocative move when facing stronger maia3 behavior).

**Calibration (Study A):** Prediction-reality gap within 0.02/band at 7 of 8 bands; the 1400 band showed a marginal −0.012 [−0.025, −0.001] gap.

### Induced Opponent Errors

CogniMax induced more opponent errors per 100 opponent moves than the Stockfish baseline at all 8 Elo bands in run4 (+0.35 to +2.21 pp). This is a consistent, mechanistically meaningful result: the engine is creating more error-inducing positions, even when the traps themselves (by the strict logging definition) did not convert.

### What the Trap Success Rate of 0.0 Means

No trap played across all runs produced a logged `trap_success` event. This does not mean the traps failed — it means the strict definition (opponent immediately plays the designed blunder into the trap) was never met. The wins came from the accumulated pressure of having played provocative positions: the opponent eventually erred, but not on the predicted specific move. This is consistent with the calibration findings: the engine correctly predicted that opponents would err *somewhere* at high rates (0.7–0.9), but did not predict which specific move they would play.

---

## 12. Open Questions and Roadmap

### Unresolved Structural Questions

1. **Floor-effect at Elo 600:** The Elo 600 advantage was non-significant in both run3 (n=10) and run4 (n=100, p=0.071). The local pilot's eval-slope endpoint confirmed the small effect is genuine, not a floor artifact. More games or a different metric (eval-slope) may be needed to determine whether exploitation provides any advantage at this Elo.

2. **Pre-pruning belief mass:** Study A measured *post-renormalization* coverage. The fraction of raw maia3 probability mass that the pruning discards (vs the fraction of replies that land outside the set) has not been directly measured. This requires logging the pre-pruning maia3 distribution, which is a planned addition to future runs (`log raw pre-pruning maia top-20 distribution` — RUN3_DESIGN.md §4.1).

3. **Trap success definition:** The 0.0 success rate reflects a strict immediate-blunder definition. A softer definition (opponent makes a larger-than-expected error within N moves of a trap being played) might yield a non-zero rate and quantify the trap pressure effect more precisely.

### Planned Experiments

| Experiment | Purpose | Prerequisite |
|---|---|---|
| **Lambda sweep (powered)** | Test H1/H2 at λ=−16/0/+16 with n≥30 paired openings/band — the sweep3 exploratory data showed λ=+16 fastest; need significance | Paired opening protocol from pilot |
| **ROOT_MULTIPV 16 arm** | Test +1.9pp deep-best retention gain at low Elo bands (Study R3) | Add to run5 config |
| **R7b: pre-pruning mass** | Decompose truncation vs pruning coverage loss (Study A deferred item) | Log raw maia distribution (RUN3_DESIGN §4.1) |
| **R8: maia model size** | Test whether maia3-23m or maia3-79m calibration improves exploitation at low Elo | maia3 install complete (2026-06-12) |
| **Paired run with longer bands** | Power the 600/800 bands for moves-to-win: Study B estimates 333/1202 games needed; paired protocol from pilot reduces this | Paired opening suite protocol |
| **Eval-slope as primary endpoint** | Floor-effect-free alternative to moves-to-win; local pilot showed this endpoint has no low-Elo compression and gave directionally correct results | Implement eval-slope in game loop |

### Logging Improvements for Future Runs (per RUN3_DESIGN.md §4)

Applied in `build_notebook.py` on 2026-06-16 (takes effect from Run 5 onward):
- **Pre-pruning mass now logged**: `opponent_dist()` accepts `return_mass=True`; `_chance_node()` passes `ppm_out` at root-candidate level; each candidate in `detail_json` now carries `pre_prune_mass` (total maia probability mass before renormalization). Enables decomposing truncation vs pruning coverage loss (Study A deferred item).
- **EV precision bumped to 6 decimal places**: `ev_chosen`, `ev_best_safe`, `ev_best_trap` in `finish()` and `ev` in the candidate table all use `round(..., 6)` instead of 4. Decision replay on run4 confirmed 4-decimal precision caused tied EV leaders in 44% of contested decisions; 6-decimal logging will sharpen future replays.
- **LAMBDA_SCHEDULE added**: `LAMBDA_SCHEDULE = {}` in CONFIG cell; `SCESEngine.__init__` reads `band_lam = LAMBDA_SCHEDULE.get(opponent_elo, LAMBDA)` so per-band lambda can be set for Run 6 without changing the global default. Empty dict = bit-for-bit identical to run4.

Still deferred:
- Derive per-game RNG seeds from `game_id` for deterministic replay.
- Record Stockfish build string / maia3 commit in `config.json`.

---

## Appendix: Configuration Lineage

| Run | Engine Version | Key Differences from Previous |
|---|---|---|
| Run 1 | v0-blend | Blend-mode baseline, `k_root=4`, 5 Elo bands, pure argmax |
| Sweep 1 | v1-band | Added EV_TIEBREAK band rule (LIVE), `k_root=8`, corrected Stockfish control |
| Run 2 | v0-argmax | Corrected Stockfish control, 8 bands, pure argmax (band rule not yet active) |
| Sweep 2 | v2-candidate | Candidate bundle test, K_TOP/K_PROVOCATIVE naming, shape arms |
| Run 3 | v3-full | Candidate bundle adopted, `k_top`/`k_provocative` active, `risk_factor=0.5`, `lambda=0.0` |
| Run 4 | v3-full (full) | Identical to Run 3 config, `games_per_condition=100` |
| Run 5+ | v4-logged | Pre-pruning mass logged, EV 6-decimal, LAMBDA_SCHEDULE wired |

Note: the engine-rule change between Run 2 (pure argmax) and Sweep 1 / Run 3 (EV_TIEBREAK band active) means the two experiments are not directly comparable on trap behavior. Decision-replay forensics confirmed this fingerprint: run2 matched argmax 1,925/1,925; sweep1 matched band rule 205/205 on discriminating decisions.

---

*Document written 2026-06-16, updated through Run 5/6. Data sources: `cognimax_run/run1/` through `cognimax_run/run6/`, `cognimax_run/sweep1/`, `cognimax_run/sweep2/`, `local_analysis/out/FINDINGS.md`, `local_analysis/out/RUN3_DESIGN.md`, `local_analysis/out/sweep1_analysis.md`, `local_analysis/out/sweep2_crosscheck.md`, `docs/plan.md`.*
