# CogniMax Evidence Audit — every constant / claim / decision and its evidence

*v1 — 2026-06-12. Sources: build_notebook.py (BN), build_sweep_notebook.py (SW), plan.md (PL). Experiment IDs refer to FINDINGS.md / the campaign plan: A–D, F = completed local studies (E blocked on maia3), R1–R9 = campaign experiments, S2 = sweep2 arms, T3 = deferred (Colab/Drive).*

*This file owns one-line per-claim verdicts. Detail and full numbers live in FINDINGS.md and the per-study reports in `out/`.*

Verdict legend: ✅ evidenced · 🟡 partially (reasoning, no experiment) · ❌ unevidenced · ⏳ experiment assigned, pending.

## Engine constants

| ID | Item (location) | Value | Stated basis | Experiment | Verdict |
|---|---|---|---|---|---|
| E01 | PROB_THRESHOLD (BN:309) | 0.02 | "tail costs most compute, changes average little" — no ablation | A: 12.4% reply miss at 600 already. R7a done: 0.05 changes 2.1% of moves, 0.08 changes 4.6%, retained mass lowest at 600 (FINDINGS §1.2, §3.5). S2 arms pending | 🟡 measured offline |
| E02 | DEPTH_LIMIT (BN:310) | 3 | proposal constant; "leaf eval already assumes good play" | S2(4,5) — underpowered, see P5 | ⏳ |
| E03 | TRAP_MARGIN (BN:311) | 0.05 | bare | R1 done: labeling-only ✅ (structural + empirical); labels roughly halve per +0.025 step — report margin prominently (FINDINGS §3.3) | ✅ |
| E04 | K_TOP (BN:312) | 4 | bare | D (top-4 holds deep-best 77.7%/82.9% — FINDINGS §1.4), S2(3,6) | ⏳ D favors 6 |
| E05 | K_PROVOCATIVE (BN:313) | 4 | "traps rarely among top moves" — plausible, untested | S2(0,2,6), R3 (trap-zone occupancy) | ⏳ |
| E06 | ROOT_MULTIPV (BN:315) | 12 | bare ("must be ≥ K_TOP+K_PROVOCATIVE") | R3 done: 12→16 buys +1.9pp deep-best retention, more at low bands — worth considering for run3 (FINDINGS §3b) | 🟡 measured |
| E07 | MAX_SACRIFICE (BN:317) | 0.15 | risk-bounded-search citation; value bare | R3: inert for deep-best retention across 0.08–0.30 (FINDINGS §3b). BUT sweep1 raw data (newly available) DID sweep it (0.1/0.2/0.25) and shows a strong **trap-frequency** gradient (traps played 1→8→9 vs 7 at default) — it is the trap-activity knob, not a soundness knob. sweep1_analysis pending | 🟡 two-faced: retention-inert, trap-active |
| E08 | EV_TIEBREAK_MAX/MIN (BN:328) | 0.04/0.01 | motivated by run2 observation; values bare | R1 done: 0.04 binds on 6.7% of decisions; 0.06/0.08 add only +0.5–1.0pp — S2 arms near-replicates; keep MIN>0 (FINDINGS §3.4, §3.6) | 🟡 measured |
| E09 | ev_tiebreak(elo) linear form (BN:332) | linear 600→2000 | invented; no justification for linearity | **Live-validated in sweep1**: 205/3,096 decisions impossible under argmax, band rule matches 205/205 (FINDINGS §3d.2). Mechanism ✅; the *linear schedule shape* remains a design choice | ✅ mechanism / 🟡 shape |
| E10 | K_INNER (BN:337) | 2 | sweep1: "both alternatives lost" — data not in repo | T3 (retrieve sweep1 raw) | 🟡 |
| E11 | MAIA_MULTIPV (BN:338) | 20 | model's hard max | R7b (mass beyond top-20) | 🟡 constrained |
| E12 | LEAF_NODES (BN:341) | 20000 | bare (~15–30 ms note) | **C: over-budgeted** (FINDINGS §1.3), S2(10k/6k) | ⏳ C says ≤10k safe |
| E13 | CANDIDATE_DEPTH (BN:342) | 8 | bare; fixed for control fairness (valid design) | D (97.5% deep-best retention) — value adequate | 🟡→✅ design; value supported by D |
| E14 | QUICK_EVAL_NODES (BN:343) | 10000 | bare | R4 done: 98.2% label agreement vs 200k nodes — adequate for logging & the F-metric; no change needed (FINDINGS §3c) | ✅ |
| E15 | MAX_PLIES (BN:344) | 300 | bare | R5 side check done: 0 of 160 run2 games hit the cap — value never binds | ✅ insensitive |
| E16 | Scorer Threads=1/Hash=256 (BN:131) | — | reproducibility (threads) / bare (hash) | none needed (reproducibility argument sound) | 🟡 |
| E17 | TEMPERATURE (BN:348) | 1.0 | "human-like variety" — design choice (opponent property) | document as design choice | 🟡 by design |
| E18 | MAIA_MODEL (BN) | maia3-5m | default; 23m/79m exist | R8 (policy divergence by Elo) | ⏳ |
| E19 | 600-band Skill-0 + ~150 nodes (old PL§5) | — | run1-era design | **OBSOLETE** — design decision 2026-06-12: matched-depth full-strength control at every band; no weakened Stockfish anywhere | ⬛ n/a |
| E20 | BLEND_RANDOM_PROB (legacy flag) | unset | run1-era mechanism | **OBSOLETE** — same decision; study E/R6 cancelled | ⬛ n/a |

## Empirical claims

| ID | Claim (location) | Experiment | Verdict |
|---|---|---|---|
| C01 | "Blend/skill-0 baseline bias is conservative" (old PL§5) | **OBSOLETE** — weakened baseline removed from design (2026-06-12); plan.md §5 rewritten | ⬛ n/a |
| C02 | "Skill-0+150n real strength ~800–1100" (old PL§5) | **OBSOLETE** — same | ⬛ n/a |
| C03 | "~20-Elo clamp gap (1300→1320) negligible" (old PL§5) | **OBSOLETE** — no UCI_Elo limiting in the design anymore; R9 cancelled | ⬛ n/a |
| C04 | "maia3 genuinely supports 600 Elo" (PL§4) | A partially (predictions calibrated at 600, coverage aside); R8 adds model-size angle | 🟡→⏳ |
| C05 | "maia2 fallback saturates below 1100" (PL§8) | none (fallback only) — mark as unverified note in docs | ❌ accepted-as-note |
| C06 | "Weak opponents blunder against safe moves too" (BN:325, motivates EV_TIEBREAK) | A confirms: blunder_real ≈ 0.24–0.36 on ALL chosen moves incl. safe | ✅ |
| C07 | "Tail of unlikely moves changes the average by almost nothing" (BN:81) | R7a (EV shift under re-prune) + A (coverage cost) — partly contradicted at low Elo | ⏳ |
| C08 | "Beyond 3 plies deeper explicit search buys little" (BN:1083) | S2 DEPTH 4/5 arms (weak power, P5) + T3 | ⏳ |
| C09 | "Top-4-only degenerates into Stockfish" (BN:680) | D (top-4 holds deep-best 77.7% — FINDINGS §1.4) + S2 K_PROVOCATIVE=0 arm | ⏳ |
| C10 | Sweep1 findings (SW:48–50: default slower than control 24v21; leads PROB.05/LEAF10k/EV.06; K_ROOT 4>10>6) | **All four claims VERIFIED against raw sweep1 data** (now local); sweep_summary.csv exactly faithful (FINDINGS §3d.1) | ✅ |
| C11 | "TRAP_MARGIN is labeling-only, never changes the move" (SW:60) | R1 done: confirmed structurally and empirically (0 label mismatches at default; selection never reads is_trap) | ✅ |
| C12 | Runtime model "~35 moves/game, ≈2.5 min/SCES game" (BN:1117, SW) | run2/sweep2 timing data when available | 🟡 |
| C13 | run2 headline: CogniMax faster at all 8 bands, advantage grows with Elo | B: none of the per-band deltas significant at n=10 except 1800 (p=.01 uncorrected) | 🟡 noisy |
| C14 | Stage-1 "no result significant at n=10" (SW:50) | consistent with B's power floor | ✅ |

## Design decisions (logic-level)

| ID | Decision | Basis | Action |
|---|---|---|---|
| D01 | Forced-mate override (BN:920) | antimaia analogy | acceptable; log frequency in run3 (it's in decision col already) |
| D02 | Only-move skip (BN:913) | logically exact | ✅ |
| D03 | TT key (zobrist,depth), cleared/game (BN:759,809) | standard | ✅; hit-rate logged |
| D04 | Renormalize after pruning (BN:818) | correct given the set; but see E01/A coverage | 🟡 — renormalization hides pruned mass; run3 logging fix planned |
| D05 | Tie-break prefers high blunder_prob (BN:974) | "faster conversion" — reasoned | R1 measures how often it binds; S2 EV arms test outcome |
| D06 | Colors alternate; per-band engine cache; results.csv-as-commit-marker; config-hash guard | sound engineering | ✅ |
| D07 | Draw adjudication at MAX_PLIES (BN:1144) | bare | R5 side check: 1 of 160 run2 games was a draw/non-engine outcome; recount in sweep2 |

## Test coverage gaps (test_local.py) — context for trusting local studies

Stub tests cover: SCES contract, TT hits, game loop + resume, CSV/PGN integrity, orphan quarantine, config guard, analysis cells, sweep override machinery. NOT covered: real Stockfish/maia3 integration, GPU paths, Drive mounts, full-scale throughput, dashboard JS. (Local studies here use the real Stockfish + real run2 data, which partially fills the first gap.)
