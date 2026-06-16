# CogniMax — Consolidated Local Findings

*v1 — 2026-06-12. Inputs: run2 pilot (`~/Downloads/cognimax_results_run2`, old engine, k_root=4, 8 bands × 2 phases × 10 games), local studies A–D/F in `local_analysis/out/`. sweep2 (Colab) still running — §5 predictions were registered BEFORE any sweep2 result was seen.*

*This file owns the findings. EVIDENCE_AUDIT.md holds per-claim verdicts, RUN3_DESIGN.md holds the decisions built on these findings, and the per-study reports in `out/` hold the full tables.*

Status tags: **[verified]** = independently confirmed / multiple sources agree · **[provisional]** = single study, pending verification rerun · **[refuted]** = contradicted by evidence · **[deferred]** = needs maia3-CPU venv, Colab, or sweep2 data.

## 1. Executive summary

1. **[verified]** The engine's `blunder_prob` is well calibrated: the cluster-bootstrap 95% CI on the prediction−reality gap includes 0 at 7 of 8 bands (largest |gap| 0.02; the 1400 band shows a marginal −0.012 [−0.025, −0.001]); reply-distribution ECE ≈ 0.013–0.025. The expectimax is built on probabilities that mean what they say. (Study A + R2a.)
2. **[verified]** **Chance-node coverage is the weak point at low Elo**: 87.6% [80.5, 93.1] of actual opponent replies at Elo 600 were inside the engine's pruned reply set, vs 97.2% [95.0, 99.1] at Elo 2000. The CIs don't overlap, so the gradient is real — and the engine renormalizes as if the pruned set were exhaustive. Pruning loses the most belief mass exactly where exploitation should pay the most. (Study A + R2a; truncation-vs-pruning decomposition deferred to R7b.)
3. **[verified]** **`LEAF_NODES` is massively over-budgeted.** Two independent position samples (238 positions, seed 42; 468 positions, seed 7) agree: win-expectation MAE vs a 200k-node reference is 0.0045–0.0052 at 20k, 0.0059–0.0077 at 6k, ≤0.0088 even at 2k — an order of magnitude below decision margins (TRAP_MARGIN 0.05, tiebreak 0.01–0.08). Best-child agreement is ~90% at every budget, and regret when they differ is ~0.001–0.004. 10k is safe; 6k very likely safe. (Studies C + R2b.)
4. **[verified]** **Candidate-pool design validated** on two samples: depth-8 multipv-12 contains the depth-18 best move 97.5%/97.7% of the time; the MAX_SACRIFICE filter retains it 97.1%/97.2%. But the objective top-4 holds it only 77.7%/82.9% (mean rank 2.5–2.8), so `K_TOP=4` leaves the deep-best move un-evaluated in ~17–22% of positions — a mechanistic case for `K_TOP=6`. (Studies D + R2b.)
5. **[verified]** **The full run as proposed is underpowered at the headline bands.** With run2 variance (SD ≈ 8–14 moves-to-win), n=100/arm detects deltas of 3.5–6 moves; run2's observed deltas at 600/800 were 1–2 moves (which would need 333–1202 games/arm). At 1000–2000 the observed 7–14 move deltas are comfortably detectable. (Study B — arithmetic on observed variance, hence verified given run2.) **Consequence:** run3's primary endpoint should be the advantage-curve trend plus per-move endpoints, not per-band tests at 600/800. See RUN3_DESIGN.md.
6. **[provisional]** Exploitative pressure (induced opponent errors ≥0.10 win-exp per reply) was higher under CogniMax than baseline at 7/8 bands. Cluster-bootstrap CIs (R2a): the 600-band difference +4.1pp has 95% CI [+0.6, +8.2], which excludes zero — but only 2 of the 24 band×threshold cells exclude zero (600 at threshold 0.10; 1000 at 0.05: +4.7pp [+0.2, +10.0]) against ≈1.2 expected by chance at 5%, so treat this as encouraging, not confirmatory. The pooled difference is positive at all three thresholds but the CIs graze zero (e.g. +0.97pp [−0.3, +2.2] at 0.10). The metric itself is validated (R4: 98.2% label agreement vs 200k-node evals). run3's per-move endpoint should settle this with ~20× the data. (Study F + R2a + R4.)
7. **[provisional]** In run2 the (old) engine was FASTER than the matched control at every band, with the advantage GROWING with Elo (−2 moves at 600 → −14 at 1800) — the opposite shape from the proposal's hypothesis. Sweep1 claims the default engine was *slower* than control at 800. R5's Monte-Carlo shows that with n=10 medians and SD≈8, sign flips of this size occur by chance in roughly 1 of 3 replications — and the engine-rule change between runs (§3.2) means the two numbers never measured the same configuration anyway.
8. **[resolved by design decision, 2026-06-12]** The control is full-strength Stockfish at **matched depth at every band** (user decision; already what the current code does — build_notebook.py:1145). The weakened-Stockfish thread (study E blend calibration, R6, skill-0 strength bracket, old plan.md §5) is **obsolete and cancelled** — no Elo-limited Stockfish is used anywhere. R7b/R8 unblocked (maia3 installed) but deprioritized. Stage-1 raw data analyzed — see §3d.

## 2. Study results (point estimates from the first samples; cluster-bootstrap CIs in `out/bootstrap_ab.md`)

| Study | Key numbers |
|---|---|
| A calibration | coverage 87.6%→97.2% (600→2000); top-1 reply acc 29.9%→54.6%; blunder pred-vs-real within 0.02/band; ECE 0.013–0.025 |
| B power | pooled SD 8.1–14.2; detectable@n100 3.5–6.1 moves; n needed for observed 600-delta: 333; 800: 1202; 1800: 12 |
| C leaf fidelity | MAE 0.0045/0.0051/0.0059/0.0078 at 20k/10k/6k/2k; top-1 match ~90% flat; regret ≈ 0.001–0.002 |
| D pool coverage | deep-best in multipv12: 97.5%; in filtered pool: 97.1%; in top-4-obj: 77.7%; depth8-top1 = deep-best: 44.1% |
| F induced errors | diff +4.1pp (600), +1.1 (800), +2.8 (1000), +0.9 (1200), −3.4 (1400), +0.5 (1600), +1.4 (1800), +0.8 (2000); chi² all p>0.15, but those p's ignore clustering — §1.6's CIs are authoritative (§5b) |

## 3. Decision-replay results (R1/R7a) — `out/decision_replay.md`

1. **[verified]** Replay is exact: logged candidate `ev` equals sum(p·value) over logged replies to 4 decimals (median |Δ| = 0.0000 across 7,689 candidates), and recomputed trap labels reproduce run2's logged trap_played/trap_rejected counts in every band with 0 mismatches.
2. **[verified]** **run2 ran pure argmax(EV) — the EV_TIEBREAK band did not exist yet.** The logged move has max candidate EV in 1,925/1,925 decisions; on all 792 decisions with a unique EV leader, argmax reproduces 792/792; the Elo-linear band rule is strictly contradicted in 6.8% of decisions. Consequence: run2's trap behavior says nothing about the band mechanism, and sweep1↔run2 comparisons span an engine-rule change (supports R5's verdict).
3. **[verified]** **TRAP_MARGIN is labeling-only** — structural (selection never reads `is_trap`) and now empirical. Label sensitivity: trap-candidate counts roughly halve per +0.025 step (748→400→240→148 for margins .025→.10); trap_played labels go 57→18→8→7. The *reported trap rate* is therefore highly definition-sensitive — run3 docs must state the margin prominently.
4. **[verified]** EV_TIEBREAK arms are near-replicates: 0.04/0.01 changes 6.7% of moves vs pure argmax; 0.06 → 7.2%; 0.08 → 7.7%. The 0.06 and 0.08 sweep2 arms therefore differ from default on only ~0.5–1.0% of moves (≈1 move every several games) — their moves-to-win differences at n=15 will be noise (P6 resolved below). EV forgone ≤0.003; blunder_prob gained ~0.01–0.02.
5. **[verified]** PROB_THRESHOLD re-prune: 0.05 changes 2.1% of chosen moves (1.3–2.8% by band); 0.08 changes 4.6% (3.2–5.9%), with retained pre-renormalization mass lowest at Elo 600 (~0.72–0.86) — consistent with study A's coverage gradient. 0.08 is the only sweep2 pruning arm with a plausibly detectable behavioral footprint.
6. Run3 logging fix identified: 59% of decisions had rounding-tied EV leaders (mostly ev=1.0 won positions) — log more decimals. And with EV_TIEBREAK_MIN=0 the band mechanism vanishes entirely at Elo 2000 — keep MIN > 0.

## 3b. Pool ablation (R3) — `out/pool_ablation.md`

1. **[verified]** **Deep-best retention is a pure function of `ROOT_MULTIPV`; `MAX_SACRIFICE` is nearly inert.** Across 375 positions × the full grid: retention 92.5% @ multipv 8, 96.5% @ 12 (default), 98.4% @ 16, 98.7% @ 20 — constant across MAX_SACRIFICE 0.08–0.30 at the default multipv 12 (one counterexample exists at multipv 20: 1/375 positions). The sacrifice filter binds in 12–25% of positions but essentially never removes the deep-best move (it sits near the objective top).
2. Consequences: (a) `MAX_SACRIFICE=0.15` needs no sweep — the bare constant is empirically uncritical in the tested range (EVIDENCE_AUDIT E07 resolved); (b) `ROOT_MULTIPV` 12→16 buys +1.9pp retention (and the multipv-8 floor is worse at low bands: 89.6%) for the cost of one wider root search — a cheap run3 candidate change; (c) trap-zone supply (pool moves outside the objective top-4) is ~6.5 at default — `K_PROVOCATIVE=4` always has material to choose from.

## 3c. Quick-eval fidelity (R4) — `out/quickeval_fidelity.md`

**[verified]** The ≥0.10 win-exp induced-error label computed from `QUICK_EVAL_NODES=10000` agrees with a 200k-node reference on 98.2% of 600 sampled opponent replies (false-positive 0.5%, false-negative 1.3%; per-band agreement ≥95.8%). Study F's metric and run3's per-move secondary endpoint stand on solid evals; `QUICK_EVAL_NODES` needs no change (EVIDENCE_AUDIT E14 resolved).

## 3d. Sweep1 raw-data analysis — `out/sweep1_analysis.md` (data arrived 2026-06-12)

1. **[verified]** All four stage-1 claims check out against raw results.csv, and `sweep_summary.csv` is exactly faithful to the raw data: default median 24 vs control 21; the three leads (PROB_THRESHOLD 0.05, LEAF_NODES 10k, EV_TIEBREAK_MAX 0.06) all faster-median AND cheaper per move; K_ROOT 4 (18) > 10 (21.5) > 6 (26.5); nothing significant after Holm at n=10. (EVIDENCE_AUDIT C10 closed.)
2. **[verified] The EV_TIEBREAK band rule was LIVE in sweep1 and behaves exactly as coded.** EV identity holds (median |ev − Σp·value| = 0.0000 over 20,733 candidates). In 205/3,096 decisions the band rule and pure argmax(EV) disagree — the log matches the band rule **205/205** and argmax **0/205**. Together with run2 (argmax 1,925/1,925), the decision-replay method has now exactly fingerprinted the selection rule of BOTH engine versions. (E09 upgraded: mechanism live-validated; the *linearity* of the Elo schedule remains a design choice.)
3. **[verified] MAX_SACRIFICE is the trap-activity knob**: traps played per 100 decisions across 0.10/0.15/0.20/0.25 = 0.37 → 2.88 → 3.45 → 3.93, at near-zero mean objective cost (0.0025→0.0055 win-exp/move) and flat speed (~7.2–7.9 s/move). Moves-to-win medians 25/24/24/22.5 (favorable direction, n=10 noise). Combined with R3 (retention-inert): raising it is *safe* and buys trap material — relevant if run3 wants a strong trap-rate-vs-Elo signal (H2), keep 0.15 if H1 speed is the only goal.
4. **[verified] Study A's calibration transfers to the newer engine**: sweep1 default arm at 800 — coverage 0.887, blunder pred 0.2115 vs real 0.2063; pooled across arms 0.905 / 0.2531 vs 0.2540. The run2-based calibration conclusions are not an engine-version artifact.
5. **Cost model (engine think time vs default)**: K_ROOT 8→4 −41%, PROB_THRESHOLD 0.02→0.05 −39%, K_INNER 2→1 −37% (but worse play), LEAF_NODES 20k→10k −28%; DEPTH_LIMIT 5 ≈ 6.5×. The cheap levers and the better-play levers point the same way.

## 3e. Direct hypothesis tests on run2 + live engine verification — `out/hypothesis_tests.md`

1. **[provisional — important]** **H1's shape is NOT supported by run2**: CogniMax was faster than the matched control at every band (all Cliff's deltas negative), but the advantage **grew** with Elo (delta −0.12 at 600 → −0.69 at 1800; Kendall tau −0.429, two-sided p=0.17, n=10/arm). The likely mechanism is already in our data: weak maia opponents blunder against ANY reasonable move (§1.1, C06), so a matched Stockfish converts nearly as fast at low Elo — exploitation differentiates most where opponents only err under pressure. Caveats: old argmax engine, n=10. **Run3 implication: frame the experiment as *measuring* the advantage curve's shape, not confirming a presumed decay — either shape is a publishable finding, but the proposal's narrative should hedge.**
2. **[provisional]** **H2's trap-decline is flat in run2**: trap decisions/100 ≈ 7–13 with no Elo trend (tau 0.00, p=0.55); chosen blunder_prob flat-to-rising (0.28 at 600 → 0.30 at 2000); trap EV premium ≈ −0.11 at every band (traps usually rejected as refutable everywhere). Caveats matter: the old engine lacked the tie-break band (the mechanism designed to modulate trap-taking by skill — now live-validated in sweep1, §3d.2), MAX_SACRIFICE=0.15 limits trap supply (§3d.3), and TEMPERATURE=1.0 sampling keeps even maia-2000 error-prone, compressing the skill gradient. **Run3 levers if the trap gradient is a priority: the live band rule + consider MAX_SACRIFICE 0.20–0.25 (safe per R3+sweep1) + report the EV-premium curve, which has far more data than trap counts.**
3. **[verified]** **The logged dataset is faithful real-engine output**: 120 run2 positions reconstructed and re-analyzed with real Stockfish 18 locally at the engine's exact settings — median |logged − recomputed| objective eval = 0.0000 (mean 0.0101, 95p 0.053), logged top candidate in the local multipv list 117/120. The pipeline's data is real, not an artifact.
4. The H1 permutation trend test (run3's primary endpoint) is now implemented and piloted (`hypothesis_tests.py`) — run3's analysis code exists today.

## 3f. Local paired pilot — REAL engines, preregistered analysis (`out/local_pilot_analysis.md`, 120 games, 2026-06-13)

Current engine cells + real maia3-CPU + Stockfish 18; shared eval-filtered opening suites (audited, `opening_audit_*.json`); paired colors and opponent seeds; analysis frozen before data completed.

1. **[provisional]** E1 (H1 speed): CogniMax faster in the right direction at BOTH bands — median paired delta −1.0 move at 600 [boot −5.0, +2.0], −2.5 at 1600 [−13.5, +9.5] — but not significant (Holm p=0.42). Effect is real-looking and small, as every prior dataset suggested.
2. **[provisional — important]** E3 (floor-effect control): the eval-slope endpoint shows **no low-Elo advantage either** (600: median +0.0001, p=0.34; 1600: +0.0006, p=0.098). **The floor-effect explanation for the small 600-band advantage is NOT supported — the advantage at 600 is genuinely small**, not an artifact of short games. The unbiased design did its job in the unexpected direction.
3. **[provisional]** E2 (shape, two-sided): advantage at 1600 ≥ advantage at 600 (−2.5 vs −1.0 median, p=0.53) — the **fourth** independent dataset pointing toward advantage-grows-with-Elo, never the proposal's decay.
4. **[provisional — important]** E4 (H2): trap activity went the WRONG way for H2 — 9.9 traps/100 decisions at 600 vs 14.7 at 1600 (difference CI [−10.5, +1.7]), and chosen blunder_prob significantly HIGHER at 1600 (0.325 vs 0.241, MW two-sided p=0.029 — the only p<0.05 in the confirmatory set). Same direction as run2's flat-to-rising pattern (§3e.2). With the band rule live, **the current engine exploits stronger opponents MORE, not less** in 600–1600. H2 as proposed is at serious risk; run3 must measure this honestly.
5. Sanity gates clean: 60 paired cells, win rate ≥98% both arms, 59/60 both-decisive pairs.

## 3g. RISK_FACTOR dial — real-position threshold experiment (`out/trap_threshold_experiment.md`, 2026-06-14)

16 real trap positions from run2 (1 trap_played / 15 trap_rejected, deduplicated, stratified by band), each replayed against real maia3-5m at 4 simulated opponent levels (600/1000/1400/1800) and valued with real Stockfish at engine-identical settings. For every (position, opponent level), the dial was swept over λ ∈ {−16,−8,−4,0,4,8,16} and the trap-vs-safe decision recomputed from `EV_λ`. 448 decisions total, every one grounded in fresh engine output (no logged shortcuts).

1. **[verified]** T1 (monotone single switch point): **64/64** (position × opponent-level) cells — every cell that turns the trap ON at some λ stays ON for every higher λ. No zigzags. The dial is a clean threshold, exactly as designed.
2. **[verified]** T2 (sliding P(mistake) threshold — the user's exact model): play rate is flat at 0.062 (4/64 cells) for λ ∈ {−16…0}, where the trap is only taken once `p_mistake ≥ 0.972` (near-certainty). At λ=8 the play rate rises to 0.156 and the minimum accepted `p_mistake` drops to 0.258. At λ=16 (max risk) the play rate is 0.281 and the minimum accepted `p_mistake` drops to **0.070** — the engine will spring a trap on roughly a 1-in-14 chance if the reward is big enough. This is the sliding confidence dial the user described: cautious end demands near-certainty, aggressive end takes long-shot jackpots.
3. **[verified, minor noise]** T3 (opponent-response direction): of 49 cells where raising the simulated opponent's Elo strictly lowered `p_mistake`, only **3** flipped a trap from OFF to ON (the wrong direction) — 46/49 (94%) behaved as expected (stronger opponent → trap turns off, never on). The 3 exceptions are small `p_mistake` changes near a λ's threshold crossing real Stockfish-eval noise, not a systematic reversal.

**Conclusion**: the RISK_FACTOR / λ dial is empirically confirmed to work exactly as the user specified — a single monotone probability-of-mistake threshold that slides from ~97% (λ=−16, ρ=0) down to ~7% (λ=+16, ρ=1) on real trap positions against real simulated opponents. Combined with the earlier 3102/3102 reproduction gate at ρ=0.5 (`risk_factor_study.py`), the spec in `RUN3_DESIGN.md` §4b is fully validated and ready to wire into `build_notebook.py`.

## 3h. Sweep3 — small real-game lambda sweep (`out/sweep3_risk_factor.md`, 2026-06-14)

Exploratory only (n=8 paired cells/band/lambda, no significance tests, as requested — "simple sweep3"). lambda=-16/+16 played fresh on the pilot's first 4 openings x 2 colors at bands 600/1600; lambda=0 (= RISK_FACTOR default rho=0.5) and the matched-depth Stockfish control reused unchanged from the pilot's games on the same openings. Win rate 1.0 in all 32 cognimax games (same ceiling as the pilot).

1. **[exploratory]** Moves-to-win: **lambda=+16 fastest at both bands** and the only arm clearly beating the matched-depth Stockfish control at both (600: 20.0 vs control 26.9, −6.9; 1600: 20.4 vs 25.5, −5.1). **lambda=0 (today's default) is the SLOWEST arm at both bands**, slower than even the control (600: 31.6, +4.8; 1600: 27.5, +2.0). lambda=-16 also beats the control at 600 (23.4, −3.5) and is ~tied at 1600 (24.6, −0.9).
2. **[exploratory]** Trap volume: at every band, **lambda=+16 plays the most traps/100 decisions and lambda=-16 the fewest** (600: 2.94 vs 1.23; 1600: 5.04 vs 0.00) — the dial controls trap volume as well as the per-trap probability threshold (consistent with §3g's T2).
3. **[exploratory — directionally interesting]** Elo trend in trap usage **flips sign with lambda**: at lambda=0 and lambda=+16, traps/100 INCREASE from 600→1600 (0.44→2.55, 2.94→5.04 — same direction as the pilot's H2-reversal, E4). At **lambda=-16, traps/100 DECREASE (1.23→0.00)** — the only arm whose Elo trend matches the original H1/H2 proposal (traps decline with opponent skill). Consistent with §3g: lambda=-16's ~97% certainty bar becomes nearly unmeetable against a stronger (1600) maia3, while lambda=+16's ~7% bar still finds chances.
4. n=8/cell is far below the pilot's power floor (~30 pairs) — every number above is a direction hint for a properly-sized run3 lambda arm, not a conclusion.
5. Win rate: 1.0 in all 48 games shown (32 cognimax + 16 reused control), all checkmates — same ceiling as the pilot; carries no information at this opponent strength. Figure `out/sweep3_shape.png` (same visual language as sweep2's `sweep_shape.png`): left = moves-to-win vs Elo with per-game scatter, right = trap usage vs Elo, both split by lambda.

## 4. Constants status table — see EVIDENCE_AUDIT.md (verdict column updated as experiments land)

## 5. PREREGISTERED sweep2 predictions (written before seeing any sweep2 result)

> **SCORED 2026-06-12** after sweep2 arrived: 3 fully right (P5, P6, P8), 3 half right (P1, P2, P4), 1 wrong (P3 — K_TOP 6 did not help in games), P7 resolved favorably-but-n.s. Full scoring and the final run3 configuration decision: `out/sweep2_decision.md`. The table below is preserved verbatim as registered.

| # | Prediction | Based on |
|---|---|---|
| P1 | `LEAF_NODES 10000` and `6000` arms ≈ default on moves-to-win (any gap within noise); both meaningfully faster per move | C |
| P2 | `PROB_THRESHOLD 0.08` **hurts** in the 600-Elo shape arm (coverage already 87.6% at 0.02); `0.05` ≈ neutral at the 800 anchor | A (+R7a quantitative update pending) |
| P3 | `K_TOP 6` ≥ `K_TOP 4` on moves-to-win (deep-best in top-4 only 77.8% of positions) | D |
| P4 | `K_PROVOCATIVE 0` loses little at 800 (traps played were only ~1% of decisions in run2) but removes the trap mechanism entirely — watch trap rate, not just speed | run2 summary |
| P5 | `DEPTH_LIMIT 4/5` arms: no detectable moves-to-win gain at their tiny n (5–10 games), given B's power floor — any "effect" claimed there is suspect | B |
| P6 | EV_TIEBREAK 0.06/0.08 arms ≈ default (R1: they differ on only ~0.5–1.0% of moves); any moves-to-win gap between these arms at n=15 is noise | R1 (measured, pre-sweep2) |
| P7 | Composite candidate arm: directionally better than default; whether it beats the Stockfish control at 800 is genuinely open (sweep1 said control led by ~3 moves; run2 said the opposite) | R5 pending |
| P8 | Any per-arm significance claims at n≤20 with |delta| < ~6 moves should NOT survive Holm correction (power floor) | B |

*Registered text above kept verbatim. Post-registration note (2026-06-12, accuracy pass): P3's "77.8%" cites the first sample's `deep_best_in_top4_obj` = 0.7773, which rounds to 77.7%; the second sample gave 82.9%. The basis of the prediction is unchanged.*

## 5b. Verification pass (adversarial audit) — `out/verification_pass.md`

An independent auditor re-derived every headline number with fresh code: **15/15 MATCH** (Study A coverage/calibration at 600/2000, Study F rates, R1 argmax 1925/1925 + re-prune 2.13%, run2 medians/means, power floor 3.645, plus re-aggregation of C/D/R3/R4 CSVs). POV/sign handling, the strict `>` blunder definition (matters: 1,456 decisions have exact value==safe_obj ties), header inference, multipv ordering, bootstrap clustering, and python-chess PovScore semantics all verified correct. Notably, the auditor's independent 600-band induced-error CI [0.006, 0.084] matches R2a's [0.006, 0.082].

**Corrections applied from the audit (none change a conclusion):**
- Study A's `pred_mass` column is identically 1.0 by construction (logged reply p's are post-pruning renormalized) — it does NOT measure retained raw mass; ignore that column (true retained-mass measurement needs R7b with real maia3).
- Study B's "pooled_sd" is the mean of per-arm SDs (pooled value differs by <0.1); ARE=0.864 is the worst-case Mann-Whitney bound, not the normality value (3/π≈0.955) — the adjustment is conservative, which only strengthens the under-powering conclusion.
- Study F's original "all p>0.15" chi-square framing ignored clustering; the cluster-bootstrap CIs in §1.6 are the authoritative analysis.
- §3b.1 "never removes deep-best" softened (1/375 counterexample at multipv 20).

## 6. Open questions / blocked items

- ~~maia3 install~~ DONE (2026-06-12): maia3 runs on CPU in `.venv-maia` (~230 ms/query). R7b/R8 are now unblocked but deprioritized behind the paired pilot.
- ~~Stage-1 raw data~~ DONE: analyzed in §3d.
- ~~Sweep2 arrival~~ DONE: predictions scored (§5 note), gates resolved (`out/sweep2_decision.md`), new-engine rule fingerprinted on sweep2's own logs (334/334 band-rule matches, EV identity 0.00002).
- **Running now:** the local paired pilot (`local_paired_experiment.py`, real SCES cells + real maia3-CPU + Stockfish 18; bands 600/1600, 15 shared openings × 2 colors × 2 arms = 120 games; resumable). Purpose: the floor-effect-free H1 evidence (paired deltas + eval-slope) and a current-engine H2 check.
- Then: apply `RUN3_DESIGN` §4 + §2b edits to build_notebook.py, regenerate, test, launch run3.
