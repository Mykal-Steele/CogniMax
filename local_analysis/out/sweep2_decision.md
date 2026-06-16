# Sweep2 → run3 configuration decision

*2026-06-12. Input: `~/Downloads/cognimax_results_sweep2` (255 games, config_hash 0e57f174f4, 20 arm×Elo conditions). Preregistered predictions: FINDINGS.md §5 (written before these results were seen). Cross-check: `out/sweep2_crosscheck.md`.*

## Preregistered prediction scores (sealed before sweep2 was read)

| # | Prediction | Outcome | Score |
|---|---|---|---|
| P1 | LEAF 10k and 6k ≈ default | 10k: median 23 vs 21.5, p=0.66 ✓. 6k: median 25, Cliff's −0.29, p=0.15 — leaning *worse* | **half right** → adopt 10k only |
| P2 | PROB 0.05 neutral at 800; 0.08 hurts at 600 | 0.05 at 800: p=0.91, neutral ✓. 0.08 never ran at 600 (untestable); at 800 it was mildly *good* (median 20.0, Cliff's +0.16, n.s.) | **half right / half untested** |
| P3 | K_TOP 6 ≥ 4 | median 22.0 vs 21.5, mean 27.4 vs 24.3, Cliff's −0.075 — no improvement | **wrong** (study D's mechanism didn't cash out in games) |
| P4 | K_PROV 0: little speed loss, kills traps | speed: −3 median moves, n.s. ✓. Trap rate NOT killed: 1.15/100 (traps also arise inside the top-4) | **half right** |
| P5 | DEPTH 4/5 show nothing at their n | medians 25/31 (worse), 62–78 s/move (9–11×) | **right** |
| P6 | EV_TIEBREAK 0.06/0.08 arms = noise vs default | p=0.92 / p=0.39 | **right** (forecast from offline replay R1) |
| P7 | candidate vs control genuinely open | candidate faster than control at ALL Elos (mean −2.7/−2.2/−8.2 at 600/800/1800) but n.s. (one-sided p 0.16–0.33) | was declared open; direction favorable |
| P8 | nothing survives Holm at these n | all `p_holm` = 1.0 | **right** (study B power floor) |

3 fully right, 3 half right, 1 wrong, 1 declared-open — and every "significant-looking" temptation (PROB 0.08 best median! K_PROV 2 best median + most traps!) is exactly the single-noisy-arm pattern the preregistration protects against.

## Final run3 configuration (gates resolved)

**ADOPT the candidate bundle exactly as tested** (test what you fly): `PROB_THRESHOLD 0.05, LEAF_NODES 10000, EV_TIEBREAK_MAX 0.06`.
- Gate S: bundle ≈ default on moves-to-win (median 21.5 = 21.5 at 800, n=20 each), directionally beats the control at all three Elos, **and runs at 4.5 s/move vs default 7.1 — 36% cheaper ⇒ ~1.6× more games per Colab hour**, which study B showed is the binding constraint.
- Gate L: C (10k leaf fidelity), R7a (0.05 changes 2.1% of moves), R1 (0.06 band ≈ 0.04). The Elo-600 coverage caveat (A) is mitigated by the run3 logging change (raw pre-pruning distribution) so coverage can be audited in the real run.

**KEEP defaults for everything else**: K_TOP 4 (P3 failed), K_PROVOCATIVE 4 (0 and 6 worse; the K_PROV 2 arm's nice numbers are one n=10 arm — flagged for the local paired pilot, not adopted post-hoc), DEPTH_LIMIT 3, ROOT_MULTIPV 12 (16 has local evidence only — optional, no Gate S), MAX_SACRIFICE 0.15 (raise to ~0.20 ONLY if the trap-gradient (H2) endpoint is prioritized — see FINDINGS §3d.3), TRAP_MARGIN 0.05, QUICK_EVAL_NODES 10000.

## Shape evidence (third dataset)

Candidate-vs-control advantage by Elo: −2.7 (600) / −2.2 (800) / −8.2 (1800) mean moves. Same pattern as run2's curve and consistent with the floor-effect account — **the advantage again grows with opponent Elo**. The run3 framing in RUN3_DESIGN §3 (measure the curve, don't presume decay; eval-slope endpoint for the floor effect) stands.

## Still to do

1. Local paired pilot (running) — adds the floor-effect-free eval-slope evidence and paired power at 600/1600 with the REAL current engine.
2. Apply RUN3_DESIGN §4 edits to build_notebook.py (config bundle + logging upgrades + opening-suite pairing), regenerate, test, launch run3.
3. Optional confirmations: K_PROV 2 and PROB 0.08 micro-arms inside run3's budget, properly preregistered this time.
