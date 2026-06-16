# Sweep3 — RISK_FACTOR dial, real games, two bands (2026-06-14)

**Design**: 4 shared openings x 2 colors = 8 paired cells per band, bands 600
and 1600 (same opening suite + maia3-CPU opponents as the local pilot).
lambda=-16 and lambda=+16 played fresh; lambda=0 (= RISK_FACTOR default
rho=0.5, since LAMBDA = 16*(2*rho-1)) is the *unmodified* engine, reused from
the pilot's existing games on the same 4 openings (no rerun needed). The
matched-depth Stockfish control from the pilot is shown for reference.

This is a small, exploratory sweep (n=8 cells per band x lambda) - no
significance tests, descriptive only, as requested ("simple sweep3, don't do
a long test").

## Win rate

| band | control | lambda=-16 | lambda=0 | lambda=+16 |
|---|---|---|---|---|
| 600  | 1.0 (8/8, all checkmate) | 1.0 (8/8, all checkmate) | 1.0 (8/8) | 1.0 (8/8) |
| 1600 | 1.0 (8/8, all checkmate) | 1.0 (8/8, all checkmate) | 1.0 (8/8) | 1.0 (8/8) |

Every one of the 32 cognimax games (plus the 16 reused control games) ended
in checkmate for the engine - same 100% win-rate ceiling the pilot saw
against maia3-CPU at 600/1600. Win rate carries **no information** at this
sample size/opponent strength; moves-to-win and trap usage are the only
informative endpoints here (same reasoning as the pilot's primary-endpoint
choice).

## Figure

![sweep3 shape](sweep3_shape.png)

Left: moves-to-win vs opponent Elo (scatter = individual games, n=8/cell;
lines = means), in the same visual language as sweep2's `sweep_shape.png`.
Right: trap usage vs Elo per lambda.

## Moves-to-win (mean of 8 paired cells)

| band | control (Stockfish, matched depth) | lambda=-16 | lambda=0 (default) | lambda=+16 |
|---|---|---|---|---|
| 600  | 26.88 | 23.38 (-3.50) | 31.62 (+4.75) | 20.00 (-6.88) |
| 1600 | 25.50 | 24.62 (-0.88) | 27.50 (+2.00) | 20.38 (-5.12) |

(delta = cognimax - control, mean moves)

- **lambda=+16 is fastest at both bands**, and the only arm that beats the
  control at both bands by a clear margin (-6.88 at 600, -5.12 at 1600).
- **lambda=0 (today's default) is the slowest arm at both bands - slower than
  even the matched-depth Stockfish control.** This is the same small-n
  pattern the pilot found (H1 favorable-but-not-significant at lambda=0);
  here it is visibly worse than both lambda extremes.
- **lambda=-16 also beats the control** at 600 (-3.50) and is roughly tied at
  1600 (-0.88).
- Elo trend (600 -> 1600) in moves-to-win: lambda=-16 gets slightly *slower*
  (23.38 -> 24.62), lambda=0 gets *faster* (31.62 -> 27.50), lambda=+16 is
  flat (20.00 -> 20.38). The control also gets faster (26.88 -> 25.50). With
  n=8, none of these within-arm shifts should be read as more than a
  direction hint.

## Trap usage (per 100 logged decisions)

| band | lambda=-16 | lambda=0 (default) | lambda=+16 |
|---|---|---|---|
| 600  | 1.23 (2/163)  | 0.44 (1/229) | 2.94 (4/136) |
| 1600 | 0.00 (0/173)  | 2.55 (5/196) | 5.04 (7/139) |

- **At every band, lambda=+16 plays the most traps and lambda=-16 plays the
  fewest (or tied)** - the dial controls trap *volume*, not just the
  per-trap threshold (consistent with `trap_threshold_experiment.md`'s T2).
- **The Elo trend flips sign depending on lambda**: at lambda=0 and
  lambda=+16, trap usage *increases* from 600 to 1600 (0.44->2.55,
  2.94->5.04) - the same "exploits stronger opponents more" pattern as the
  pilot's H2-reversal (E4). At **lambda=-16, trap usage *decreases***
  (1.23->0.00) - the only arm whose direction matches the original H1/H2
  proposal (traps decline with opponent skill).
- Read together with `trap_threshold_experiment.md`: lambda=-16 demands
  P(mistake) >= ~97% to spring a trap. As the opponent gets stronger
  (maia3 1600 vs 600), genuinely ~97%-certain blunders become rarer -
  so the cautious dial's trap rate collapses toward zero. The aggressive
  dial (lambda=+16, threshold ~7%) still finds enough lower-probability
  chances against the stronger opponent to keep playing traps, and even
  more so, because stronger maia3 opponents still blunder differently
  (not less) than weaker ones in this 600-1600 range (cf. E4).

## Caveats

- n=8 cells/band/lambda is far below the pilot's own power floor (~30 pairs
  needed). Treat all numbers here as **directional, not conclusive** -
  exactly the kind of finding a properly-sized run3 lambda arm should
  confirm or refute.
- Lambda is applied only at the root reply distribution (entropic EV via
  `logsumexp`), per the validated mechanism in `risk_factor_study.py` and
  `trap_threshold_experiment.py`. Deeper search plies remain risk-neutral.
- Raw data: `out/sweep3/results.csv` (lambda=-16/+16, fresh) +
  `out/local_pilot/results.csv` filtered to `arm=="cognimax" & opening_idx<4`
  (lambda=0) + `arm=="baseline" & opening_idx<4` (control).
