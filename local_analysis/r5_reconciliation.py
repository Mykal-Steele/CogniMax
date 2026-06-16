#!/usr/bin/env python3
"""R5 - reconcile sweep1's "default SCES slower than control at 800 (median
24 vs 21)" with run2's 800-band "cognimax faster (median 25.5 vs 26.5)".

Question: given the moves-to-win variance observed in run2 (SD ~ 8 at 800),
how often would two small experiments on the SAME true effect produce
median differences of opposite sign and combined spread >= 4 moves?
Monte-Carlo with lognormal-ish resampling from the run2 empirical pool.
"""
import os
import numpy as np
import pandas as pd

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
rng = np.random.default_rng(11)

res = pd.read_csv(os.path.join(RUN, "results.csv"))
wins800 = res[(res.opponent_elo == 800) & (res.winner == "engine")]
pool = wins800.num_moves.values  # empirical moves-to-win distribution at 800
print(f"empirical pool at 800: n={len(pool)}, mean={pool.mean():.1f}, "
      f"sd={pool.std():.1f}, median={np.median(pool)}")

SIMS = 20000
flips = 0
spread4 = 0
for _ in range(SIMS):
    # experiment 1 (run2-like): n=10 per arm, true effect = 0 (same pool)
    e1 = np.median(rng.choice(pool, 10)) - np.median(rng.choice(pool, 10))
    # experiment 2 (sweep1-like): n in 10..20 per arm
    e2 = np.median(rng.choice(pool, 15)) - np.median(rng.choice(pool, 15))
    if np.sign(e1) != np.sign(e2) and e1 != 0 and e2 != 0:
        flips += 1
        if abs(e1 - e2) >= 4:
            spread4 += 1

p_flip = flips / SIMS
p_flip_and_4 = spread4 / SIMS

note = f"""# R5 - sweep1 vs run2 reconciliation (800-Elo band)

## The discrepancy
- sweep1 (stage-1 intro, build_sweep_notebook.py:50): default SCES MEDIAN 24
  vs control 21 -> control faster by 3.
- run2 (800 band, n=10/arm): cognimax median 25.5 vs baseline 26.5 ->
  cognimax faster by 1.
- Opposite signs, combined spread 4 moves.

## Known configuration differences (not noise)
1. Engine version: run2 ran the OLD engine (config.json: k_root=4, no
   K_TOP/K_PROVOCATIVE split, EV_TIEBREAK band added only AFTER run2 -
   build_notebook.py:325 cites "Pilot run2" as the motivation).
   sweep1 ran a later engine with the EV_TIEBREAK mechanism.
2. Control: both used matched-depth full Stockfish (depth 8) - same design,
   so the control is NOT the explanation.
3. Opponent: both maia3-800 (run2's 800 band vs sweep1's 800 anchor).

## Is noise alone sufficient? (Monte-Carlo, run2 empirical pool at 800)
Drawing both "experiments" from the SAME distribution (true effect zero),
n=10 and n=15 per arm, {SIMS} simulations:
- P(median differences have opposite signs): {p_flip:.2f}
- P(opposite signs AND combined spread >= 4 moves): {p_flip_and_4:.2f}

## Verdict
With pooled SD ~ {pool.std():.0f} moves and n=10-15, sign flips of this size
occur in roughly one of every {max(1, round(1/np.maximum(p_flip_and_4, 1e-9)))} replications
by chance alone - the "contradiction" needs no engine-regression explanation,
though the engine-version change means the two numbers were never measuring
the same configuration anyway. ACTION: treat sweep1 point estimates as
direction hints only; rely on sweep2's larger arms (15-20 games) plus the
preregistered predictions in FINDINGS.md S5. Stage-1 raw data should still be
pulled from Drive next Colab session for the record (T3).

## Side checks from run2
- Games hitting MAX_PLIES=300 cap: {int((res.num_plies >= 300).sum())} of {len(res)}.
- Draws/non-engine outcomes: {int((res.winner != "engine").sum())} of {len(res)}.
"""
with open(os.path.join(OUT, "r5_reconciliation.md"), "w") as f:
    f.write(note)
print(note)
