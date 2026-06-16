# R5 - sweep1 vs run2 reconciliation (800-Elo band)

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
n=10 and n=15 per arm, 20000 simulations:
- P(median differences have opposite signs): 0.38
- P(opposite signs AND combined spread >= 4 moves): 0.29

## Verdict
With pooled SD ~ 8 moves and n=10-15, sign flips of this size
occur in roughly one of every 3 replications
by chance alone - the "contradiction" needs no engine-regression explanation,
though the engine-version change means the two numbers were never measuring
the same configuration anyway. ACTION: treat sweep1 point estimates as
direction hints only; rely on sweep2's larger arms (15-20 games) plus the
preregistered predictions in FINDINGS.md S5. Stage-1 raw data should still be
pulled from Drive next Colab session for the record (T3).

## Side checks from run2
- Games hitting MAX_PLIES=300 cap: 0 of 160.
- Draws/non-engine outcomes: 1 of 160.
