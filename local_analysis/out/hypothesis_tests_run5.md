# Hypothesis tests — Run 5 (paired design, Elo 600 and 1000)

Results: 320 games across 2 bands
  Bands: [np.int64(600), np.int64(1000)]
  Phases: ['baseline', 'cognimax']
  Config hash: e2a026ef6c

## H1 — Speed advantage (paired Wilcoxon signed-rank)

Design: 40 openings × 2 sides = 80 matched pairs per band.
Test: one-sided Wilcoxon (CogniMax faster), on pairs where BOTH engines won.
Effect size: rank-biserial r = Z/√N (appropriate for paired tests).
Correction: Holm-Bonferroni over H1a (600) and H1b (1000).

    elo  n_both_won  n_total_pairs  cm_win_rate  bl_win_rate  med_diff  med_cm  med_bl  p_wilcoxon  p_wilcoxon_2s    r_rb  ci_lo  ci_hi  p_holm sig
0   600          79             80          1.0       0.9875      -4.0    17.0    18.0      0.0026         0.0052 -0.3758 -6.025    0.0  0.0026  **
1  1000          80             80          1.0       1.0000      -4.0    21.0    24.0      0.0001         0.0002 -0.4786 -8.000   -1.0  0.0002  **

H1a (Elo 600): median diff = -4.0 moves [95% CI -6.0, 0.0], p (Wilcoxon one-sided) = 0.0026, p_Holm = 0.0026, r_rb = -0.376 — SUPPORTED
H1b (Elo 1000): median diff = -4.0 moves [95% CI -8.0, -1.0], p (Wilcoxon one-sided) = 0.0001, p_Holm = 0.0002, r_rb = -0.479 — SUPPORTED

### Decision

→ Both H1a and H1b significant: H1 confirmed at all 8 bands. Proceed to X0.

## Co-primary: Kaplan-Meier log-rank (Elo 1000)

Run 4 showed KM significant at 1000 (p=0.020) even when Mann-Whitney was not. KM uses all games (wins and draws/losses), not just won games,
so it has higher power and avoids selection bias.

Elo 1000: KM log-rank p = 0.0001 (test statistic = 14.734)
  CogniMax median survival: 21 moves
  Baseline median survival: 24 moves
  Verdict: SIGNIFICANT (p<0.05)

## Secondary — opponent error rate (>10 cp loss)

CogniMax-created positions should elicit more opponent errors per 100 moves than Stockfish positions. Checked at both bands.

phase   elo  baseline  cognimax  diff
0       600     78.01     79.81  1.80
1      1000     76.97     78.10  1.13

## Secondary — trap usage

    elo  n_decisions  trap_played_per100  trap_rejected_per100
0   600         1318                2.12                  7.44
1  1000         1547                2.13                  7.43

## Secondary — H3 blunder_prob calibration

Trap events: 61
Spearman ρ (chosen_blunder_prob vs Elo): -0.2438, p = 0.0583
(Expected: ρ < 0 — engine demands higher confidence against weaker opponents)
