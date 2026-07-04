# Hypothesis tests — Run 6 (interim, adaptive lambda schedule)

Results so far: 1003 games across 6 bands (run stalled at 1,003/1,600 main games; not yet complete)
  Bands with data: [np.int64(600), np.int64(800), np.int64(1000), np.int64(1200), np.int64(1400), np.int64(1600)]
  Config hash: af5f4f75ae

## H1 — Speed advantage (paired Wilcoxon signed-rank, interim)

Design: 50 openings x 2 sides = 100 matched pairs per band (when complete).
Test: one-sided Wilcoxon (CogniMax faster), on pairs where BOTH engines won.
Bands below are only as complete as the stalled run reached; n varies.

Elo 1600: only 1 pairs where both engines won - too few, skip.
    elo  n_both_won  n_total_pairs  cm_win_rate  bl_win_rate  med_diff  med_cm  med_bl  p_wilcoxon  p_wilcoxon_2s    r_rb  ci_lo  ci_hi  p_holm sig
0   600          99            100         0.99       1.0000      -3.0    14.0    18.0      0.0000         0.0001 -0.4955   -7.0   -1.0  0.0001  **
1   800         100            100         1.00       1.0000      -6.0    16.0    22.5      0.0000         0.0000 -0.5463   -9.0   -3.0  0.0000  **
2  1000          97            100         0.99       0.9800      -4.0    20.0    25.0      0.0132         0.0263 -0.3085   -7.0    0.0  0.0132  **
3  1200         100            100         1.00       1.0000      -6.0    20.0    26.0      0.0000         0.0000 -0.5804   -9.0   -4.0  0.0000  **
4  1400          96             97         1.00       0.9897      -8.0    19.0    24.0      0.0000         0.0000 -0.5665  -12.0   -3.5  0.0000  **

Elo 600 (n=99 pairs): median diff = -3.0 moves [95% CI -7.0, -1.0], p (Wilcoxon one-sided) = 0.0000, p_Holm = 0.0001, r_rb = -0.495 - SUPPORTED
Elo 800 (n=100 pairs): median diff = -6.0 moves [95% CI -9.0, -3.0], p (Wilcoxon one-sided) = 0.0000, p_Holm = 0.0000, r_rb = -0.546 - SUPPORTED
Elo 1000 (n=97 pairs): median diff = -4.0 moves [95% CI -7.0, 0.0], p (Wilcoxon one-sided) = 0.0132, p_Holm = 0.0132, r_rb = -0.309 - SUPPORTED
Elo 1200 (n=100 pairs): median diff = -6.0 moves [95% CI -9.0, -4.0], p (Wilcoxon one-sided) = 0.0000, p_Holm = 0.0000, r_rb = -0.580 - SUPPORTED
Elo 1400 (n=96 pairs): median diff = -8.0 moves [95% CI -12.0, -3.5], p (Wilcoxon one-sided) = 0.0000, p_Holm = 0.0000, r_rb = -0.567 - SUPPORTED
