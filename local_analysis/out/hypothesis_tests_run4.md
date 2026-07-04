# Hypothesis tests on run4 (N=100/arm, current engine)

## H1 — advantage curve (run4, N=100/arm, current engine)

Cliff's delta on moves-to-win (cognimax − control; negative = CogniMax faster):

- Elo 600: delta = -0.121
- Elo 800: delta = -0.238
- Elo 1000: delta = -0.107
- Elo 1200: delta = -0.269
- Elo 1400: delta = -0.276
- Elo 1600: delta = -0.302
- Elo 1800: delta = -0.261
- Elo 2000: delta = -0.588

Trend (Kendall tau between Elo and delta): **-0.643** — NEGATIVE means advantage GROWS with Elo (opposite of H1 decay prediction).
Permutation test (B=4000): one-sided p (H1 direction: tau>0) = 0.9923; two-sided p = 0.0297.

### Per-band Mann-Whitney U (one-sided: CogniMax fewer moves)

      n_cm  n_ctrl  med_cm  med_ctrl  delta_med  cliff_d    p_mw  p_holm sig
elo                                                                         
600    100      99    21.5      24.0       -2.5  -0.1207  0.0707  0.1414    
800    100      97    22.0      28.0       -6.0  -0.2382  0.0019  0.0058  **
1000    99     100    24.0      26.0       -2.0  -0.1070  0.0963  0.1414    
1200   100     100    24.0      29.0       -5.0  -0.2687  0.0005  0.0026  **
1400    99      97    25.0      34.0       -9.0  -0.2756  0.0004  0.0026  **
1600   100     100    25.0      30.0       -5.0  -0.3024  0.0001  0.0008  **
1800   100      98    27.0      34.0       -7.0  -0.2612  0.0007  0.0030  **
2000   100      95    23.5      37.0      -13.5  -0.5876  0.0000  0.0000  **

## H2 — trap usage and exploitative pressure vs opponent Elo (run4)

### (a) trap decisions per 100 decisions

- Elo 600: 13.15 [11.60, 14.92]
- Elo 800: 14.61 [12.76, 16.61]
- Elo 1000: 13.61 [11.99, 15.36]
- Elo 1200: 14.40 [12.83, 16.11]
- Elo 1400: 15.63 [13.91, 17.43]
- Elo 1600: 12.86 [11.33, 14.49]
- Elo 1800: 12.43 [10.99, 14.05]
- Elo 2000: 16.87 [14.82, 18.96]

Trend: Kendall tau = -0.071, one-sided p (decline with Elo) = 0.4576

### (b) chosen-move blunder_prob

- Elo 600: 0.27 [0.24, 0.30]
- Elo 800: 0.29 [0.27, 0.32]
- Elo 1000: 0.29 [0.26, 0.32]
- Elo 1200: 0.33 [0.30, 0.36]
- Elo 1400: 0.33 [0.30, 0.36]
- Elo 1600: 0.32 [0.29, 0.35]
- Elo 1800: 0.35 [0.32, 0.37]
- Elo 2000: 0.38 [0.35, 0.41]

Trend: Kendall tau = +0.714, one-sided p (decline with Elo) = 0.9970

### (c) trap EV premium (best-trap EV - best-safe EV, decisions with a trap candidate)

- Elo 600: -0.0673 [-0.0760, -0.0590] (n=288)
- Elo 800: -0.0718 [-0.0800, -0.0636] (n=343)
- Elo 1000: -0.0682 [-0.0760, -0.0604] (n=337)
- Elo 1200: -0.0632 [-0.0704, -0.0559] (n=368)
- Elo 1400: -0.0630 [-0.0699, -0.0565] (n=426)
- Elo 1600: -0.0631 [-0.0714, -0.0547] (n=339)
- Elo 1800: -0.0679 [-0.0752, -0.0604] (n=353)
- Elo 2000: -0.0610 [-0.0684, -0.0537] (n=440)

Trend: Kendall tau = +0.357, one-sided p (decline with Elo) = 0.9080

A negative premium = model judges trap worse than safe move against this opponent; H2 predicts premium falls as Elo rises.

## H3 — blunder_prob calibration (Spearman, trap events)

Trap events: 363 (decisions where engine played a trap)
Spearman ρ (chosen_blunder_prob vs Elo): **-0.1878**, p = 0.0003
(Negative ρ = engine demanded higher blunder probability to play traps against weaker opponents — H3 supported if ρ < 0 and significant)

## Live Stockfish verification (run4 positions)

120 positions reconstructed from run4 PGNs; real Stockfish 18 re-run locally at depth 8, multipv 12, Threads 1.
- candidate evals compared: 654
- |logged obj - locally recomputed obj|: median 0.0000, mean 0.0133, 95p 0.0565
- logged top candidate also local top: 78/120
- logged top candidate in local multipv list: 114/120
