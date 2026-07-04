# Win-Rate Balance and Survival Analysis – Run 4 (X5)

## Part 1: Win-rate balance (C5 guard)

|   band |   cm_n |   ctrl_n |   cm_winrate |   ctrl_winrate |   wr_diff |   cm_drawrate |   ctrl_drawrate | flagged   |
|-------:|-------:|---------:|-------------:|---------------:|----------:|--------------:|----------------:|:----------|
|    600 |    100 |      100 |         1    |           0.99 |      0.01 |          0    |            0.01 | False     |
|    800 |    100 |      100 |         1    |           0.97 |      0.03 |          0    |            0.03 | False     |
|   1000 |    100 |      100 |         0.99 |           1    |     -0.01 |          0.01 |            0    | False     |
|   1200 |    100 |      100 |         1    |           1    |      0    |          0    |            0    | False     |
|   1400 |    100 |      100 |         0.99 |           0.97 |      0.02 |          0.01 |            0.03 | False     |
|   1600 |    100 |      100 |         1    |           1    |      0    |          0    |            0    | False     |
|   1800 |    100 |      100 |         1    |           0.98 |      0.02 |          0    |            0.02 | False     |
|   2000 |    100 |      100 |         1    |           0.95 |      0.05 |          0    |            0.05 | True      |

**C5 alert**: bands [2000] show >5pp win-rate difference between CogniMax and control. Moves-to-win comparisons at these bands may be confounded by survivor bias (CogniMax wins more often, so its mean game length is shorter for a different reason than faster finishes).

## Part 2: Kaplan-Meier survival analysis

Endpoint: engine wins by checkmate. Draws and losses are right-censored.
Time variable: `num_moves`.

|   band |   cm_wins |   ctrl_wins |   logrank_p |   cm_median_survival |   ctrl_median_survival |
|-------:|----------:|------------:|------------:|---------------------:|-----------------------:|
|    600 |       100 |          99 |      0.0873 |                   21 |                     24 |
|    800 |       100 |          97 |      0.0008 |                   22 |                     28 |
|   1000 |        99 |         100 |      0.0197 |                   24 |                     26 |
|   1200 |       100 |         100 |      0.0011 |                   24 |                     29 |
|   1400 |        99 |          97 |      0.0001 |                   25 |                     35 |
|   1600 |       100 |         100 |      0.0003 |                   25 |                     30 |
|   1800 |       100 |          98 |      0      |                   27 |                     34 |
|   2000 |       100 |          95 |      0      |                   23 |                     38 |

Log-rank test significant (p < 0.05) at bands: [800, 1000, 1200, 1400, 1600, 1800, 2000]. CogniMax wins with fewer moves at these Elo levels.

![KM curves](km_curves_run4.png)
