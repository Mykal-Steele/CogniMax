# Coverage vs Win-Rate Advantage – Run 4 (X4)

Tests whether bands where maia3 covers more actual opponent replies show
larger CogniMax win-rate advantage (Cliff's delta).

## Per-band table

|   band |   n_decisions |   coverage |   pred_mass |   cliffs_delta |   n_cm_games |   n_ctrl_games |
|-------:|--------------:|-----------:|------------:|---------------:|-------------:|---------------:|
|    600 |          1912 |     0.7652 |           1 |           0.01 |          100 |            100 |
|    800 |          2076 |     0.8333 |           1 |           0.03 |          100 |            100 |
|   1000 |          2212 |     0.8504 |           1 |          -0.01 |          100 |            100 |
|   1200 |          2288 |     0.8448 |           1 |           0    |          100 |            100 |
|   1400 |          2432 |     0.8639 |           1 |           0.02 |          100 |            100 |
|   1600 |          2353 |     0.8687 |           1 |           0    |          100 |            100 |
|   1800 |          2585 |     0.8843 |           1 |           0.02 |          100 |            100 |
|   2000 |          2337 |     0.8982 |           1 |           0.05 |          100 |            100 |

## Correlation

- **Spearman ρ (raw)** = 0.301, p = 0.4684  (n = 8 bands)
- **Partial ρ | Elo** = -0.262, p = 0.5309

### Interpretation
A positive ρ supports the mechanism hypothesis: SCES advantage is driven
partly by predictor coverage — when the chance node can anticipate the opponent's
actual reply, it exploits that information. A null or negative ρ would suggest
advantage comes from other factors (e.g., blunder probability ranking).

![Coverage scatter](coverage_vs_advantage.png)
