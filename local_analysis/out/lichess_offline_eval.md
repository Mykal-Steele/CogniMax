# Lichess Offline Evaluation – X7

> **Simulation mode**: results below use synthetic data with a planted 4pp SCES effect. Run with `DOWNLOAD_DATA=True` and a valid Lichess URL for real analysis.

Tests whether SCES-endorsed moves lead to more opponent errors than
Stockfish top moves, using real (or simulated) positions from rated games.

**Filters**: move 12–35, |eval| < 0.30, rated game ≥ 30 moves, SCES ≠ Stockfish
**Endpoint**: opponent makes an error (Δeval ≥ 0.15) within 5 moves

## Per-band raw error rates

|   band |   n |   n_sces |   n_sf |   error_rate_sces |   error_rate_sf | underpowered   |
|-------:|----:|---------:|-------:|------------------:|----------------:|:---------------|
|    600 | 500 |      250 |    250 |             0.248 |           0.272 | False          |
|    800 | 500 |      238 |    262 |             0.324 |           0.275 | False          |
|   1000 | 500 |      244 |    256 |             0.258 |           0.219 | False          |
|   1200 | 500 |      244 |    256 |             0.291 |           0.199 | False          |
|   1400 | 500 |      230 |    270 |             0.296 |           0.207 | False          |
|   1600 | 500 |      259 |    241 |             0.216 |           0.195 | False          |
|   1800 | 500 |      256 |    244 |             0.195 |           0.176 | False          |
|   2000 | 500 |      256 |    244 |             0.211 |           0.156 | False          |


## Logistic regression

Formula: `opponent_error ~ endorser + opponent_elo_z + time_z + C(game_phase)`

| Predictor | Coef | OR | 95% CI | p |
|---|---|---|---|---|
| endorser (SCES vs SF) | 0.239 | 1.269 | [1.095, 1.471] | 0.0016 |

SCES endorsement is associated with significantly more opponent errors (OR = 1.269, p = 0.0016).

## Notes

- Primary test is logistic regression with Elo and time covariates.
- Fisher's exact test per band is a secondary check (not shown — high false positive risk).
- Apply Holm correction across the 8 per-band comparisons for confirmatory claims.
