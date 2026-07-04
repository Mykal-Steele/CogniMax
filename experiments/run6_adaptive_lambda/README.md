# Run 6 — Adaptive Lambda: Elo-Scheduled Risk Factor

Every prior run used a fixed lambda=0. Run 4's built-in lambda sweep (N=30 pairs/band)
showed **all three lambda arms beat control** at all 8 bands. λ=−16 was the most
significant arm: 4 Holm-corrected cells significant, best p=0.0012 at 1600.

Run 6 tests an Elo-scheduled lambda to produce a flatter, more uniformly significant
advantage curve.

## Lambda schedule

| Elo band | λ | Rationale |
|----------|---|-----------|
| 600  | **−16** | A1 most significant at 600; risk-averse against freely-blundering opponents |
| 800  | −4  | Slightly cautious |
| 1000 | 0   | Neutral (run4 default) |
| 1200 | +4  | Slightly aggressive |
| 1400 | +8  | Aggressive |
| 1600 | +10 | More aggressive |
| 1800 | +12 | Very aggressive |
| 2000 | +12 | Very aggressive |

In `build_notebook.py`:
```python
LAMBDA_SCHEDULE = {600: -16, 800: -4, 1000: 0, 1200: 4, 1400: 8, 1600: 10, 1800: 12, 2000: 12}
```

## Configuration

| Parameter | Value |
|---|---|
| `ELO_BANDS` | `[600, 800, 1000, 1200, 1400, 1600, 1800, 2000]` |
| `GAMES_PER_CONDITION` | 100 (paired protocol) |
| `ROOT_MULTIPV` | 12 (match run4) |
| All other parameters | Run 4 config |

## Primary endpoint

Advantage curve slope: regression of (CM_median − ctrl_median) on Elo band.
Compare slope to run4 — flatter = adaptive schedule working.

## Output

Results to `cognimax_run/run6/`.
