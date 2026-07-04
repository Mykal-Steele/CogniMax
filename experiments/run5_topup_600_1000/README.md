# Run 5 — Paired top-up at 600 and 1000 Elo

Run 4 found statistically significant speed advantages at 6/8 bands (unpaired Mann-Whitney
U). The 600-band (p=0.071) and 1000-band (p=0.096) fell just short, despite median
deltas of −2.5 and −2.0 moves in the right direction. Kaplan-Meier log-rank is
significant at 1000 (p=0.020) but not at 600 (p=0.087).

Run 5 uses a **fresh paired design** (same opening played by both arms) rather than
resuming run4's unpaired games. Paired design removes between-opening variance and
achieves 80% power at ~60–80 pairs vs ~458 unpaired games.

## Configuration

| Parameter | Value |
|---|---|
| `ELO_BANDS` | `[600, 1000]` |
| `N_OPENINGS_LAMBDA` | 40 (40 openings × 2 colors = 80 pairs) |
| `LAMBDA_SCHEDULE` | `{}` (= LAMBDA=0.0, identical to run4) |
| `ROOT_MULTIPV` | 12 (match run4 for comparability) |
| All other parameters | Run 4 config (`config_hash: 8ce49c2e9f` logic) |

Run 4 unpaired data (n=100/arm) is reported alongside but NOT included in the
paired analysis.

## Primary endpoint

Paired Wilcoxon signed-rank on moves-to-win at 600 and 1000, Holm-corrected.
Effect size: rank-biserial r = Z/√N (not Cliff's delta — that is for unpaired tests).
Secondary: KM log-rank co-primary at 1000-band.

## Decision rules

- Both significant → H1 confirmed at all 8 bands
- Only 600 → 7/8 confirmed; note genuine but small effect at 1000
- Neither → pivot primary claim to trend test across all 8 bands

## Output

Results to `cognimax_run/run5/`.
