# Objectivity Loss – Run 4 (X3)

For each CogniMax decision: `obj_loss = best_obj – chosen_obj`.
Positive loss = engine deliberately chose a sub-optimal (by Stockfish) move,
presumably to maximize blunder probability or lay a trap.

Red = trap move, blue = safe move in scatter plots.

## Per-band summary

|   band |    n |   mean_obj_loss |   median_obj_loss |   frac_nontrivial_sacrifice |   n_trap_moves |   trap_paid_off_frac |   spearman_obj_loss_vs_ev |   p_spearman |
|-------:|-----:|----------------:|------------------:|----------------------------:|---------------:|---------------------:|--------------------------:|-------------:|
|    600 | 1912 |          0.0041 |                 0 |                       0.025 |             35 |                    0 |                    -0.562 |            0 |
|    800 | 2076 |          0.0036 |                 0 |                       0.026 |             44 |                    0 |                    -0.505 |            0 |
|   1000 | 2212 |          0.0037 |                 0 |                       0.024 |             44 |                    0 |                    -0.507 |            0 |
|   1200 | 2288 |          0.0035 |                 0 |                       0.022 |             41 |                    0 |                    -0.487 |            0 |
|   1400 | 2432 |          0.0042 |                 0 |                       0.028 |             55 |                    0 |                    -0.479 |            0 |
|   1600 | 2353 |          0.0032 |                 0 |                       0.019 |             37 |                    0 |                    -0.449 |            0 |
|   1800 | 2585 |          0.0033 |                 0 |                       0.017 |             33 |                    0 |                    -0.438 |            0 |
|   2000 | 2337 |          0.0049 |                 0 |                       0.037 |             74 |                    0 |                    -0.414 |            0 |

## Interpretation

- **mean_obj_loss > 0** at all bands: SCES consistently sacrifices some objective
  quality per move.
- **frac_nontrivial_sacrifice**: fraction of decisions where obj_loss > 0.05 pawns.
- **trap_paid_off_frac**: fraction of trap moves where EV > median safe EV
  (trap sacrifice was worth it in expectation).
- **spearman_obj_loss_vs_ev**: correlation between sacrifice size and EV gained.
  Negative ρ means large sacrifices don't yield proportionally more EV — X3 alert.

![Scatter](objectivity_loss_scatter_run4.png)
