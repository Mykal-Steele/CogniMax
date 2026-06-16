# Local paired pilot - PREREGISTERED analysis results

games: 120; bands: [np.int64(600), np.int64(1600)]; openings/band: {600: 15, 1600: 15}

## Sanity gates

                n  win_rate  decisive  med_moves
band arm                                        
600  baseline  30     0.983     0.967       27.0
     cognimax  30     1.000     1.000       25.0
1600 baseline  30     1.000     1.000       34.0
     cognimax  30     1.000     1.000       30.5

## Band 600

- paired cells: 30; both-decisive cells: 29
- **E1 moves-to-win paired delta**: median -1.0 [boot 95% -5.0, +2.0], Wilcoxon one-sided (faster) p=0.3208
- **E3 eval-slope paired delta**: median +0.0001 [boot 95% -0.0007, +0.0004], Wilcoxon one-sided (steeper) p=0.3404

## Band 1600

- paired cells: 30; both-decisive cells: 30
- **E1 moves-to-win paired delta**: median -2.5 [boot 95% -13.5, +9.5], Wilcoxon one-sided (faster) p=0.2112
- **E3 eval-slope paired delta**: median +0.0006 [boot 95% -0.0003, +0.0011], Wilcoxon one-sided (steeper) p=0.0975

E1 Holm-corrected: {np.int64(1600): np.float64(0.4223), np.int64(600): np.float64(0.4223)}
E3 Holm-corrected: {np.int64(1600): np.float64(0.195), np.int64(600): np.float64(0.3404)}

## E2 - advantage shape (two-sided by design)

median paired delta at 600: -1.0; at 1600: -2.5; MW two-sided p=0.5290
(H1-decay predicts the advantage larger at the LOW band; the floor-effect account predicts the opposite.)

## E4 - H2 trap activity (CogniMax arm)

- band 600: traps/100 decisions = 9.90 (game-level SD 14.55); mean chosen blunder_prob = 0.241
- band 1600: traps/100 decisions = 14.74 (game-level SD 8.95); mean chosen blunder_prob = 0.325
- trap-rate difference (600 - 1600): -4.84/100 [boot 95% -10.47, +1.67] (H2 predicts > 0)
- blunder_prob 600 vs 1600: MW two-sided p=0.0292
