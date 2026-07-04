# A1 — Run4 Lambda Sweep: Paired Moves-to-Win Analysis

Data: `cognimax_run/run4/lambda_sweep/results.csv`  
N = 960 rows; arms: ['cognimax_l+0', 'cognimax_l+16', 'cognimax_l-16']; bands: [np.int64(600), np.int64(800), np.int64(1000), np.int64(1200), np.int64(1400), np.int64(1600), np.int64(1800), np.int64(2000)]
Design: paired by (opening_idx, engine_color), N=30 pairs/band.

## 1. Paired moves-to-win: median delta, Wilcoxon, Cliff's delta

*(negative delta = CogniMax faster than control)*

arm                 band    n  med_delta   cliff_d   p_wilcox     p_holm   sig
------------------------------------------------------------------------------
cognimax_l+0         600   30      -4.00     0.367     0.0174     0.1228     *
cognimax_l+0         800   30      -6.00     0.200     0.1288     0.2288      
cognimax_l+0        1000   30      -2.50     0.267     0.0706     0.2288      
cognimax_l+0        1200   30      -8.00     0.433     0.0072     0.0907     *
cognimax_l+0        1400   30      -8.50     0.667     0.0015     0.0289    **
cognimax_l+0        1600   30     -17.00     0.467     0.0008     0.0176    **
cognimax_l+0        1800   30      -3.00     0.067     0.0601     0.2288      
cognimax_l+0        2000   30      -4.50     0.167     0.0458     0.2288     *

cognimax_l+16        600   30      -6.00     0.367     0.0040     0.0634     *
cognimax_l+16        800   30      -6.50     0.600     0.0009     0.0199    **
cognimax_l+16       1000   30      -7.50     0.400     0.0154     0.1228     *
cognimax_l+16       1200   30      -7.00     0.267     0.0064     0.0895     *
cognimax_l+16       1400   30     -12.00     0.367     0.0070     0.0907     *
cognimax_l+16       1600   30     -12.50     0.467     0.0021     0.0382    **
cognimax_l+16       1800   30      -5.00     0.300     0.0553     0.2288      
cognimax_l+16       2000   30      -6.50     0.267     0.0247     0.1480     *

cognimax_l-16        600   30      -5.00     0.467     0.0031     0.0525     *
cognimax_l-16        800   30      -4.00     0.433     0.0071     0.0907     *
cognimax_l-16       1000   30      -5.50     0.267     0.0083     0.0907     *
cognimax_l-16       1200   30     -11.00     0.567     0.0011     0.0228    **
cognimax_l-16       1400   30      -8.00     0.567     0.0012     0.0248    **
cognimax_l-16       1600   30     -14.00     0.667     0.0001     0.0012    **
cognimax_l-16       1800   30      -3.50     0.367     0.0053     0.0802     *
cognimax_l-16       2000   30      -8.50     0.300     0.0134     0.1209     *

## 2. Advantage curve trend: Kendall tau (effect vs Elo per arm)

*Negative tau = advantage grows with Elo (same pattern as run4 main experiment)*

- **cognimax_l+0**: Kendall tau = -0.214, p = 0.5484  (grows with Elo)
- **cognimax_l+16**: Kendall tau = -0.182, p = 0.5330  (grows with Elo)
- **cognimax_l-16**: Kendall tau = -0.286, p = 0.3988  (grows with Elo)

## 3. Trap rate vs Elo per lambda arm (traps played / n_decisions)

arm                   600    800   1000   1200   1400   1600   1800   2000
--------------------------------------------------------------------------
cognimax_l+0         2.00   0.90   2.19   2.48   1.92   1.88   1.95   1.74
cognimax_l+16        1.74   1.99   3.18   3.11   3.82   2.89   4.49   5.20
cognimax_l-16        1.66   1.56   0.94   1.27   0.91   1.76   1.55   1.23

## 4. Moves-to-win vs eval_slope30 paired effect summary

arm                 band  MTW_delta  MTW_p_holm  slope_delta  slope_p_holm
---------------------------------------------------------------------------
cognimax_l+0         600      -4.00      0.1228     0.000418        1.0000
cognimax_l+0         800      -6.00      0.2288     0.001413        1.0000
cognimax_l+0        1000      -2.50      0.2288    -0.006263        1.0000
cognimax_l+0        1200      -8.00      0.0907     0.004030        1.0000
cognimax_l+0        1400      -8.50      0.0289     0.000294        1.0000
cognimax_l+0        1600     -17.00      0.0176     0.002870        1.0000
cognimax_l+0        1800      -3.00      0.2288     0.000732        0.2132
cognimax_l+0        2000      -4.50      0.2288     0.000811        1.0000

cognimax_l+16        600      -6.00      0.0634     0.002549        1.0000
cognimax_l+16        800      -6.50      0.0199     0.000684        1.0000
cognimax_l+16       1000      -7.50      0.1228    -0.004966        1.0000
cognimax_l+16       1200      -7.00      0.0895     0.001306        1.0000
cognimax_l+16       1400     -12.00      0.0907     0.000012        1.0000
cognimax_l+16       1600     -12.50      0.0382     0.001151        0.4378
cognimax_l+16       1800      -5.00      0.2288     0.000383        1.0000
cognimax_l+16       2000      -6.50      0.1480    -0.000452        1.0000

cognimax_l-16        600      -5.00      0.0525     0.000783        1.0000
cognimax_l-16        800      -4.00      0.0907     0.000674        1.0000
cognimax_l-16       1000      -5.50      0.0907    -0.005485        1.0000
cognimax_l-16       1200     -11.00      0.0228     0.002347        1.0000
cognimax_l-16       1400      -8.00      0.0248     0.000524        1.0000
cognimax_l-16       1600     -14.00      0.0012     0.002135        1.0000
cognimax_l-16       1800      -3.50      0.0802     0.000589        1.0000
cognimax_l-16       2000      -8.50      0.1209     0.001794        1.0000

## 5. Notes

- Arms faster than control (median_delta < 0): cognimax_l+0: 8/8 bands, cognimax_l+16: 8/8 bands, cognimax_l-16: 8/8 bands
- Cells significant at Holm p<0.05: 7
- Cells nominally significant (raw p<0.05, pre-Holm): 20

Sweep3 (8 games/arm) showed lambda=+16 fastest. This paired analysis 
at N=30 pairs/band is the highest-power lambda comparison available.