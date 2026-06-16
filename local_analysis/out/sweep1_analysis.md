# Sweep1 raw-data analysis

Source: `/home/oakar/Downloads/cognimax_results_sweep1` (config_hash 9db725277e, anchor Elo 800, 10 games/arm). Engine: unified K_ROOT=8, EV_TIEBREAK_MAX/MIN=0.04/0.01 (Elo-linear band), MAX_SACRIFICE=0.15, PROB_THRESHOLD=0.02, LEAF_NODES=20000, DEPTH_LIMIT=3; control = Stockfish depth 8.

ev_tiebreak(800) at defaults = 0.035714 (exact linear formula, not the 0.0367 approximation).

## Section 1 — Stage-1 claim verification (recomputed from raw results.csv)

Games: 151 total. Two sec/move definitions: `spm_engine` = mean engine `time_ms`/1000 from moves.csv (pure think time); `spm_wall` = mean over games of duration_sec/num_moves (the sweep_summary.csv definition; includes opponent inference). Rankings agree under both.

```
                         games  win_rate  mtw_median  mtw_mean  spm_engine  spm_wall  traps_played  traps_rejected  p_vs_default  cliffs_delta  p_holm
arm                                                                                                                                                   
cm_K_ROOT_4                 10       1.0        18.0      19.1       4.375     4.896             3              19        0.0743          0.39   0.966
cm_LEAF_NODES_10000         10       1.0        20.0      24.4       5.343     5.777             4              40        0.3662          0.10   1.000
cm_DEPTH_LIMIT_5             1       1.0        20.0      20.0      48.794    48.970             0               2           NaN           NaN     NaN
cm_PROB_THRESHOLD_0.05      10       1.0        20.0      19.2       4.582     5.005             4              23        0.0985          0.35   1.000
cm_EV_TIEBREAK_MAX_0.06     10       1.0        21.0      23.8       6.694     7.036             4              32        0.4547          0.04   1.000
baseline                    10       1.0        21.0      22.6       0.037     0.362             0               0           NaN           NaN     NaN
cm_K_ROOT_10                10       1.0        21.5      21.6       8.979     9.360             3              42        0.3113          0.14   1.000
cm_MAX_SACRIFICE_0.25       10       1.0        22.5      22.9       7.764     8.000             9              22        0.4100          0.07   1.000
cm_MAX_SACRIFICE_0.2        10       1.0        24.0      23.2       7.869     8.191             8              35        0.5000          0.01   1.000
cognimax                    10       1.0        24.0      24.3       7.458     7.989             7              27           NaN           NaN     NaN
cm_MAX_SACRIFICE_0.1        10       1.0        25.0      26.7       7.180     7.552             1              38        0.5901         -0.05   1.000
cm_PROB_THRESHOLD_0.01      10       1.0        26.5      29.8       9.401     9.778             5              33        0.9483         -0.42   1.000
cm_K_ROOT_6                 10       1.0        26.5      26.0       5.364     5.636             6              29        0.7021         -0.13   1.000
cm_K_INNER_1                10       1.0        27.0      28.5       4.723     5.144             7              37        0.6752         -0.11   1.000
cm_K_INNER_3                10       1.0        28.5      29.0       9.423     9.629             2              33        0.9199         -0.36   1.000
cm_EV_TIEBREAK_MAX_0.02     10       1.0        31.0      28.3       7.410     7.835             6              28        0.8379         -0.25   1.000
```

Cross-check vs sweep_summary.csv (absolute differences; `d_spm` compares my recomputed wall-clock spm to the summary's, since that is the summary's definition):

```
                         d_median  d_mean  d_winrate  d_spm  d_traps  d_p  d_p_holm
arm                                                                                
cm_K_ROOT_4                   0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_LEAF_NODES_10000           0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_DEPTH_LIMIT_5              0.0     0.0        0.0    0.0      0.0  NaN       NaN
cm_PROB_THRESHOLD_0.05        0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_EV_TIEBREAK_MAX_0.06       0.0     0.0        0.0    0.0      0.0  0.0       0.0
baseline                      0.0     0.0        0.0    0.0      0.0  NaN       NaN
cm_K_ROOT_10                  0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_MAX_SACRIFICE_0.25         0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_MAX_SACRIFICE_0.2          0.0     0.0        0.0    0.0      0.0  0.0       0.0
cognimax                      0.0     0.0        0.0    0.0      0.0  NaN       NaN
cm_MAX_SACRIFICE_0.1          0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_PROB_THRESHOLD_0.01        0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_K_ROOT_6                   0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_K_INNER_1                  0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_K_INNER_3                  0.0     0.0        0.0    0.0      0.0  0.0       0.0
cm_EV_TIEBREAK_MAX_0.02       0.0     0.0        0.0    0.0      0.0  0.0       0.0
```

Max discrepancy across all cells: 0.000000 — sweep_summary.csv is faithful to the raw data.

### Claim verdicts

**(a) Default slower than control, median 24 vs 21** — recomputed: default median 24, control median 21. **VERIFIED**

**(b) Leads PROB_THRESHOLD 0.05 / LEAF_NODES 10000 / EV_TIEBREAK_MAX 0.06 all cheaper per move (and better than default)** — **VERIFIED**
  - cm_PROB_THRESHOLD_0.05: median 20 (default 24), engine think 4.58s/move (default 7.46; wall 5.00 vs 7.99) -> cheaper, better median
  - cm_LEAF_NODES_10000: median 20 (default 24), engine think 5.34s/move (default 7.46; wall 5.78 vs 7.99) -> cheaper, better median
  - cm_EV_TIEBREAK_MAX_0.06: median 21 (default 24), engine think 6.69s/move (default 7.46; wall 7.04 vs 7.99) -> cheaper, better median

**(c) K_ROOT 4 beat 10 beat 6** — medians: K4 18, K10 21.5, K6 26.5 (means 19.1 / 21.6 / 26.0). **VERIFIED** (non-monotone in K, as claimed)

**(d) Nothing significant at n=10 (Holm)** — min recomputed Holm-adjusted p = 0.966 (smallest raw p = 0.0743, cm_K_ROOT_4). **VERIFIED**

## Section 2 — Live EV_TIEBREAK rule test (the band's first live validation)

### 2a. EV identity check (ev == sum(p*value) over logged replies)

- decisions: 3096 (player=cognimax, detail_json present, forced_mate/only_move excluded)
- candidates with replies: 20733 (0 empty-reply candidates skipped)
- median |diff| = 0.0000, 95th pct = 0.0002, max = 0.0004
- fraction within 0.001: 100.0%
- VERDICT: logged ev is still the single-level sum(p*value); replay is trustworthy.

### 2b. Selection-rule reproduction of logged move_uci

Decisions: 3096 (all cognimax arms pooled; arm-specific band for the EV_TIEBREAK_MAX 0.02/0.06 arms; default band 0.0357, 0.02-arm 0.0186, 0.06-arm 0.0529).

- pure argmax(ev) raw reproduction: 1947/3096 = 0.6289
- full band rule (contenders within ev_tiebreak, max (blunder_prob, ev)): 2157/3096 = 0.6967
- logged move CONSISTENT with full rule (ties at 4-dp precision allowed): 3096/3096 = 1.0000
- logged move has max candidate ev: 2891/3096 = 0.9338
- decisions with a UNIQUE max-ev candidate: 1088; argmax reproduces 884/1088 = 0.8125 of them

**Where the two rules disagree** (full-rule pick is not a max-ev candidate):

- disagreements: 205/3096 = 0.0662
- log matches the FULL BAND RULE: 205/205 = 1.0000
- log matches pure argmax(ev) instead: 0/205 = 0.0000
- log matches neither: 0/205
- decisions where the logged move is NOT a max-ev candidate (impossible under pure argmax): 205; full band rule predicts exactly those moves in 205/205 = 1.0000

**VERDICT: the Elo-linear EV_TIEBREAK band was LIVE in the sweep1 engine** — on rule-discriminating decisions the log overwhelmingly follows the band rule, and pure argmax cannot explain the non-max-ev choices. (Contrast run2, where argmax was consistent with 100% of choices and the band rule was contradicted in 6.8%.)

## Section 3 — MAX_SACRIFICE trap gradient

```
                                 arm  decisions  traps_played_per100  traps_rejected_per100  traps_played_total  traps_rejected_total  mtw_median  mtw_mean  sec_per_move  mean_obj_cost  p95_obj_cost  max_obj_cost
MAX_SACRIFICE                                                                                                                                                                                                       
0.10            cm_MAX_SACRIFICE_0.1        267               0.3745                14.2322                   1                    38        25.0      26.7        7.1803         0.0025        0.0176        0.0895
0.15                        cognimax        243               2.8807                11.1111                   7                    27        24.0      24.3        7.4582         0.0042        0.0332        0.1035
0.20            cm_MAX_SACRIFICE_0.2        232               3.4483                15.0862                   8                    35        24.0      23.2        7.8688         0.0055        0.0410        0.1925
0.25           cm_MAX_SACRIFICE_0.25        229               3.9301                 9.6070                   9                    22        22.5      22.9        7.7640         0.0055        0.0271        0.2120
```

- `mean_obj_cost` = mean over decisions of (best candidate obj − chosen obj): win-expectation given up per move vs the objectively best candidate in the pool.
- denominator = ALL cognimax decisions in moves.csv (incl. forced_mate/only_move).

Interpretation: trap activity rises 0.37 -> 3.93 played per 100 decisions from 0.10 to 0.25; objective cost per move goes 0.0025 -> 0.0055; speed 7.18s -> 7.76s; moves-to-win medians 25 / 24 / 24 / 22.5.

## Section 4 — Calibration on the sweep1 engine (default arm, Elo 800)

```
                          decisions  coverage  blunder_pred  blunder_real  n_covered
set                                                                                 
default arm                     213    0.8873        0.2115        0.2063        189
all cognimax arms pooled       3096    0.9054        0.2531        0.2540       2803
```

Methodology identical to run2 Study A (predictor_calibration.py): coverage = actual maia reply inside the chosen move's logged (pruned) reply set; blunder calibration on covered rows only, realized = (actual reply's logged value > best safe objective, strict >).

Run2 reference, 800 band: coverage **0.9140**, blunder_pred **0.2474**, blunder_real **0.2475** (n=221).

Sweep1 default arm: coverage **0.8873**, blunder_pred **0.2115**, blunder_real **0.2063** (n=213 decisions, 189 covered). Gap pred-real = +0.0052.

## Section 5 — Cost model: which knob buys the most speed?

```
              knob     value                     arm  sec_per_move  delta_vs_default  pct_vs_default  mtw_median           note
0       LEAF_NODES  20000.00                cognimax         7.458             0.000           0.000        24.0               
1       LEAF_NODES  10000.00     cm_LEAF_NODES_10000         5.343            -2.115         -28.360        20.0               
2           K_ROOT      4.00             cm_K_ROOT_4         4.375            -3.083         -41.339        18.0               
3           K_ROOT      6.00             cm_K_ROOT_6         5.364            -2.094         -28.073        26.5               
4           K_ROOT      8.00                cognimax         7.458             0.000           0.000        24.0               
5           K_ROOT     10.00            cm_K_ROOT_10         8.979             1.521          20.393        21.5               
6   PROB_THRESHOLD      0.01  cm_PROB_THRESHOLD_0.01         9.401             1.943          26.052        26.5               
7   PROB_THRESHOLD      0.02                cognimax         7.458             0.000           0.000        24.0               
8   PROB_THRESHOLD      0.05  cm_PROB_THRESHOLD_0.05         4.582            -2.876         -38.562        20.0               
9          K_INNER      1.00            cm_K_INNER_1         4.723            -2.735         -36.677        27.0               
10         K_INNER      2.00                cognimax         7.458             0.000           0.000        24.0               
11         K_INNER      3.00            cm_K_INNER_3         9.423             1.965          26.349        28.5               
12     DEPTH_LIMIT      3.00                cognimax         7.458             0.000           0.000        24.0               
13     DEPTH_LIMIT      5.00        cm_DEPTH_LIMIT_5        48.794            41.336         554.241        20.0  n=1 game only
```

Speed elasticity around the default (per unit of knob change, cheapening direction):

- LEAF_NODES 20000->10000: 7.46 -> 5.34 s/move (-28.4%)
- K_ROOT 8->4: 7.46 -> 4.38 s/move (-41.3%)
- K_ROOT 8->6: 7.46 -> 5.36 s/move (-28.1%)
- PROB_THRESHOLD 0.02->0.05: 7.46 -> 4.58 s/move (-38.6%)
- K_INNER 2->1: 7.46 -> 4.72 s/move (-36.7%)

- DEPTH_LIMIT 3->5: 7.46 -> 48.79 s/move (6.5x, n=1 game — ruinously expensive)

## Implications for run3 config

1. **The EV_TIEBREAK band is live and behaves as designed** (Section 2): it is safe to treat EV_TIEBREAK_MAX as a real behavioral knob in run3; the run2-era caveat that the band 'may not exist' no longer applies.
2. **Cheapest big speed lever: K_ROOT 8->4 (-41%) then PROB_THRESHOLD 0.02->0.05 (-39%) then LEAF_NODES 20000->10000 (-28%)** (Section 5), and all three also had better moves-to-win medians than default at n=10 — speed and play quality point the same way; avoid DEPTH_LIMIT>3 and K_INNER 3.
3. **MAX_SACRIFICE buys trap volume roughly linearly (0.4 -> 3.9 played/100 decisions from 0.10->0.25)** but the objective cost per move and conversion speed numbers in Section 3 decide whether it is worth it; at n=10 no MAX_SACRIFICE level separated on moves-to-win, so keep 0.15 default unless run3 explicitly powers this contrast.
4. **Calibration held on the new engine** (Section 4: coverage 0.887, blunder pred 0.212 vs real 0.206; run2: 0.914 / 0.247 / 0.248) — the run2-era Study A conclusions transfer; no recalibration needed before run3.
5. **n=10 is far too small for moves-to-win contrasts** (Section 1d: nothing survives Holm; smallest raw p ~0.07): run3 should concentrate games on few arms (or the composite candidate arm) rather than another wide OFAT grid.

