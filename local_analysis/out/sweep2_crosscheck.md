# sweep2 cross-check vs preregistered predictions

Input: /home/oakar/Downloads/cognimax_results_sweep2, 255 games, arms: ['baseline', 'candidate', 'cm_DEPTH_LIMIT_4', 'cm_DEPTH_LIMIT_5', 'cm_EV_TIEBREAK_MAX_0.06', 'cm_EV_TIEBREAK_MAX_0.08', 'cm_K_PROVOCATIVE_0', 'cm_K_PROVOCATIVE_2', 'cm_K_PROVOCATIVE_6', 'cm_K_TOP_3', 'cm_K_TOP_6', 'cm_LEAF_NODES_10000', 'cm_LEAF_NODES_6000', 'cm_PROB_THRESHOLD_0.05', 'cm_PROB_THRESHOLD_0.08', 'cognimax']

Default arm median 21.5 (n=20); control 25.0 (n=20).

## P1: LEAF_NODES 10k/6k arms ~ default
- cm_LEAF_NODES_10000: median 23.0 (n=15) vs default 21.5; MW p=0.664
- cm_LEAF_NODES_6000: median 25.0 (n=15) vs default 21.5; MW p=0.151

## P3: K_TOP 6 >= K_TOP 4 (default)
- cm_K_TOP_6: median 22.0 (n=10) vs default 21.5; MW p=0.757
- cm_K_TOP_3: median 24.5 (n=10) vs default 21.5; MW p=0.774

## P4: K_PROVOCATIVE 0 loses little speed but kills trap rate
- cm_K_PROVOCATIVE_0: median 24.5 (n=10) vs default 21.5; MW p=0.691
- cm_K_PROVOCATIVE_2: median 20.0 (n=10) vs default 21.5; MW p=0.466
- cm_K_PROVOCATIVE_6: median 28.0 (n=9) vs default 21.5; MW p=0.246

## P5: DEPTH 4/5: no detectable gain at their n
- cm_DEPTH_LIMIT_4: median 25.0 (n=10) vs default 21.5; MW p=0.691
- cm_DEPTH_LIMIT_5: median 31.0 (n=5) vs default 21.5; MW p=0.759

## P6: EV_TIEBREAK 0.06/0.08 ~ default (near-replicates, R1)
- cm_EV_TIEBREAK_MAX_0.06: median 25.0 (n=15) vs default 21.5; MW p=0.920
- cm_EV_TIEBREAK_MAX_0.08: median 26.0 (n=15) vs default 21.5; MW p=0.385

## P2/P7: PROB_THRESHOLD arms; candidate vs control
- cm_PROB_THRESHOLD_0.05: median 22.0 (n=15) vs default 21.5; MW p=0.907
- cm_PROB_THRESHOLD_0.08: median 20.0 (n=15) vs default 21.5; MW p=0.442
- candidate: median 21.5 (n=20) vs default 21.5; MW p=0.735

## P2 shape arms (candidate config at 600/1800 vs control)
- elo 600 candidate: median 22.0 (n=10)
- elo 600 baseline: median 21.0 (n=10)
- elo 1800 candidate: median 26.5 (n=10)
- elo 1800 baseline: median 32.0 (n=10)

## P8 reminder
Any per-arm significance with |delta| < ~6 moves at n<=20 should not survive Holm correction (study B power floor) - verify before believing it.