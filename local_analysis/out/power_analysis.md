# Study B - variance & power analysis (run2, old engine)

moves-to-win statistics use WON games only; delta_mean = cognimax - baseline (negative = CogniMax faster).

      baseline_n  baseline_winrate  baseline_mtw_med  baseline_mtw_mean  baseline_mtw_sd  cognimax_n  cognimax_winrate  cognimax_mtw_med  cognimax_mtw_mean  cognimax_mtw_sd  delta_mean  pooled_sd  mw_p_run2  n_for_observed_delta  n_for_3move_delta  detectable_at_n100
elo                                                                                                                                                                                                                                                                        
600           10               1.0              22.5              23.60             9.38          10               1.0              21.5               21.6             7.72       -2.00       8.55       0.68                   333                148                3.65
800           10               1.0              26.5              25.80             8.84          10               1.0              25.5               24.8             7.42       -1.00       8.13       0.88                  1202                134                3.47
1000          10               1.0              29.5              35.70            18.88          10               1.0              22.5               25.2             9.54      -10.50      14.21       0.14                    34                408                6.06
1200          10               1.0              32.0              32.20             7.02          10               1.0              24.0               24.8            10.08       -7.40       8.55       0.07                    25                148                3.64
1400          10               0.9              36.0              34.22            10.18          10               1.0              28.0               26.8             8.90       -7.42       9.54       0.18                    31                184                4.07
1600          10               1.0              47.0              45.70            13.85          10               1.0              29.0               34.0            12.78      -11.70      13.31       0.05                    24                358                5.68
1800          10               1.0              38.5              40.20            15.61          10               1.0              26.5               26.2             6.25      -14.00      10.93       0.01                    12                242                4.66
2000          10               1.0              39.0              39.40            10.78          10               1.0              30.0               31.8            10.06       -7.60      10.42       0.17                    35                220                4.44

Win-rate Wilson 95% CI half-width at p=0.9: n=10 -> ±0.19, n=30 -> ±0.11, n=100 -> ±0.06

- n_for_observed_delta / n_for_3move_delta: games per arm for 80% power, Mann-Whitney (ARE-adjusted), alpha=.05 two-sided.
- detectable_at_n100: smallest moves-to-win difference detectable with 100 games/arm at 80% power.
