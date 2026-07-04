# Study B - variance & power analysis (run4, N=100/arm)

moves-to-win statistics use WON games only; delta_mean = cognimax - baseline (negative = CogniMax faster).

      baseline_n  baseline_winrate  baseline_mtw_med  baseline_mtw_mean  baseline_mtw_sd  cognimax_n  cognimax_winrate  cognimax_mtw_med  cognimax_mtw_mean  cognimax_mtw_sd  delta_mean  pooled_sd  mw_p_run2  n_for_observed_delta  n_for_3move_delta  detectable_at_n100
elo                                                                                                                                                                                                                                                                        
600          100              0.99              24.0              23.72             9.79         100              1.00              21.5              21.90             8.45       -1.82       9.12       0.14                   458                168                3.89
800          100              0.97              28.0              27.29            11.27         100              1.00              22.0              23.47             9.16       -3.82      10.21       0.00                   130                211                4.35
1000         100              1.00              26.0              27.21            11.88         100              0.99              24.0              24.74             8.31       -2.47      10.09       0.19                   303                206                4.30
1200         100              1.00              29.0              31.10            12.25         100              1.00              24.0              25.56            10.06       -5.54      11.15       0.00                    74                252                4.75
1400         100              0.97              34.0              33.61            13.47         100              0.99              25.0              27.40            11.14       -6.20      12.31       0.00                    72                306                5.25
1600         100              1.00              30.0              32.97            13.26         100              1.00              25.0              26.37            10.72       -6.60      11.99       0.00                    60                291                5.11
1800         100              0.98              34.0              36.22            16.58         100              1.00              27.0              28.40            10.00       -7.82      13.29       0.00                    53                357                5.67
2000         100              0.95              37.0              40.08            15.54         100              1.00              23.5              26.08            10.02      -14.00      12.78       0.00                    16                330                5.45

Win-rate Wilson 95% CI half-width at p=0.9: n=10 -> ±0.19, n=30 -> ±0.11, n=100 -> ±0.06

- n_for_observed_delta / n_for_3move_delta: games per arm for 80% power, Mann-Whitney (ARE-adjusted), alpha=.05 two-sided.
- detectable_at_n100: smallest moves-to-win difference detectable with 100 games/arm at 80% power.
