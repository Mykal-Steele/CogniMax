# R4 - QUICK_EVAL_NODES (10k) vs 200k reference for the induced-error label (>= 0.1 win-exp)

600 opponent replies. Label agreement 0.9817 (false-positive 0.0050, false-negative 0.0133); delta MAE 0.0069; r=0.897.

      label_agreement  err_rate_quick  err_rate_ref
band                                               
600            1.0000          0.0175        0.0175
800            1.0000          0.0282        0.0282
1000           1.0000          0.0417        0.0417
1200           0.9610          0.0649        0.0519
1400           0.9737          0.0395        0.0658
1600           1.0000          0.0250        0.0250
1800           0.9583          0.0694        0.1111
2000           0.9684          0.0211        0.0316

Verdict: if agreement >= ~0.95 and per-band error rates match, study F's metric and run3's secondary endpoint are trustworthy at QUICK_EVAL_NODES=10000.
