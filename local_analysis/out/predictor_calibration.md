# Study A - predictor & blunder calibration (run2)

Decisions analyzed: 1925 (CogniMax moves with detail_json and an actual opponent reply). Reply observations: 13054.

Note: the opponent samples the same maia3 policy the predictor uses, so deviation here = truncation (top-20) + pruning (p>=0.02) + renormalization + eval noise, not 'human unpredictability'.

## Per-band summary

      decisions  coverage  pred_mass  p_actual_mean  top1_acc  p_top1  log_loss  blunder_pred blunder_real  reply_ECE
elo                                                                                                                  
600         177    0.8757        1.0         0.2144    0.2994  0.3610     2.206        0.2766       0.2581     0.0181
800         221    0.9140        1.0         0.2701    0.3801  0.4245     1.915        0.2474       0.2475     0.0211
1000        225    0.9556        1.0         0.3299    0.4622  0.4685     1.529        0.2736        0.293     0.0247
1200        221    0.9186        1.0         0.3445    0.4615  0.4993     1.619        0.3207       0.3251     0.0195
1400        249    0.9357        1.0         0.3587    0.4779  0.5092     1.565        0.2241       0.2361     0.0169
1600        315    0.9429        1.0         0.3684    0.4762  0.5309     1.518        0.3021       0.2929     0.0202
1800        233    0.9399        1.0         0.3966    0.4979  0.5466     1.431        0.3476       0.3607     0.0131
2000        284    0.9718        1.0         0.4306    0.5458  0.5897     1.293        0.2936       0.2826     0.0249

- **coverage**: how often the actual reply was inside the predicted (pruned) reply set. 1 - coverage = probability the engine's chance node never considered what the opponent actually played.
- **pred_mass**: identically 1.0 by construction (logged p's are post-pruning renormalized) — does NOT measure retained raw mass; see verification_pass.md B1. True retained-mass measurement requires re-querying maia3 (R7b).
- **blunder_pred vs blunder_real**: chosen-move predicted error prob vs realized (reply value > best safe objective).

## Trap decisions

                     n  blunder_pred blunder_real
decision      elo                                
trap_played   800    3         0.689          1.0
              1000   2         0.834          1.0
              1200   3         0.797          1.0
              1400   1         0.672          1.0
              1600   3         0.836     0.666667
              1800   1         0.820          1.0
              2000   5         0.636          1.0
trap_rejected 600   23         0.852     0.823529
              800   20         0.821     0.777778
              1000  29         0.822     0.740741
              1200  29         0.841     0.888889
              1400  18         0.774       0.6875
              1600  37         0.792     0.787879
              1800  21         0.817     0.947368
              2000  33         0.780         0.75
