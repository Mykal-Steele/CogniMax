# Study A - predictor & blunder calibration (run4, N=100/arm)

Decisions analyzed: 18195 (CogniMax moves with detail_json and an actual opponent reply). Reply observations: 76070.

Note: the opponent samples the same maia3 policy the predictor uses, so deviation here = truncation (top-20) + pruning (p>=0.05) + renormalization + eval noise, not 'human unpredictability'.

## Per-band summary

      decisions  coverage  pred_mass  p_actual_mean  top1_acc  p_top1  log_loss  blunder_pred  blunder_real  reply_ECE
elo                                                                                                                   
600        1912    0.7652        1.0         0.2618    0.3405  0.4429     2.102        0.2634        0.2632     0.0466
800        2076    0.8333        1.0         0.3231    0.4094  0.4949     1.783        0.2980        0.2948     0.0368
1000       2212    0.8504        1.0         0.3389    0.4358  0.5054     1.689        0.2890        0.2919     0.0336
1200       2288    0.8448        1.0         0.3738    0.4694  0.5355     1.620        0.3298        0.3357     0.0368
1400       2432    0.8639        1.0         0.3844    0.4811  0.5474     1.540        0.3281        0.3237     0.0333
1600       2353    0.8687        1.0         0.3966    0.4904  0.5609     1.507        0.3101        0.3136     0.0325
1800       2585    0.8843        1.0         0.4106    0.5106  0.5704     1.445        0.3517        0.3548     0.0306
2000       2337    0.8982        1.0         0.4271    0.5199  0.5870     1.359        0.3739        0.3664     0.0268

- **coverage**: how often the actual reply was inside the predicted (pruned) reply set. 1 - coverage = probability the engine's chance node never considered what the opponent actually played.
- **pred_mass**: total probability mass the pruned set retains.
- **blunder_pred vs blunder_real**: chosen-move predicted error prob vs realized (reply value > best safe objective).

## Trap decisions

                      n  blunder_pred  blunder_real
decision      elo                                  
trap_played   600    35         0.776         0.654
              800    44         0.724         0.667
              1000   44         0.755         0.805
              1200   41         0.745         0.774
              1400   55         0.725         0.688
              1600   37         0.688         0.771
              1800   33         0.631         0.679
              2000   74         0.639         0.621
trap_rejected 600   253         0.902         0.919
              800   299         0.869         0.874
              1000  293         0.873         0.865
              1200  327         0.835         0.864
              1400  371         0.848         0.844
              1600  302         0.825         0.819
              1800  320         0.809         0.826
              2000  366         0.786         0.766
