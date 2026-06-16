# Studies C & D - leaf-eval fidelity and candidate-pool coverage

468 positions from run2 PGNs; pool = depth-8 multipv-12 filtered at MAX_SACRIFICE=0.15; reference = 200,000 nodes; deep search = depth 18.

## C. Leaf eval vs node budget (reference 200k nodes)

           mae  max_err  kendall_tau  top1_match  top1_regret_mean  top1_regret_p90
budget                                                                             
2000    0.0088   0.0246       0.6621      0.8953            0.0037              0.0
6000    0.0077   0.0209       0.7160      0.9124            0.0027              0.0
10000   0.0067   0.0186       0.7237      0.9188            0.0019              0.0
20000   0.0052   0.0143       0.7942      0.9359            0.0009              0.0

- top1_regret: win-expectation lost if the search picked the budget-best child instead of the reference-best child.

## D. Candidate-pool coverage vs depth-18 search

positions                       468.0000
deep_best_in_multipv12            0.9765
deep_best_in_filtered_pool        0.9722
deep_best_in_top4_obj             0.8291
depth8_top1_agrees_with_deep      0.4915
mean_rank_when_present            2.5274
