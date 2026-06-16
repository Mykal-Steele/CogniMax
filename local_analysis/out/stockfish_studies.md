# Studies C & D - leaf-eval fidelity and candidate-pool coverage

238 positions from run2 PGNs; pool = depth-8 multipv-12 filtered at MAX_SACRIFICE=0.15; reference = 200,000 nodes; deep search = depth 18.

## C. Leaf eval vs node budget (reference 200k nodes)

           mae  max_err  kendall_tau  top1_match  top1_regret_mean  top1_regret_p90
budget                                                                             
2000    0.0078   0.0218       0.6566      0.9034            0.0017              0.0
6000    0.0059   0.0159       0.7134      0.9118            0.0012              0.0
10000   0.0051   0.0145       0.7681      0.8992            0.0010              0.0
20000   0.0045   0.0124       0.7934      0.9076            0.0011              0.0

- top1_regret: win-expectation lost if the search picked the budget-best child instead of the reference-best child.

## D. Candidate-pool coverage vs depth-18 search

positions                       238.0000
deep_best_in_multipv12            0.9748
deep_best_in_filtered_pool        0.9706
deep_best_in_top4_obj             0.7773
depth8_top1_agrees_with_deep      0.4412
mean_rank_when_present            2.7802
