#!/usr/bin/env python3
"""Study F - induced opponent errors from run2 (no engines needed).

Mechanism check behind H1: does CogniMax make its opponents lose >=0.10
win-expectation per reply more often than the baseline does? This is the
"exploitative pressure" channel that works even between formally-labeled
traps. Computed per phase x band from the eval trajectory in moves.csv.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
THRESH = 0.10

mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
res = pd.read_csv(os.path.join(RUN, "results.csv"))
mv = mv.merge(res[["game_id", "engine_color"]], on="game_id", how="left")
mv = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)

# eval_after_exp is White-POV; convert to engine POV
sign = np.where(mv.engine_color == "white", 1.0, -1.0)
mv["exp_engine"] = np.where(mv.engine_color == "white",
                            mv.eval_after_exp, 1.0 - mv.eval_after_exp)
mv["prev_exp_engine"] = mv.groupby("game_id").exp_engine.shift(1)
# error: the opponent's own move increased OUR win expectation
opp = mv[(mv.player == "maia") & mv.prev_exp_engine.notna()].copy()
opp["err"] = (opp.exp_engine - opp.prev_exp_engine) >= THRESH

tab = (opp.groupby(["opponent_elo", "phase"]).err
       .agg(["count", "mean"]).unstack().round(4))
tab.columns = [f"{a}_{b}" for a, b in tab.columns]
tab["err_rate_diff"] = (tab["mean_cognimax"] - tab["mean_baseline"]).round(4)

pvals = {}
for elo, g in opp.groupby("opponent_elo"):
    a = g[g.phase == "cognimax"].err
    b = g[g.phase == "baseline"].err
    if len(a) > 5 and len(b) > 5:
        # two-proportion z via chi2
        t = pd.crosstab(g.phase, g.err)
        pvals[elo] = stats.chi2_contingency(t).pvalue
tab["p_chi2"] = pd.Series(pvals).round(3)

with open(os.path.join(OUT, "induced_errors.md"), "w") as f:
    f.write("# Study F - induced opponent errors per reply (run2)\n\n")
    f.write(f"error = opponent reply raises engine win-expectation by >= "
            f"{THRESH}. mean_* = error rate per opponent move.\n\n")
    f.write(tab.to_string() + "\n")
print(tab.to_string())
print("\nWrote", os.path.join(OUT, "induced_errors.md"))
