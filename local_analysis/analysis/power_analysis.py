#!/usr/bin/env python3
"""Study B - variance & power analysis from run2 (no engines needed).

Questions answered before the expensive full run is committed:
  1. What effect on moves-to-win did run2 actually observe per band?
  2. With the observed variance, what is the detectable effect at n=100
     games/condition, and what n would the observed effect need?
  3. How wide are win-rate Wilson CIs at n=10 vs n=100?

Mann-Whitney power is approximated via the t-test with the asymptotic
relative efficiency correction (n_MW ~ n_t / 0.864).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
os.makedirs(OUT, exist_ok=True)

res = pd.read_csv(os.path.join(RUN, "results.csv"))
wins = res[res.winner == "engine"]

ARE = 0.864  # Wilcoxon-MW ARE vs t-test under normality


def needed_n(delta, sd, power=0.8, alpha=0.05):
    """two-sample t-test n per group, MW-adjusted."""
    if not delta or np.isnan(delta) or np.isnan(sd) or sd == 0:
        return np.nan
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n_t = 2 * (sd * (za + zb) / abs(delta)) ** 2
    return int(np.ceil(n_t / ARE))


def detectable_delta(n, sd, power=0.8, alpha=0.05):
    if np.isnan(sd):
        return np.nan
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return sd * (za + zb) * np.sqrt(2 / (n * ARE))


def wilson_halfwidth(p, n, z=1.96):
    den = 1 + z * z / n
    halfw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return halfw


rows = []
for elo, g in res.groupby("opponent_elo"):
    out = {"elo": elo}
    pooled_sd = []
    for ph in ["baseline", "cognimax"]:
        gw = wins[(wins.opponent_elo == elo) & (wins.phase == ph)]
        gp = g[g.phase == ph]
        out[f"{ph}_n"] = len(gp)
        out[f"{ph}_winrate"] = (gp.winner == "engine").mean()
        out[f"{ph}_mtw_med"] = gw.num_moves.median()
        out[f"{ph}_mtw_mean"] = gw.num_moves.mean()
        out[f"{ph}_mtw_sd"] = gw.num_moves.std()
        pooled_sd.append(gw.num_moves.std())
    cm = wins[(wins.opponent_elo == elo) & (wins.phase == "cognimax")].num_moves
    ct = wins[(wins.opponent_elo == elo) & (wins.phase == "baseline")].num_moves
    out["delta_mean"] = cm.mean() - ct.mean()
    sd = np.nanmean(pooled_sd)
    out["pooled_sd"] = sd
    if len(cm) >= 3 and len(ct) >= 3:
        u, p = stats.mannwhitneyu(cm, ct, alternative="two-sided")
        out["mw_p_run2"] = p
    out["n_for_observed_delta"] = needed_n(out["delta_mean"], sd)
    out["n_for_3move_delta"] = needed_n(3.0, sd)
    out["detectable_at_n100"] = detectable_delta(100, sd)
    rows.append(out)

df = pd.DataFrame(rows).set_index("elo").round(2)

p_mid = 0.9  # typical engine win rate
ci_note = (f"Win-rate Wilson 95% CI half-width at p={p_mid}: "
           f"n=10 -> ±{wilson_halfwidth(p_mid,10):.2f}, "
           f"n=30 -> ±{wilson_halfwidth(p_mid,30):.2f}, "
           f"n=100 -> ±{wilson_halfwidth(p_mid,100):.2f}")

with open(os.path.join(OUT, "power_analysis_run4.md"), "w") as f:
    f.write("# Study B - variance & power analysis (run4, N=100/arm)\n\n")
    f.write("moves-to-win statistics use WON games only; delta_mean = "
            "cognimax - baseline (negative = CogniMax faster).\n\n")
    f.write(df.to_string() + "\n\n")
    f.write(ci_note + "\n\n")
    f.write("- n_for_observed_delta / n_for_3move_delta: games per arm for 80% "
            "power, Mann-Whitney (ARE-adjusted), alpha=.05 two-sided.\n")
    f.write("- detectable_at_n100: smallest moves-to-win difference detectable "
            "with 100 games/arm at 80% power.\n")

print(df.to_string())
print()
print(ci_note)
print("\nWrote", os.path.join(OUT, "power_analysis_run4.md"))
