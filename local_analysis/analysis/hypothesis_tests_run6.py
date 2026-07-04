#!/usr/bin/env python3
"""A-run6 — Paired Wilcoxon hypothesis tests for Run 6 (interim).

Run 6 tests an Elo-scheduled lambda (adaptive risk dial) across all 8 bands,
50 openings x 2 sides = 100 paired games per band, 1,600 main games total.
The run stalled partway through (system crash, not an engine fault) after
1,003 of 1,600 main games. This script analyzes whatever paired data exists
per band so far — bands with fewer than 5 both-won pairs are skipped.

Same methodology as hypothesis_tests_run5.py: paired Wilcoxon signed-rank,
rank-biserial effect size, Holm-Bonferroni correction across bands with
enough data to test.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

RUN  = "/home/oakar/Projects/CogniMax/cognimax_run/run6"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

results_path = os.path.join(RUN, "results.csv")
moves_path   = os.path.join(RUN, "moves.csv")

res = pd.read_csv(results_path)
mv  = pd.read_csv(moves_path)
cm  = mv[mv.player == "cognimax"].copy()

lines = ["# Hypothesis tests — Run 6 (interim, adaptive lambda schedule)", ""]
lines += [
    f"Results so far: {len(res)} games across {res.opponent_elo.nunique()} bands "
    f"(run stalled at 1,003/1,600 main games; not yet complete)",
    f"  Bands with data: {sorted(res.opponent_elo.unique())}",
    f"  Config hash: {res.config_hash.iloc[0] if len(res) else 'N/A'}",
    "",
]

bands = sorted(res.opponent_elo.unique())


def holm_correct(p_values):
    n = len(p_values)
    order = np.argsort(p_values)
    adj = np.full(n, np.nan)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj[idx] = max(running_max, p_values[idx] * (n - rank))
        running_max = adj[idx]
    return list(np.minimum(adj, 1.0))


def rank_biserial_r(statistic, n):
    mu_w = n * (n + 1) / 4
    sigma_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (statistic - mu_w) / sigma_w if sigma_w > 0 else 0.0
    return z / np.sqrt(n)


def bootstrap_median_diff(diffs, n=10_000, seed=17):
    rng_b = np.random.default_rng(seed)
    boot = rng_b.choice(diffs, size=(n, len(diffs)), replace=True)
    medians = np.median(boot, axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def build_pairs(band):
    b_res = res[res.opponent_elo == band].copy()
    if "opening_idx" not in b_res.columns:
        b_res["opening_idx"] = b_res["game_id"].str.extract(r"_g(\d+)$").astype(int) // 2
    cm_res = b_res[b_res.phase == "cognimax"].set_index(["opening_idx", "engine_color"])
    bl_res = b_res[b_res.phase == "baseline"].set_index(["opening_idx", "engine_color"])
    common = cm_res.index.intersection(bl_res.index)
    if len(common) == 0:
        return pd.DataFrame()
    rows = []
    for idx in common:
        cr = cm_res.loc[idx]
        br = bl_res.loc[idx]
        rows.append({
            "opening_idx":  idx[0],
            "engine_color": idx[1],
            "cm_won":   cr["winner"] == "engine",
            "bl_won":   br["winner"] == "engine",
            "cm_moves": cr["num_moves"] if cr["winner"] == "engine" else np.nan,
            "bl_moves": br["num_moves"] if br["winner"] == "engine" else np.nan,
        })
    return pd.DataFrame(rows)


lines += ["## H1 — Speed advantage (paired Wilcoxon signed-rank, interim)", ""]
lines += ["Design: 50 openings x 2 sides = 100 matched pairs per band (when complete).",
          "Test: one-sided Wilcoxon (CogniMax faster), on pairs where BOTH engines won.",
          "Bands below are only as complete as the stalled run reached; n varies.", ""]

primary_rows = []
for band in bands:
    pairs = build_pairs(band)
    if pairs.empty:
        lines.append(f"Elo {band}: no paired data found - skip.")
        continue
    both_won = pairs.dropna(subset=["cm_moves", "bl_moves"])
    n_pairs  = len(both_won)
    diffs    = (both_won["cm_moves"] - both_won["bl_moves"]).values

    if n_pairs < 5:
        lines.append(f"Elo {band}: only {n_pairs} pairs where both engines won - too few, skip.")
        continue

    stat, p_two = stats.wilcoxon(diffs, alternative="two-sided")
    _,   p_one  = stats.wilcoxon(diffs, alternative="less")
    r_rb = rank_biserial_r(stat, n_pairs)
    ci_lo, ci_hi = bootstrap_median_diff(diffs)

    primary_rows.append({
        "elo": band, "n_both_won": n_pairs,
        "n_total_pairs": len(pairs),
        "cm_win_rate":   pairs["cm_won"].mean(),
        "bl_win_rate":   pairs["bl_won"].mean(),
        "med_diff":      np.median(diffs),
        "med_cm":        both_won["cm_moves"].median(),
        "med_bl":        both_won["bl_moves"].median(),
        "p_wilcoxon":    p_one,
        "p_wilcoxon_2s": p_two,
        "r_rb":          r_rb,
        "ci_lo":         ci_lo,
        "ci_hi":         ci_hi,
    })

primary_df = pd.DataFrame(primary_rows)
if not primary_df.empty:
    p_values = primary_df["p_wilcoxon"].fillna(1.0).tolist()
    primary_df["p_holm"] = holm_correct(p_values)
    primary_df["sig"] = primary_df["p_holm"].apply(
        lambda p: "**" if p < 0.05 else ("*" if p < 0.10 else ""))

    lines += [primary_df.round(4).to_string(), ""]

    for _, row in primary_df.iterrows():
        verdict = "SUPPORTED" if row.get("p_holm", 1) < 0.05 else (
            "MARGINAL" if row.get("p_holm", 1) < 0.10 else "NOT SUPPORTED")
        lines.append(
            f"Elo {int(row['elo'])} (n={int(row['n_both_won'])} pairs): median diff = {row['med_diff']:.1f} moves "
            f"[95% CI {row['ci_lo']:.1f}, {row['ci_hi']:.1f}], "
            f"p (Wilcoxon one-sided) = {row['p_wilcoxon']:.4f}, "
            f"p_Holm = {row['p_holm']:.4f}, r_rb = {row['r_rb']:.3f} - {verdict}")
    lines.append("")

report = "\n".join(lines)
out_path = os.path.join(OUT, "hypothesis_tests_run6_interim.md")
with open(out_path, "w") as f:
    f.write(report)
print(report)
print(f"\nWritten to {out_path}")
