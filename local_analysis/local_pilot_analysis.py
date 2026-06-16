#!/usr/bin/env python3
"""PREREGISTERED analysis for the local paired pilot.

FROZEN 2026-06-13 BEFORE the pilot's data was complete (7/120 games of a
discarded first suite existed; zero games of the final eval-filtered suite
had been analyzed). Endpoints, tests, and conventions below are fixed;
anything else computed later is exploratory and must be labeled as such.

PREREGISTERED ENDPOINTS
  E1 (H1, per band): paired difference in moves-to-win, CogniMax - control,
      over (opening x color) cells where BOTH games were decisive wins for
      the engine. Test: Wilcoxon signed-rank, alternative='less' (CogniMax
      faster), method='auto' (exact at this n), zero_method='pratt'
      (conservative handling of tied pairs; preregistered choice).
      Estimate: median paired delta + 95% percentile bootstrap CI
      (resampling cells, B=10000).
  E2 (H1 shape): the 600-band paired deltas vs the 1600-band paired deltas,
      Mann-Whitney two-sided. The proposal's H1-decay predicts MORE negative
      deltas at 600; the floor-effect account predicts the opposite. Report
      direction + p; this is a two-sided question by design (unbiased).
  E3 (floor-effect control): paired difference in eval_slope30 (engine
      win-expectation gained per ply, first 30 plies - no length floor).
      Wilcoxon alternative='greater' (CogniMax climbs faster), same
      conventions as E1.
  E4 (H2): CogniMax-arm trap activity at 600 vs 1600:
      (a) trap decisions (played+rejected) per 100 decisions - game-cluster
          bootstrap CI on the difference (600 minus 1600; H2 predicts > 0);
      (b) mean chosen blunder_prob per game, Mann-Whitney 600 vs 1600.
  Sanity gates reported with everything: games per cell, decisive rates,
  termination mix, draw counts. No other test is part of the confirmatory
  set. Two-sided alpha 0.05; E1/E3 are per-band, Holm-corrected within
  their family of 2 bands.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CSV = os.path.join(OUT, "local_pilot", "results.csv")
rng = np.random.default_rng(23)

df = pd.read_csv(CSV)
lines = ["# Local paired pilot - PREREGISTERED analysis results", "",
         f"games: {len(df)}; bands: {sorted(df.band.unique())}; "
         f"openings/band: {df.groupby('band').opening_idx.nunique().to_dict()}",
         ""]

# sanity gates
sg = df.groupby(["band", "arm"]).agg(
    n=("engine_score", "size"), win_rate=("engine_score", "mean"),
    decisive=("termination", lambda s: (s == "checkmate").mean()),
    med_moves=("num_moves", "median")).round(3)
lines += ["## Sanity gates", "", sg.to_string(), ""]

piv = df.pivot_table(index=["band", "opening_idx", "engine_color"],
                     columns="arm",
                     values=["num_moves", "engine_score", "eval_slope30"])


def boot_ci(v, B=10000):
    v = np.asarray(v, dtype=float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    meds = np.median(v[idx], axis=1)
    return np.percentile(meds, [2.5, 97.5])


deltas_by_band = {}
p_e1, p_e3 = {}, {}
for band in sorted(df.band.unique()):
    sub = piv.loc[band]
    both_won = (sub[("engine_score", "cognimax")] == 1.0) & \
               (sub[("engine_score", "baseline")] == 1.0)
    d_moves = (sub.loc[both_won, ("num_moves", "cognimax")]
               - sub.loc[both_won, ("num_moves", "baseline")]).values
    d_slope = (sub[("eval_slope30", "cognimax")]
               - sub[("eval_slope30", "baseline")]).dropna().values
    deltas_by_band[band] = d_moves
    lines += [f"## Band {band}", "",
              f"- paired cells: {len(sub)}; both-decisive cells: "
              f"{int(both_won.sum())}"]
    if len(d_moves) >= 6:
        w = stats.wilcoxon(d_moves, alternative="less",
                           zero_method="pratt", method="auto")
        lo, hi = boot_ci(d_moves)
        p_e1[band] = w.pvalue
        lines += [f"- **E1 moves-to-win paired delta**: median "
                  f"{np.median(d_moves):+.1f} [boot 95% {lo:+.1f}, {hi:+.1f}]"
                  f", Wilcoxon one-sided (faster) p={w.pvalue:.4f}"]
    else:
        lines += ["- E1: too few both-decisive cells - report descriptive only: "
                  f"deltas {sorted(d_moves.tolist())}"]
    if len(d_slope) >= 6:
        w = stats.wilcoxon(d_slope, alternative="greater",
                           zero_method="pratt", method="auto")
        lo, hi = boot_ci(d_slope)
        p_e3[band] = w.pvalue
        lines += [f"- **E3 eval-slope paired delta**: median "
                  f"{np.median(d_slope):+.4f} [boot 95% {lo:+.4f}, {hi:+.4f}]"
                  f", Wilcoxon one-sided (steeper) p={w.pvalue:.4f}", ""]

# Holm within each family of 2 bands
def holm(ps):
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, m = {}, len(items)
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out

if len(p_e1) == 2:
    lines += [f"E1 Holm-corrected: { {k: round(v,4) for k,v in holm(p_e1).items()} }"]
if len(p_e3) == 2:
    lines += [f"E3 Holm-corrected: { {k: round(v,4) for k,v in holm(p_e3).items()} }", ""]

# E2: shape comparison
if all(len(v) >= 6 for v in deltas_by_band.values()) and len(deltas_by_band) == 2:
    b_lo, b_hi = sorted(deltas_by_band)
    u, p = stats.mannwhitneyu(deltas_by_band[b_lo], deltas_by_band[b_hi],
                              alternative="two-sided")
    lines += ["## E2 - advantage shape (two-sided by design)", "",
              f"median paired delta at {b_lo}: "
              f"{np.median(deltas_by_band[b_lo]):+.1f}; at {b_hi}: "
              f"{np.median(deltas_by_band[b_hi]):+.1f}; MW two-sided "
              f"p={p:.4f}",
              "(H1-decay predicts the advantage larger at the LOW band; the "
              "floor-effect account predicts the opposite.)", ""]

# E4: H2 trap activity, cognimax arm only
cm = df[df.arm == "cognimax"].copy()
cm["trap_rate"] = (cm.traps_played + cm.traps_rejected) / cm.n_decisions.clip(lower=1)
lines += ["## E4 - H2 trap activity (CogniMax arm)", ""]
for band, g in cm.groupby("band"):
    lines += [f"- band {band}: traps/100 decisions = "
              f"{100*g.trap_rate.mean():.2f} (game-level SD "
              f"{100*g.trap_rate.std():.2f}); mean chosen blunder_prob = "
              f"{g.mean_blunder_prob.mean():.3f}"]
bands_sorted = sorted(cm.band.unique())
if len(bands_sorted) == 2:
    lo_b, hi_b = bands_sorted
    a = cm[cm.band == lo_b].trap_rate.values
    b = cm[cm.band == hi_b].trap_rate.values
    diff = a.mean() - b.mean()
    B = 10000
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    u, p = stats.mannwhitneyu(cm[cm.band == lo_b].mean_blunder_prob.dropna(),
                              cm[cm.band == hi_b].mean_blunder_prob.dropna(),
                              alternative="two-sided")
    lines += [f"- trap-rate difference ({lo_b} - {hi_b}): "
              f"{100*diff:+.2f}/100 [boot 95% {100*lo:+.2f}, {100*hi:+.2f}] "
              f"(H2 predicts > 0)",
              f"- blunder_prob {lo_b} vs {hi_b}: MW two-sided p={p:.4f}", ""]

report = "\n".join(lines)
with open(os.path.join(OUT, "local_pilot_analysis.md"), "w") as f:
    f.write(report)
print(report)
