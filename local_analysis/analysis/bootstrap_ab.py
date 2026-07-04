#!/usr/bin/env python3
"""R2a - cluster-bootstrap CIs for Study A (coverage / blunder calibration)
and Study F (induced-error differences), resampling GAMES (the natural
cluster) with replacement. Vectorized: per-game aggregates once, then index
resampling - the whole run takes seconds.
"""
import os
import numpy as np
import pandas as pd

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
B = 5000
rng = np.random.default_rng(7)


def boot_ratio(sums, counts, n=B):
    """CI for sum(sums)/sum(counts) under cluster resampling."""
    k = len(sums)
    idx = rng.integers(0, k, size=(n, k))
    num = sums[idx].sum(axis=1)
    den = counts[idx].sum(axis=1)
    vals = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
    return np.nanpercentile(vals, [2.5, 97.5])


def boot_diff(sums_a, counts_a, sums_b, counts_b, n=B):
    """CI for mean(a) - mean(b), clusters resampled independently per arm."""
    ka, kb = len(sums_a), len(sums_b)
    ia = rng.integers(0, ka, size=(n, ka))
    ib = rng.integers(0, kb, size=(n, kb))
    ma = sums_a[ia].sum(axis=1) / np.maximum(counts_a[ia].sum(axis=1), 1)
    mb = sums_b[ib].sum(axis=1) / np.maximum(counts_b[ib].sum(axis=1), 1)
    return np.nanpercentile(ma - mb, [2.5, 97.5])


def per_game(frame, col):
    g = frame.groupby("game_id")[col].agg(["sum", "count"])
    return g["sum"].values.astype(float), g["count"].values.astype(float)


# ---------- Study A: coverage + calibration gap per band ---------------------
df = pd.read_csv(os.path.join(OUT, "predictor_calibration_run4.csv"))
cb = df[df.covered & df.blunder_prob.notna()].copy()
cb["gap"] = cb.blunder_prob - cb.realized_blunder.astype(float)

rows_a = []
for elo, g in df.groupby("elo"):
    s, c = per_game(g.assign(cov=g.covered.astype(float)), "cov")
    lo, hi = boot_ratio(s, c)
    gc = cb[cb.elo == elo]
    gs, gcnt = per_game(gc, "gap")
    glo, ghi = boot_ratio(gs, gcnt)
    rows_a.append({"elo": elo, "coverage": g.covered.mean(),
                   "coverage_lo": lo, "coverage_hi": hi,
                   "calib_gap": gc.gap.mean(),
                   "calib_gap_lo": glo, "calib_gap_hi": ghi})
ares = pd.DataFrame(rows_a).set_index("elo").round(4)

# ---------- Study F: induced-error diff per band x threshold -----------------
mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
res = pd.read_csv(os.path.join(RUN, "results.csv"))
mv = mv.merge(res[["game_id", "engine_color"]], on="game_id", how="left")
mv = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)
mv["exp_engine"] = np.where(mv.engine_color == "white",
                            mv.eval_after_exp, 1.0 - mv.eval_after_exp)
mv["prev"] = mv.groupby("game_id").exp_engine.shift(1)
opp = mv[(mv.player == "maia") & mv.prev.notna()].copy()
opp["delta"] = opp.exp_engine - opp.prev

rows_f, pooled = [], []
for thr in (0.05, 0.10, 0.15):
    opp["err"] = (opp.delta >= thr).astype(float)
    for elo, g in opp.groupby("opponent_elo"):
        a, b = g[g.phase == "cognimax"], g[g.phase == "baseline"]
        sa, ca = per_game(a, "err")
        sb, cbn = per_game(b, "err")
        lo, hi = boot_diff(sa, ca, sb, cbn)
        d = a.err.mean() - b.err.mean()
        rows_f.append({"threshold": thr, "elo": elo, "diff": d,
                       "lo": lo, "hi": hi,
                       "excludes_zero": bool(lo > 0 or hi < 0)})
    a, b = opp[opp.phase == "cognimax"], opp[opp.phase == "baseline"]
    sa, ca = per_game(a, "err")
    sb, cbn = per_game(b, "err")
    lo, hi = boot_diff(sa, ca, sb, cbn)
    pooled.append({"threshold": thr, "diff": a.err.mean() - b.err.mean(),
                   "lo": lo, "hi": hi,
                   "excludes_zero": bool(lo > 0 or hi < 0)})
fres = pd.DataFrame(rows_f).round(4)
pres = pd.DataFrame(pooled).round(4)

with open(os.path.join(OUT, "bootstrap_ab_run4.md"), "w") as f:
    f.write(f"# R2a - cluster-bootstrap 95% CIs (games resampled, B={B})\n\n")
    f.write("## Study A: reply coverage and blunder-calibration gap "
            "(pred - real)\n\n" + ares.to_string() + "\n\n")
    f.write("## Study F: induced-error rate difference "
            "(cognimax - baseline)\n\n" + fres.to_string(index=False) + "\n\n")
    f.write("## Study F pooled across bands\n\n" + pres.to_string(index=False) + "\n")

print(ares.to_string())
print()
print(pres.to_string(index=False))
