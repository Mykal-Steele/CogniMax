#!/usr/bin/env python3
"""Sweep3 plots - same visual language as sweep2's sweep_shape.png:
moves-to-win vs opponent Elo (scatter + mean line) per lambda arm, plus
trap usage vs Elo per lambda arm. Also prints the win-rate table.

Run: .venv/bin/python local_analysis/sweep3_plots.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

sw3 = pd.read_csv(os.path.join(OUT, "sweep3", "results.csv"))
pilot = pd.read_csv(os.path.join(OUT, "local_pilot", "results.csv"))

l0 = pilot[(pilot.arm == "cognimax") & (pilot.opening_idx < 4)].copy()
l0["lam"] = 0.0
ctrl = pilot[(pilot.arm == "baseline") & (pilot.opening_idx < 4)].copy()
ctrl["lam"] = "control"

cols = ["band", "opening_idx", "engine_color", "lam", "num_moves",
        "traps_played", "traps_rejected", "n_decisions", "engine_score"]
all_ = pd.concat([sw3[cols], l0[cols]], ignore_index=True)
ctrl_all = ctrl[cols]

# ---- win-rate table ---------------------------------------------------------
print("=== Win rate (engine_score mean), n=8 per cell ===")
wr = all_.groupby(["band", "lam"]).engine_score.agg(["count", "mean"])
print(wr)
print(ctrl_all.groupby("band").engine_score.agg(["count", "mean"]))

# ---- figure: shape (moves-to-win vs Elo) + trap usage vs Elo ---------------
bands = sorted(all_.band.unique())
lam_style = {-16.0: ("#1f5673", "o", "lambda=-16 (cautious)"),
             0.0: ("#4a7c59", "s", "lambda=0 (default)"),
             16.0: ("#b6442c", "^", "lambda=+16 (aggressive)")}

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.5))

# control
ctrl_means = ctrl_all.groupby("band").num_moves.mean()
axL.plot(bands, [ctrl_means[b] for b in bands], marker="x", color="#8a7d66",
         ls="--", label="Stockfish control (matched depth)")
for b in bands:
    pts = ctrl_all[ctrl_all.band == b].num_moves
    axL.scatter([b] * len(pts), pts, s=14, alpha=0.4, color="#8a7d66")

for lam, (color, marker, label) in lam_style.items():
    sub = all_[all_.lam == lam]
    means = sub.groupby("band").num_moves.mean()
    axL.plot(bands, [means[b] for b in bands], marker=marker, color=color, label=label)
    for b in bands:
        pts = sub[sub.band == b].num_moves
        axL.scatter([b] * len(pts), pts, s=14, alpha=0.4, color=color)

axL.set_xlabel("Opponent Elo (maia3)")
axL.set_ylabel("Moves to win")
axL.set_title("Sweep3: moves-to-win vs Elo, by RISK_FACTOR lambda (n=8/cell)")
axL.set_xticks(bands)
axL.legend(fontsize=9)
axL.grid(alpha=0.3)

for lam, (color, marker, label) in lam_style.items():
    sub = all_[all_.lam == lam]
    t = sub.groupby("band").apply(
        lambda g: 100 * g.traps_played.sum() / g.n_decisions.sum(),
        include_groups=False)
    axR.plot(bands, [t[b] for b in bands], marker=marker, color=color, label=label)

axR.set_xlabel("Opponent Elo (maia3)")
axR.set_ylabel("Traps played per 100 decisions")
axR.set_title("Sweep3: trap usage vs Elo, by RISK_FACTOR lambda")
axR.set_xticks(bands)
axR.legend(fontsize=9)
axR.grid(alpha=0.3)

fig.tight_layout()
out_path = os.path.join(OUT, "sweep3_shape.png")
fig.savefig(out_path, dpi=150)
print(f"\nwrote {out_path}")
