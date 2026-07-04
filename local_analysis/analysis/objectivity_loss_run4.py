#!/usr/bin/env python3
"""X3 – objectivity loss analysis for run4.

For each CogniMax decision, objectivity_loss = best_obj - chosen_obj.
Best_obj is the candidate with highest obj score (Stockfish-best move).
Chosen_obj is the obj score of the move actually played.

Positive objectivity loss means SCES sacrificed objective quality —
presumably to maximize blunder probability (trap or EV-based).

Outputs:
  out/objectivity_loss_run4.csv   per-decision table
  out/objectivity_loss_run4.md    per-band summary + correlations
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
os.makedirs(OUT, exist_ok=True)

mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
mv = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)

rows = []
for r in mv.itertuples():
    if r.player != "cognimax" or not isinstance(r.detail_json, str):
        continue
    cands = json.loads(r.detail_json)
    if not cands:
        continue
    best_obj = max(c["obj"] for c in cands)
    chosen = next((c for c in cands if c["move"] == r.move_uci), None)
    if chosen is None:
        continue

    safe_cands = [c for c in cands if not c.get("is_trap")]
    safe_obj = max((c["obj"] for c in safe_cands), default=best_obj)
    is_trap = chosen.get("is_trap", False)
    obj_loss = best_obj - chosen["obj"]

    rows.append({
        "game_id": r.game_id,
        "opponent_elo": r.opponent_elo,
        "ply": r.ply,
        "move_uci": r.move_uci,
        "decision": r.decision,
        "obj_chosen": chosen["obj"],
        "obj_best": best_obj,
        "obj_loss": obj_loss,
        "ev_chosen": r.ev_chosen,
        "blunder_prob": chosen.get("blunder_prob", np.nan),
        "is_trap": is_trap,
        "n_cands": len(cands),
    })

df = pd.DataFrame(rows)

# Per-band summary
bands = sorted(df.opponent_elo.unique())
band_rows = []
for band in bands:
    sub = df[df.opponent_elo == band]
    trivial_frac = (sub.obj_loss > 0.05).mean()
    trap_rows = sub[sub.is_trap]
    trap_paid = np.nan
    if len(trap_rows) > 0:
        safe_rows = df[(df.opponent_elo == band) & ~df.is_trap]
        safe_ev_med = safe_rows.ev_chosen.median() if len(safe_rows) > 0 else np.nan
        trap_paid = (trap_rows.ev_chosen > safe_ev_med).mean()

    rho, p_spear = spearmanr(sub.obj_loss, sub.ev_chosen) if len(sub) > 5 else (np.nan, np.nan)
    band_rows.append({
        "band": band,
        "n": len(sub),
        "mean_obj_loss": round(sub.obj_loss.mean(), 4),
        "median_obj_loss": round(sub.obj_loss.median(), 4),
        "frac_nontrivial_sacrifice": round(trivial_frac, 3),
        "n_trap_moves": len(trap_rows),
        "trap_paid_off_frac": round(trap_paid, 3) if not np.isnan(trap_paid) else np.nan,
        "spearman_obj_loss_vs_ev": round(rho, 3) if not np.isnan(rho) else np.nan,
        "p_spearman": round(p_spear, 4) if not np.isnan(p_spear) else np.nan,
    })

band_df = pd.DataFrame(band_rows)

# Scatter: obj_loss vs ev_chosen
fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=False, sharey=True)
for ax, band in zip(axes.flat, bands):
    sub = df[df.opponent_elo == band].sample(min(500, len(df[df.opponent_elo == band])), random_state=0)
    colors = sub.is_trap.map({True: "red", False: "steelblue"})
    ax.scatter(sub.obj_loss, sub.ev_chosen, c=colors, alpha=0.3, s=10)
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.set_title(f"Elo {band}")
    ax.set_xlabel("obj_loss")
    ax.set_ylabel("ev_chosen")
fig.suptitle("Objectivity loss vs EV chosen (red=trap, blue=safe)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "objectivity_loss_scatter_run4.png"), dpi=100)
plt.close()

df.to_csv(os.path.join(OUT, "objectivity_loss_run4.csv"), index=False)

report_lines = [
    "# Objectivity Loss – Run 4 (X3)",
    "",
    "For each CogniMax decision: `obj_loss = best_obj – chosen_obj`.",
    "Positive loss = engine deliberately chose a sub-optimal (by Stockfish) move,",
    "presumably to maximize blunder probability or lay a trap.",
    "",
    "Red = trap move, blue = safe move in scatter plots.",
    "",
    "## Per-band summary",
    "",
    band_df.to_markdown(index=False),
    "",
    "## Interpretation",
    "",
    "- **mean_obj_loss > 0** at all bands: SCES consistently sacrifices some objective",
    "  quality per move.",
    "- **frac_nontrivial_sacrifice**: fraction of decisions where obj_loss > 0.05 pawns.",
    "- **trap_paid_off_frac**: fraction of trap moves where EV > median safe EV",
    "  (trap sacrifice was worth it in expectation).",
    "- **spearman_obj_loss_vs_ev**: correlation between sacrifice size and EV gained.",
    "  Negative ρ means large sacrifices don't yield proportionally more EV — X3 alert.",
    "",
    "![Scatter](objectivity_loss_scatter_run4.png)",
]

with open(os.path.join(OUT, "objectivity_loss_run4.md"), "w") as f:
    f.write("\n".join(report_lines) + "\n")

print(f"objectivity_loss_run4: {len(df)} decisions across {len(bands)} bands")
print(band_df[["band", "mean_obj_loss", "frac_nontrivial_sacrifice", "trap_paid_off_frac"]].to_string(index=False))
print(f"Written: {OUT}/objectivity_loss_run4.{{csv,md,scatter_run4.png}}")
