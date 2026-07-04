#!/usr/bin/env python3
"""Study A - predictor & blunder calibration from run2 data (no engines needed).

The opponent in every game IS maia3 sampling its own policy at temperature 1.0,
and SCES's chance nodes use that same policy truncated to MAIA_MULTIPV=20 and
pruned at PROB_THRESHOLD=0.02. So comparing the engine's predicted reply
distribution (detail_json) against the opponent's actual replies measures the
belief gap introduced by truncation/pruning plus leaf-eval noise - the exact
quantity sweep2's PROB_THRESHOLD arms (0.05, 0.08) trade away for speed.

Outputs (out/):
  predictor_calibration.csv   per-decision merged table
  reply_reliability.png       predicted reply prob vs realized frequency
  blunder_reliability.png     chosen-move blunder_prob vs realized blunder rate
  predictor_calibration.md    summary report
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
os.makedirs(OUT, exist_ok=True)

mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
res = pd.read_csv(os.path.join(RUN, "results.csv"))
mv = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)

# next row within the same game = the opponent's actual reply
mv["next_game"] = mv.game_id.shift(-1)
mv["next_player"] = mv.player.shift(-1)
mv["next_move"] = mv.move_uci.shift(-1)
mv["next_eval_exp"] = mv.eval_after_exp.shift(-1)

rows = []          # one per CogniMax decision with detail + an actual reply
reply_obs = []     # one per predicted reply of the chosen move: (p, happened)
for r in mv.itertuples():
    if r.player != "cognimax" or not isinstance(r.detail_json, str):
        continue
    if r.next_game != r.game_id or r.next_player != "maia":
        continue  # game ended on our move
    cands = json.loads(r.detail_json)
    chosen = next((c for c in cands if c["move"] == r.move_uci), None)
    if chosen is None or not chosen.get("replies"):
        continue
    safe_obj = max(c["obj"] for c in cands)
    replies = chosen["replies"]
    actual = str(r.next_move)
    pmap = {x["move"]: x for x in replies}
    covered = actual in pmap
    p_actual = pmap[actual]["p"] if covered else 0.0
    val_actual = pmap[actual]["value"] if covered else np.nan
    top_reply = max(replies, key=lambda x: x["p"])
    for x in replies:
        reply_obs.append((r.opponent_elo, x["p"], x["move"] == actual))
    rows.append({
        "game_id": r.game_id, "ply": r.ply, "elo": r.opponent_elo,
        "decision": r.decision, "move": r.move_uci,
        "n_replies": len(replies), "pred_mass": sum(x["p"] for x in replies),
        "covered": covered, "p_actual": p_actual,
        "top1_hit": top_reply["move"] == actual,
        "p_top1": top_reply["p"],
        "blunder_prob": chosen.get("blunder_prob", np.nan),
        "safe_obj": safe_obj, "val_actual_reply": val_actual,
        "realized_blunder": float(val_actual > safe_obj) if covered else np.nan,
        "ev_chosen": r.ev_chosen,
    })

df = pd.DataFrame(rows)
ro = pd.DataFrame(reply_obs, columns=["elo", "p", "happened"])
df.to_csv(os.path.join(OUT, "predictor_calibration_run4.csv"), index=False)

# ---------------------------------------------------------------- summaries
def wavg(g, col, w="p"):
    return np.average(g[col], weights=g[w]) if len(g) else np.nan

band = df.groupby("elo").agg(
    decisions=("covered", "size"),
    coverage=("covered", "mean"),
    pred_mass=("pred_mass", "mean"),
    p_actual_mean=("p_actual", "mean"),
    top1_acc=("top1_hit", "mean"),
    p_top1=("p_top1", "mean"),
).round(4)

# log-loss of the truncated predicted distribution on actual replies
# (uncovered replies get the floor probability = PROB_THRESHOLD as a bound)
FLOOR = 0.02
df["p_clip"] = df.p_actual.clip(lower=FLOOR * 0.5)  # generous floor for missing
band["log_loss"] = df.groupby("elo").p_clip.apply(lambda s: -np.log(s).mean()).round(3)

# blunder calibration on covered rows
cb = df[df.covered & df.blunder_prob.notna()].copy()
band["blunder_pred"] = cb.groupby("elo").blunder_prob.mean().round(4)
band["blunder_real"] = cb.groupby("elo").realized_blunder.mean().round(4)

# reliability curves -------------------------------------------------------
def reliability(values, outcomes, bins):
    idx = np.digitize(values, bins) - 1
    out = []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 20:
            out.append(((bins[b] + bins[b + 1]) / 2, np.mean(values[m]),
                        np.mean(outcomes[m]), m.sum()))
    return np.array(out)

bins = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for elo, g in ro.groupby("elo"):
    rel = reliability(g.p.values, g.happened.values.astype(float), bins)
    if len(rel):
        axes[0].plot(rel[:, 1], rel[:, 2], "o-", ms=3, label=f"{elo}")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set(xlabel="predicted reply probability", ylabel="realized frequency",
            title="maia reply distribution calibration (chosen move)")
axes[0].legend(fontsize=7, title="opp Elo")

rel = reliability(cb.blunder_prob.values, cb.realized_blunder.astype(float).values, bins)
if len(rel):
    axes[1].plot(rel[:, 1], rel[:, 2], "o-", color="firebrick")
    for x, xv, yv, n in rel:
        axes[1].annotate(f"n={int(n)}", (xv, yv), fontsize=6,
                         textcoords="offset points", xytext=(4, -8))
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set(xlabel="predicted blunder_prob of chosen move",
            ylabel="realized blunder rate",
            title="blunder probability calibration (all bands)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "reply_and_blunder_reliability.png"), dpi=150)

# trap economics -----------------------------------------------------------
traps = df[df.decision.isin(["trap_played", "trap_rejected"])]
trap_summary = traps.groupby(["decision", "elo"]).agg(
    n=("covered", "size"), blunder_pred=("blunder_prob", "mean"),
    blunder_real=("realized_blunder", "mean")).round(3)

ece = []
for elo, g in ro.groupby("elo"):
    rel = reliability(g.p.values, g.happened.values.astype(float), bins)
    if len(rel):
        w = rel[:, 3] / rel[:, 3].sum()
        ece.append((elo, float(np.sum(w * np.abs(rel[:, 1] - rel[:, 2])))))
ece = pd.DataFrame(ece, columns=["elo", "reply_ECE"]).set_index("elo").round(4)
band = band.join(ece)

with open(os.path.join(OUT, "predictor_calibration_run4.md"), "w") as f:
    f.write("# Study A - predictor & blunder calibration (run4, N=100/arm)\n\n")
    f.write(f"Decisions analyzed: {len(df)} (CogniMax moves with detail_json "
            f"and an actual opponent reply). Reply observations: {len(ro)}.\n\n")
    f.write("Note: the opponent samples the same maia3 policy the predictor uses, "
            "so deviation here = truncation (top-20) + pruning (p>=0.05) + "
            "renormalization + eval noise, not 'human unpredictability'.\n\n")
    f.write("## Per-band summary\n\n" + band.to_string() + "\n\n")
    f.write("- **coverage**: how often the actual reply was inside the predicted "
            "(pruned) reply set. 1 - coverage = probability the engine's chance "
            "node never considered what the opponent actually played.\n")
    f.write("- **pred_mass**: total probability mass the pruned set retains.\n")
    f.write("- **blunder_pred vs blunder_real**: chosen-move predicted error "
            "prob vs realized (reply value > best safe objective).\n\n")
    f.write("## Trap decisions\n\n" + trap_summary.to_string() + "\n")

print(band)
print()
print(trap_summary)
print("\nWrote", os.path.join(OUT, "predictor_calibration_run4.md"))
