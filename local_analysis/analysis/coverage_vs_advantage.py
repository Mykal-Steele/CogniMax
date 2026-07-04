#!/usr/bin/env python3
"""X4 – predictor coverage vs win-rate advantage, Spearman correlation.

Extends predictor_calibration to all 8 bands. For each band, computes:
- coverage: fraction of CogniMax decisions where the opponent's actual next
  move was inside the predicted reply set for the chosen move
- Cliff's delta: from hypothesis_tests_run4 output (or recomputed here)

Then tests whether coverage and advantage are correlated (Spearman).
Prediction: bands where maia3 covers more of the actual reply space should
show larger advantage, because SCES can plan around more opponent responses.

Outputs:
  out/coverage_vs_advantage.md    correlation report
  out/coverage_vs_advantage.png   scatter plot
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
res = pd.read_csv(os.path.join(RUN, "results.csv"))
mv = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)

# Attach next move (actual opponent reply after each cognimax move)
mv["next_game"] = mv.game_id.shift(-1)
mv["next_player"] = mv.player.shift(-1)
mv["next_move"] = mv.move_uci.shift(-1)

# Build per-decision coverage table
rows = []
for r in mv.itertuples():
    if r.player != "cognimax" or not isinstance(r.detail_json, str):
        continue
    if r.next_game != r.game_id or r.next_player != "maia":
        continue
    cands = json.loads(r.detail_json)
    chosen = next((c for c in cands if c["move"] == r.move_uci), None)
    if chosen is None or not chosen.get("replies"):
        continue
    actual = str(r.next_move)
    predicted = {x["move"] for x in chosen["replies"]}
    covered = actual in predicted
    pred_mass = sum(x["p"] for x in chosen["replies"])
    p_actual = next((x["p"] for x in chosen["replies"] if x["move"] == actual), 0.0)
    rows.append({
        "game_id": r.game_id,
        "opponent_elo": r.opponent_elo,
        "covered": covered,
        "pred_mass": pred_mass,
        "p_actual": p_actual,
    })

df = pd.DataFrame(rows)
coverage_by_band = df.groupby("opponent_elo")["covered"].mean()
mass_by_band = df.groupby("opponent_elo")["pred_mass"].mean()
n_by_band = df.groupby("opponent_elo").size()

# Compute Cliff's delta per band from run4 results
# Cliff's delta: for each pair (cognimax_win_indicator, control_win_indicator)
# Positive = cognimax wins more often
def cliffs_delta(x, y):
    """Cliff's delta (vectorized). x = cognimax scores, y = control scores."""
    x, y = np.array(x), np.array(y)
    n = len(x) * len(y)
    if n == 0:
        return np.nan
    concordant = sum(1 for xi in x for yi in y if xi > yi)
    discordant = sum(1 for xi in x for yi in y if xi < yi)
    return (concordant - discordant) / n

bands = sorted(coverage_by_band.index)
cliff_rows = []
for band in bands:
    cm = res[(res.opponent_elo == band) & (res.phase == "cognimax")]
    ctrl = res[(res.opponent_elo == band) & (res.phase == "baseline")]
    # Convert result to numeric score: win=1, draw=0.5, loss=0
    def score(r_df):
        return r_df.apply(
            lambda row: 1.0 if row.winner == "engine"
            else (0.5 if row.result == "1/2-1/2" else 0.0), axis=1).values
    cm_scores = score(cm)
    ctrl_scores = score(ctrl)
    delta = cliffs_delta(cm_scores, ctrl_scores)
    cliff_rows.append({"band": band, "cliffs_delta": delta,
                       "n_cm": len(cm), "n_ctrl": len(ctrl)})

cliff_df = pd.DataFrame(cliff_rows).set_index("band")

# Merge coverage and cliff's delta
summary = pd.DataFrame({
    "band": bands,
    "n_decisions": n_by_band.reindex(bands).values,
    "coverage": coverage_by_band.reindex(bands).values,
    "pred_mass": mass_by_band.reindex(bands).values,
    "cliffs_delta": cliff_df["cliffs_delta"].reindex(bands).values,
    "n_cm_games": cliff_df["n_cm"].reindex(bands).values,
    "n_ctrl_games": cliff_df["n_ctrl"].reindex(bands).values,
})

# Spearman correlation
valid = summary.dropna(subset=["coverage", "cliffs_delta"])
if len(valid) >= 4:
    rho, p_val = spearmanr(valid["coverage"], valid["cliffs_delta"])
else:
    rho, p_val = np.nan, np.nan

# Partial correlation controlling for Elo (Elo is a confounder — both coverage
# and advantage may trend with Elo)
try:
    import statsmodels.api as sm
    Z = sm.add_constant(valid["band"].values.astype(float))
    def partial_resid(series):
        model = sm.OLS(series.values.astype(float), Z).fit()
        return model.resid
    if len(valid) >= 5:
        resid_cov = partial_resid(valid["coverage"])
        resid_delta = partial_resid(valid["cliffs_delta"])
        rho_partial, p_partial = spearmanr(resid_cov, resid_delta)
    else:
        rho_partial, p_partial = np.nan, np.nan
except ImportError:
    rho_partial, p_partial = np.nan, np.nan

# Scatter
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(valid["coverage"], valid["cliffs_delta"],
                c=valid["band"], cmap="viridis", s=80, zorder=3)
for _, row in valid.iterrows():
    ax.annotate(str(int(row.band)), (row.coverage, row.cliffs_delta),
                textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.colorbar(sc, ax=ax, label="Elo band")
ax.axhline(0, color="gray", lw=0.7, ls="--")
ax.set_xlabel("Predictor coverage (fraction of actual replies predicted)")
ax.set_ylabel("Cliff's delta (CogniMax vs control)")
ax.set_title(f"Coverage vs advantage by Elo band\nSpearman ρ = {rho:.3f}, p = {p_val:.3f}")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "coverage_vs_advantage.png"), dpi=100)
plt.close()

report_lines = [
    "# Coverage vs Win-Rate Advantage – Run 4 (X4)",
    "",
    "Tests whether bands where maia3 covers more actual opponent replies show",
    "larger CogniMax win-rate advantage (Cliff's delta).",
    "",
    "## Per-band table",
    "",
    summary.round(4).to_markdown(index=False),
    "",
    "## Correlation",
    "",
    f"- **Spearman ρ (raw)** = {rho:.3f}, p = {p_val:.4f}  (n = {len(valid)} bands)",
    f"- **Partial ρ | Elo** = {rho_partial:.3f}, p = {p_partial:.4f}"
    if not np.isnan(rho_partial) else "- **Partial ρ | Elo**: insufficient bands",
    "",
    "### Interpretation",
    "A positive ρ supports the mechanism hypothesis: SCES advantage is driven",
    "partly by predictor coverage — when the chance node can anticipate the opponent's",
    "actual reply, it exploits that information. A null or negative ρ would suggest",
    "advantage comes from other factors (e.g., blunder probability ranking).",
    "",
    "![Coverage scatter](coverage_vs_advantage.png)",
]

with open(os.path.join(OUT, "coverage_vs_advantage.md"), "w") as f:
    f.write("\n".join(report_lines) + "\n")

print(f"coverage_vs_advantage: {len(df)} decisions, {len(valid)} bands with valid data")
print(f"  Spearman ρ = {rho:.3f}, p = {p_val:.4f}")
print(summary[["band", "coverage", "cliffs_delta"]].to_string(index=False))
print(f"Written: {OUT}/coverage_vs_advantage.{{md,png}}")
