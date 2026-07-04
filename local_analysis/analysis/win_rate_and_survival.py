#!/usr/bin/env python3
"""X5 – win-rate balance check and survival analysis for run4.

Two complementary analyses:

1. Win-rate check (C5 guard): confirms CogniMax and control play similar
   proportions of draws. Large win-rate differences would indicate
   survivor bias in moves-to-win comparisons.

2. Kaplan-Meier survival analysis: models game length as a time-to-event
   process. Endpoint = engine wins by checkmate. Draws and losses = censored.
   This sidesteps the floor-effect that plagues raw moves-to-win tests.

Outputs:
  out/win_rate_and_survival_run4.md   full report
  out/km_curves_run4.png              KM curves per band
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
os.makedirs(OUT, exist_ok=True)

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False

res = pd.read_csv(os.path.join(RUN, "results.csv"))

bands = sorted(res.opponent_elo.unique())

# ------------------------------------------------------------------
# Part 1: Win-rate balance check
# ------------------------------------------------------------------
wr_rows = []
for band in bands:
    cm = res[(res.opponent_elo == band) & (res.phase == "cognimax")]
    ctrl = res[(res.opponent_elo == band) & (res.phase == "baseline")]
    cm_wr = (cm.winner == "engine").mean()
    ctrl_wr = (ctrl.winner == "engine").mean()
    cm_dr = (cm.result == "1/2-1/2").mean()
    ctrl_dr = (ctrl.result == "1/2-1/2").mean()
    diff = cm_wr - ctrl_wr
    flag = abs(diff) > 0.05
    wr_rows.append({
        "band": band,
        "cm_n": len(cm), "ctrl_n": len(ctrl),
        "cm_winrate": round(cm_wr, 3), "ctrl_winrate": round(ctrl_wr, 3),
        "wr_diff": round(diff, 3),
        "cm_drawrate": round(cm_dr, 3), "ctrl_drawrate": round(ctrl_dr, 3),
        "flagged": flag,
    })

wr_df = pd.DataFrame(wr_rows)
flagged = wr_df[wr_df.flagged]

# ------------------------------------------------------------------
# Part 2: Kaplan-Meier survival analysis
# ------------------------------------------------------------------
km_rows = []
if HAS_LIFELINES:
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    for ax, band in zip(axes.flat, bands):
        cm = res[(res.opponent_elo == band) & (res.phase == "cognimax")]
        ctrl = res[(res.opponent_elo == band) & (res.phase == "baseline")]

        cm_dur = cm.num_moves.values
        cm_event = (cm.winner == "engine").values.astype(int)
        ctrl_dur = ctrl.num_moves.values
        ctrl_event = (ctrl.winner == "engine").values.astype(int)

        if cm_event.sum() == 0 and ctrl_event.sum() == 0:
            ax.set_title(f"Elo {band}\n(no wins)")
            ax.text(0.5, 0.5, "0 wins in both arms", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")
            km_rows.append({"band": band, "cm_wins": 0, "ctrl_wins": 0,
                             "logrank_p": np.nan, "cm_median_survival": np.nan,
                             "ctrl_median_survival": np.nan})
            continue

        kmf_cm = KaplanMeierFitter(label=f"CogniMax (n={len(cm)})")
        kmf_ctrl = KaplanMeierFitter(label=f"Control (n={len(ctrl)})")
        kmf_cm.fit(cm_dur, cm_event)
        kmf_ctrl.fit(ctrl_dur, ctrl_event)
        kmf_cm.plot_survival_function(ax=ax, ci_show=True)
        kmf_ctrl.plot_survival_function(ax=ax, ci_show=True)

        lr = logrank_test(cm_dur, ctrl_dur, cm_event, ctrl_event)
        ax.set_title(f"Elo {band}\np={lr.p_value:.3f}")
        ax.set_xlabel("Moves")
        ax.set_ylabel("P(not yet won)")
        ax.legend(fontsize=7)

        km_rows.append({
            "band": band,
            "cm_wins": cm_event.sum(),
            "ctrl_wins": ctrl_event.sum(),
            "logrank_p": round(lr.p_value, 4),
            "cm_median_survival": kmf_cm.median_survival_time_,
            "ctrl_median_survival": kmf_ctrl.median_survival_time_,
        })

    plt.suptitle("Kaplan-Meier: P(engine not yet won) by move number\n"
                 "Event = engine wins by checkmate; draws/losses censored", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "km_curves_run4.png"), dpi=100)
    plt.close()
    km_df = pd.DataFrame(km_rows)
else:
    km_df = pd.DataFrame({"note": ["lifelines not installed — skipped"]})

# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------
km_section = km_df.round(4).to_markdown(index=False) if HAS_LIFELINES else (
    "_lifelines not installed; run `pip install lifelines` and re-run._")

survivorship_note = (
    "**C5 check passed**: win-rate differences are within ±5pp at all bands — "
    "survivor-bias risk is low for moves-to-win comparisons."
    if len(flagged) == 0 else
    f"**C5 alert**: bands {sorted(flagged.band.tolist())} show >5pp win-rate difference "
    "between CogniMax and control. Moves-to-win comparisons at these bands may "
    "be confounded by survivor bias (CogniMax wins more often, so its mean "
    "game length is shorter for a different reason than faster finishes)."
)

km_note = ""
if HAS_LIFELINES and len(km_df) > 0 and "logrank_p" in km_df.columns:
    sig_bands = km_df[km_df.logrank_p < 0.05].band.tolist()
    if sig_bands:
        km_note = (f"Log-rank test significant (p < 0.05) at bands: {sig_bands}. "
                   "CogniMax wins with fewer moves at these Elo levels.")
    else:
        km_note = "No log-rank tests reach p < 0.05 — game-length distribution not distinguishable at this sample size."

report_lines = [
    "# Win-Rate Balance and Survival Analysis – Run 4 (X5)",
    "",
    "## Part 1: Win-rate balance (C5 guard)",
    "",
    wr_df.to_markdown(index=False),
    "",
    survivorship_note,
    "",
    "## Part 2: Kaplan-Meier survival analysis",
    "",
    "Endpoint: engine wins by checkmate. Draws and losses are right-censored.",
    "Time variable: `num_moves`.",
    "",
    km_section,
    "",
    km_note,
    "",
    "![KM curves](km_curves_run4.png)" if HAS_LIFELINES else "",
]

with open(os.path.join(OUT, "win_rate_and_survival_run4.md"), "w") as f:
    f.write("\n".join(report_lines) + "\n")

print(f"win_rate_and_survival: {len(wr_df)} bands")
print(f"  Flagged bands (>5pp win-rate diff): {sorted(flagged.band.tolist())}")
if HAS_LIFELINES and "logrank_p" in km_df.columns:
    print(f"  Log-rank p < 0.05 bands: {km_df[km_df.logrank_p < 0.05].band.tolist()}")
else:
    print("  lifelines not available — KM analysis skipped")
print(f"Written: {OUT}/win_rate_and_survival_run4.{{md,png}}")
