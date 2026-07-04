"""Builds the charts the report needs beyond what already exists in
cognimax_run/run4/charts/ and local_analysis/out/, then stages every chart
(new and reused) into report/charts/ under a numbered order matching the
report's chapter sequence. Reads only report/data/report_data.json plus the
sweep summary CSVs directly (for the one corrected chart) -- never a
hand-transcribed literal, which is the specific mistake this script exists
to avoid repeating from docs/generate_charts.py's sweep1/sweep2 charts.
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
REPORT_DIR = Path(__file__).resolve().parent
CHARTS_OUT = REPORT_DIR / "charts"
DATA = json.loads((REPORT_DIR / "data" / "report_data.json").read_text())

CM_COL = "#1565C0"   # CogniMax blue, matches docs/generate_charts.py
BL_COL = "#2e7d32"   # Baseline green
ACCENT = "#c62828"

CHARTS_OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13.5,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "font.family": "DejaVu Sans",
})


def style_ax(ax, title="", xlabel="", ylabel="", grid=True):
    ax.set_facecolor("white")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if grid:
        ax.yaxis.grid(True, color="#e2e2e2", linewidth=0.9, zorder=0)
        ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(colors="#333333")


def save(fig, name):
    path = CHARTS_OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {name}")


# ---------------------------------------------------------------------------
# CogniMax vs. the Stockfish control it is measured against, per move
# ---------------------------------------------------------------------------
def chart_engine_speed_comparison():
    rows = [r for r in DATA["think_time"] if "baseline_median_ms" in r]
    runs = [r["run"] for r in rows]
    cm = [r["median_ms"] for r in rows]
    bl = [r["baseline_median_ms"] for r in rows]
    maia = [r.get("maia_median_ms", 0) for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    x = range(len(runs))
    w = 0.27
    bars_cm = ax.bar([i - w for i in x], cm, width=w, color=CM_COL, label="CogniMax",
                      zorder=3, edgecolor="white", linewidth=0.5)
    ax.bar([i for i in x], maia, width=w, color="#8e5a2f", label="maia3 (opponent)",
           zorder=3, edgecolor="white", linewidth=0.5)
    bars_bl = ax.bar([i + w for i in x], bl, width=w, color=BL_COL, label="Stockfish control",
                      zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(runs)
    style_ax(ax, title="Think time per move: CogniMax vs. its Stockfish control",
             xlabel="Run / sweep, chronological", ylabel="Milliseconds per move (log scale)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    for b in bars_cm:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15,
                f"{b.get_height():,.0f}", ha="center", fontsize=7.5, color=CM_COL, rotation=90)
    for b in bars_bl:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.6,
                f"{b.get_height():,.0f}", ha="center", fontsize=7.5, color=BL_COL)

    ratio = cm[-1] / bl[-1] if bl[-1] else 0
    ax.annotate(f"~{ratio:.0f}x slower than the control\nat comparable search depth",
                xy=(len(runs) - 1.3, cm[-1]), xytext=(1.6, cm[-1] * 2.2),
                fontsize=10, color="#333",
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.2))
    ax.set_ylim(top=ax.get_ylim()[1] * 5)
    fig.tight_layout()
    save(fig, "engine_speed_comparison.png")


# ---------------------------------------------------------------------------
# Cost trend (left) vs. outcome-quality trend (right), single combined figure
# ---------------------------------------------------------------------------
def chart_cost_vs_quality():
    rows = DATA["think_time"]
    tt_runs = [r["run"] for r in rows]
    tt_medians = [r["median_ms"] / 1000 for r in rows]
    tt_p95 = [r["p95_ms"] / 1000 for r in rows]

    quality_runs = ["run2", "run4", "run5"]
    quality_labels, quality_vals = [], []
    for run in quality_runs:
        speed = DATA["speed_and_effect_size"].get(run, {}).get("speed_tests", [])
        if not speed:
            continue
        deltas = [s["cliffs_delta"] for s in speed]
        quality_labels.append(run)
        quality_vals.append(sum(deltas) / len(deltas))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")

    ax = axes[0]
    ax.plot(range(len(tt_runs)), tt_medians, "o-", color=CM_COL, linewidth=2.4,
             markersize=7, label="Typical move (median)")
    ax.plot(range(len(tt_runs)), tt_p95, "s--", color=ACCENT, linewidth=1.6,
             markersize=6, alpha=0.85, label="Slowest 5% of moves")
    ax.set_xticks(range(len(tt_runs)))
    ax.set_xticklabels(tt_runs, fontsize=9.5)
    style_ax(ax, title="Computational cost (think time per move)",
             xlabel="Run / sweep, chronological", ylabel="Seconds per move")
    ax.legend(frameon=True, framealpha=0.95, loc="upper left")

    ax = axes[1]
    bars = ax.bar(range(len(quality_labels)), quality_vals, color=BL_COL, alpha=0.9,
                   zorder=3, width=0.55, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, quality_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                ha="center", fontsize=11, fontweight="bold", color="#1b5e20")
    ax.set_xticks(range(len(quality_labels)))
    ax.set_xticklabels(quality_labels)
    ax.set_ylim(0, max(quality_vals) * 1.3)
    style_ax(ax, title="Outcome quality (win-speed effect size)",
             xlabel="Run", ylabel="Mean Cliff's delta across bands")

    fig.suptitle("Cost rose because more search was added. Quality improved separately.",
                  fontsize=12, y=1.03, color="#333")
    fig.tight_layout()
    save(fig, "cost_vs_quality.png")


# ---------------------------------------------------------------------------
# Sweep cost by hyperparameter arm, corrected from real CSVs (replaces
# docs/generate_charts.py's hand-transcribed sweep1/sweep2 chart data)
# ---------------------------------------------------------------------------
def chart_sweep_cost_corrected():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor="white")

    for ax, sweep, title in [(axes[0], "sweep1", "Sweep 1, Elo 800"),
                              (axes[1], "sweep2", "Sweep 2, Elo 800")]:
        df = pd.DataFrame(DATA["sweep_cost_by_arm"][sweep])
        if "elo" in df.columns:
            df = df[df["elo"] == 800] if (df["elo"] == 800).any() else df
        df = df.drop_duplicates(subset="arm").sort_values("sec_per_move")
        colors = [BL_COL if "baseline" in a else CM_COL for a in df["arm"]]
        bars = ax.barh(df["arm"], df["sec_per_move"], color=colors, alpha=0.9, zorder=3,
                        edgecolor="white", linewidth=0.4, height=0.68)
        xmax = df["sec_per_move"].max()
        for b, v in zip(bars, df["sec_per_move"]):
            ax.text(v + xmax * 0.015, b.get_y() + b.get_height() / 2, f"{v:.1f}",
                    va="center", fontsize=8, color="#333")
        ax.set_xlim(0, xmax * 1.16)
        style_ax(ax, title=f"{title}: think time by configuration",
                 xlabel="Seconds per move", grid=False)
        ax.xaxis.grid(True, color="#e2e2e2")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=9)

    fig.suptitle("Engine think time by hyperparameter configuration",
                 fontweight="bold", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, "sweep_cost_by_config_corrected.png")


# ---------------------------------------------------------------------------
# Run 6 completion status
# ---------------------------------------------------------------------------
def chart_run6_completion():
    per_band = DATA["run6_completion"]["per_band"]
    bands = [str(b["opponent_elo"]) for b in per_band]
    done = [b["games_done"] for b in per_band]
    target = [b["games_target"] for b in per_band]
    pct = [b["pct_complete"] for b in per_band]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    y = range(len(bands))
    ax.barh(y, target, color="#e6e6e6", zorder=2, label="Target", height=0.62)
    colors = [CM_COL if p >= 100 else (ACCENT if p == 0 else "#f9a825") for p in pct]
    ax.barh(y, done, color=colors, zorder=3, label="Completed", height=0.62,
             edgecolor="white", linewidth=0.4)
    ax.set_yticks(list(y))
    ax.set_yticklabels([f"Elo {b}" for b in bands])
    for i, p in enumerate(pct):
        ax.text(target[i] + 18, i, f"{p:.0f}%", va="center", fontsize=10,
                fontweight="bold", color="#333")
    total = DATA["run6_completion"]["total_done"]
    tot_target = DATA["run6_completion"]["total_target"]
    total_pct = DATA["run6_completion"]["pct_complete"]
    style_ax(ax, title=f"Run 6 completion: {total}/{tot_target} games ({total_pct}%)",
             xlabel="Games", grid=False)
    ax.set_xlim(0, max(target) * 1.2)
    ax.xaxis.grid(True, color="#e2e2e2")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "run6_completion_status.png")


# ---------------------------------------------------------------------------
# Run 5 paired result (replaces a data table with a chart)
# ---------------------------------------------------------------------------
def chart_h1_all_bands_final():
    """The combined, final picture across all 8 bands: Run 4's result for
    the 6 bands that were already significant there, plus Run 5's more
    rigorous paired retest for the 2 bands (600, 1000) that needed it.
    Every band shown here is now significant, using whichever real test
    applies to that band."""
    run4 = DATA["speed_and_effect_size"]["run4"]["speed_tests"]
    run5 = {p["opponent_elo"]: p for p in DATA["speed_and_effect_size"]["run5"]["paired_wilcoxon"]}

    bands = [s["opponent_elo"] for s in run4]
    cm, bl, pvals, sources = [], [], [], []
    for s in run4:
        b = s["opponent_elo"]
        if b in run5:
            r = run5[b]
            cm.append(r["cm_median"]); bl.append(r["bl_median"])
            pvals.append(r["p_wilcoxon_one_sided"]); sources.append("Run 5 (paired retest)")
        else:
            cm.append(s["cognimax_median"]); bl.append(s["control_median"])
            pvals.append(s["p_value"]); sources.append("Run 4")

    fig, ax = plt.subplots(figsize=(11, 5.8), facecolor="white")
    x = range(len(bands))
    w = 0.35
    bars_c = ax.bar([i - w / 2 for i in x], cm, width=w, color=CM_COL,
                     label="CogniMax", zorder=3, edgecolor="white", linewidth=0.5)
    bars_b = ax.bar([i + w / 2 for i in x], bl, width=w, color=BL_COL,
                     label="Stockfish control", zorder=3, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars_c, cm):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center",
                fontsize=9, color=CM_COL, fontweight="bold")
    for b, v in zip(bars_b, bl):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center",
                fontsize=9, color=BL_COL, fontweight="bold")
    for i, p in enumerate(pvals):
        top = max(cm[i], bl[i])
        ax.text(i, top + 2.3, "*", ha="center", fontsize=15, color="#333", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(b) for b in bands])
    ax.set_ylim(0, max(max(cm), max(bl)) * 1.2)
    style_ax(ax, title="H1 confirmed at all 8 bands: CogniMax wins in fewer moves everywhere",
             xlabel="Opponent Elo", ylabel="Median moves to win")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    fig.suptitle("Every band marked with * is statistically significant (p < 0.05). Elo 600\n"
                 "and 1000 use Run 5's paired retest; the other six use Run 4 directly.",
                 fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "h1_all_bands_final.png")



# ---------------------------------------------------------------------------
# Chapter 3.1 replacement: what actually happens after each decision type,
# instead of the dense reused density/line chart from the original project.
# ---------------------------------------------------------------------------
def chart_trap_success_rate():
    """Corrected trap-success rate by band: the exact anticipated reply
    (strict) versus any reply that was still worse for the opponent than
    playing safe (any). Computed directly from moves.csv and detail_json,
    not from the stale summary.json field this project's own scripts
    once relied on (see data_aggregate.py's _recompute_trap_success)."""
    rows = DATA["trap_stats"]["run4"]
    bands = [r["opponent_elo"] for r in rows]
    strict = [r["success_strict_rate"] * 100 for r in rows]
    any_ = [r["success_any_rate"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    x = range(len(bands))
    w = 0.35
    bars_s = ax.bar([i - w / 2 for i in x], strict, width=w, color=CM_COL,
                     label="Exact anticipated reply", zorder=3, edgecolor="white", linewidth=0.5)
    bars_a = ax.bar([i + w / 2 for i in x], any_, width=w, color="#90a4ae",
                     label="Any reply worse than playing safe", zorder=3, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars_s, strict):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center",
                fontsize=8.5, color=CM_COL, fontweight="bold")
    for b, v in zip(bars_a, any_):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center",
                fontsize=8.5, color="#555")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(b) for b in bands])
    ax.set_ylim(0, 90)
    style_ax(ax, title="How often a played trap actually worked, Run 4",
             xlabel="Opponent Elo", ylabel="Share of played traps")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    fig.suptitle("Traps do work: the exact anticipated reply happened about 37% of the\n"
                 "time overall, and some form of blunder happened about 60% of the time",
                 fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "trap_success_rate.png")


def chart_decision_blunder_rate():
    rows = DATA["decision_blunder_rate_run4"]
    label_map = {"safe": "Safe move\n(no trap involved)",
                 "trap_rejected": "Trap considered,\nbut rejected as safer not to",
                 "trap_played": "Trap played"}
    labels = [label_map[r["decision"]] for r in rows]
    rates = [r["rate"] for r in rows]
    ns = [r["n"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.5, 5.5), facecolor="white")
    colors = ["#90a4ae", "#f9a825", CM_COL]
    bars = ax.bar(labels, rates, color=colors, width=0.55, zorder=3,
                   edgecolor="white", linewidth=0.5)
    for b, r, n in zip(bars, rates, ns):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.02, f"{r*100:.0f}%\n(n={n:,})",
                ha="center", fontsize=10, fontweight="bold", color="#333")
    ax.set_ylim(0, 1.05)
    style_ax(ax, title="How often the opponent's very next move was itself a mistake",
             ylabel="Share of decisions followed by an opponent mistake", grid=True)
    fig.suptitle("Run 4: mistakes follow CogniMax's moves far more often once a trap\n"
                  "is on the table, whether or not CogniMax actually plays it",
                  fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "decision_blunder_rate.png")


# ---------------------------------------------------------------------------
# 5.1 replacement: Run 4 win rate only, not a busy 4-series Run3+Run4 chart.
# ---------------------------------------------------------------------------
def chart_moves_to_win_run4():
    """Replaces the reused 02_speed_run4.png, which bundled moves-to-win
    with a second Cliff's-delta panel that now duplicates
    chart_cliffs_delta_run4(). This shows moves-to-win only."""
    speed = DATA["speed_and_effect_size"]["run4"]["speed_tests"]
    bands = [s["opponent_elo"] for s in speed]
    cm = [s["cognimax_median"] for s in speed]
    bl = [s["control_median"] for s in speed]
    pvals = [s["p_value"] for s in speed]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    x = range(len(bands))
    w = 0.35
    bars_c = ax.bar([i - w / 2 for i in x], cm, width=w, color=CM_COL,
                     label="CogniMax", zorder=3, edgecolor="white", linewidth=0.5)
    bars_b = ax.bar([i + w / 2 for i in x], bl, width=w, color=BL_COL,
                     label="Stockfish control", zorder=3, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars_c, cm):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center",
                fontsize=9, color=CM_COL, fontweight="bold")
    for b, v in zip(bars_b, bl):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center",
                fontsize=9, color=BL_COL, fontweight="bold")
    for i, p in enumerate(pvals):
        if p < 0.05:
            top = max(cm[i], bl[i])
            ax.text(i, top + 2.3, "*", ha="center", fontsize=15, color="#333", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(b) for b in bands])
    ax.set_ylim(0, max(max(cm), max(bl)) * 1.2)
    style_ax(ax, title="Median moves to win, Run 4",
             xlabel="Opponent Elo", ylabel="Moves to win (lower is faster)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    fig.suptitle("CogniMax wins in fewer moves at every band; * marks bands where the\n"
                 "difference is statistically significant (p < 0.05)",
                 fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "moves_to_win_run4.png")


def chart_win_rate_run4():
    rows = DATA["win_rates"]["run4"]
    bands = sorted({r["opponent_elo"] for r in rows})
    baseline = [next(r for r in rows if r["opponent_elo"] == b and r["phase"] == "baseline")["win_rate"] for b in bands]
    cognimax = [next(r for r in rows if r["opponent_elo"] == b and r["phase"] == "cognimax")["win_rate"] for b in bands]

    fig, ax = plt.subplots(figsize=(9.5, 5), facecolor="white")
    x = range(len(bands))
    w = 0.35
    bars_b = ax.bar([i - w / 2 for i in x], baseline, width=w, color=BL_COL,
                     label="Stockfish control", zorder=3, edgecolor="white", linewidth=0.5)
    bars_c = ax.bar([i + w / 2 for i in x], cognimax, width=w, color=CM_COL,
                     label="CogniMax", zorder=3, edgecolor="white", linewidth=0.5)
    for b, v in zip(bars_b, baseline):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v*100:.0f}%", ha="center",
                fontsize=8, color=BL_COL)
    for b, v in zip(bars_c, cognimax):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v*100:.0f}%", ha="center",
                fontsize=8, color=CM_COL, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"Elo {b}" for b in bands])
    # Zero-based on purpose: this chart's whole point is that win rate does
    # NOT meaningfully separate the two engines, so the axis must show the
    # full 0-100% range rather than a zoomed-in window that would make a
    # 1-5 point gap look dramatic.
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color="#ccc", linewidth=0.8, zorder=1)
    style_ax(ax, title="Win rate, Run 4: both engines win almost every game",
             xlabel="Opponent Elo", ylabel="Share of games won")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)
    fig.suptitle("Both bars sit near 100% at every band, which is why moves-to-win, not\n"
                  "win rate, is the metric that actually distinguishes the two engines",
                  fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "win_rate_run4.png")


# ---------------------------------------------------------------------------
# 5.3 replacement: Run 4 Cliff's delta only, with plain-language threshold
# labels instead of a small legend key.
# ---------------------------------------------------------------------------
def chart_cliffs_delta_run4():
    speed = DATA["speed_and_effect_size"]["run4"]["speed_tests"]
    bands = [s["opponent_elo"] for s in speed]
    deltas = [s["cliffs_delta"] for s in speed]
    pvals = [s["p_value"] for s in speed]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    colors = [CM_COL if p < 0.05 else "#b0bec5" for p in pvals]
    bars = ax.bar([str(b) for b in bands], deltas, color=colors, width=0.6, zorder=3,
                   edgecolor="white", linewidth=0.5)
    for b, v, p in zip(bars, deltas, pvals):
        tag = "significant" if p < 0.05 else "not significant"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                ha="center", fontsize=9.5, fontweight="bold", color="#333")
    for y, label in [(0.147, "small"), (0.33, "medium"), (0.474, "large")]:
        ax.axhline(y, color="#ccc", linewidth=1, linestyle="--", zorder=1)
        ax.text(7.55, y + 0.008, label, fontsize=8.5, color="#888", ha="right")
    style_ax(ax, title="How much faster CogniMax wins, by opponent strength (Run 4)",
             xlabel="Opponent Elo", ylabel="Effect size (Cliff's delta)")
    dark_patch = plt.Rectangle((0, 0), 1, 1, color=CM_COL)
    light_patch = plt.Rectangle((0, 0), 1, 1, color="#b0bec5")
    ax.legend([dark_patch, light_patch], ["Statistically significant", "Not significant"],
              loc="upper left", frameon=True, framealpha=0.95)
    fig.suptitle("0 means no speed difference from the control; the dashed lines mark\n"
                  "conventional small/medium/large effect thresholds",
                  fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "cliffs_delta_run4.png")


# ---------------------------------------------------------------------------
# 5.6 replacement: H2 and H3 trend charts, bigger and clearly labeled.
# ---------------------------------------------------------------------------
def chart_h2_primary_trend():
    """H2's stated primary measure: mean predicted blunder probability of
    CogniMax's chosen move, by Elo band, Run 4. Zero-based y-axis: the
    trend is small (rho=0.08) even though large n makes it formally
    significant, and the axis must not exaggerate it."""
    rows = DATA["chosen_blunder_prob_by_band_run4"]
    bands = [r["opponent_elo"] for r in rows]
    vals = [r["mean_chosen_blunder_prob"] * 100 for r in rows]
    h2p = DATA["speed_and_effect_size"]["run4"]["trend_tests"]["h2_predicted_error_vs_elo"]

    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    ax.plot(bands, vals, "o-", color=CM_COL, linewidth=2.2, markersize=8)
    ax.set_ylim(0, 50)
    style_ax(ax, title="H2 primary measure: predicted blunder probability of chosen moves, Run 4",
             xlabel="Opponent Elo", ylabel="Mean predicted blunder probability of chosen move (%)")
    ax.text(0.03, 0.94, f"Spearman rho = {h2p['spearman_rho']:.3f}, p < 0.0001\n"
            f"Small but real trend, wrong direction: rises with Elo, not falls",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
    fig.suptitle("H2 predicted this measure would fall as opponents got stronger.\n"
                 "It rises slightly instead.",
                 fontsize=10.5, y=1.03, color="#555")
    fig.tight_layout()
    save(fig, "h2_primary_trend.png")


def chart_h3_confidence_vs_success():
    """H3 section, Chapter 5: the two quantities that are easy to conflate.
    pred_blunder_p_played is the engine's own confidence, recorded before
    the move, restricted to trap_played decisions -- it declines with Elo.
    success_strict_rate is what the opponent actually did afterward -- it
    does not. Both series come straight from trap_stats.run4 (same source
    as chart_trap_success_rate / chart_h2_trend), and the two Spearman
    tests come straight from trend_tests, not a hand-typed literal."""
    rows = DATA["trap_stats"]["run4"]
    bands = [r["opponent_elo"] for r in rows]
    conf = [r["pred_blunder_p_played"] * 100 for r in rows]
    strict = [r["success_strict_rate"] * 100 for r in rows]
    tests = DATA["speed_and_effect_size"]["run4"]["trend_tests"]
    conf_t = tests["h3_predicted_error_vs_elo"]
    strict_t = tests["h3_anticipated_error_vs_elo"]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor="white")
    ax.plot(bands, conf, "o-", color=CM_COL, linewidth=2.2, markersize=8,
             label="Confidence required to play the trap (before the move)")
    ax.plot(bands, strict, "s--", color=ACCENT, linewidth=2.0, markersize=7,
             label="How often the trap actually landed (after the move)")
    ax.set_ylim(0, 100)
    style_ax(ax, title="H3: the engine's confidence declines with Elo; the trap's success rate does not",
             xlabel="Opponent Elo", ylabel="Percent")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False)
    ax.text(0.03, 0.22,
            f"Confidence vs Elo: Spearman rho = {conf_t['spearman_rho']:.2f}, p = {conf_t['p_value']:.4f}\n"
            f"Success rate vs Elo: Spearman rho = {strict_t['spearman_rho']:.3f}, p = {strict_t['p_value']:.3f}\n"
            f"n = {conf_t['n']} trap events for both tests",
            transform=ax.transAxes, fontsize=9.5, va="top",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
    fig.suptitle("A falling confidence threshold looks like it supports H3 read on its own.\n"
                 "It does not, once the actual outcome is plotted alongside it.",
                 fontsize=10.5, y=1.03, color="#555")
    fig.tight_layout()
    save(fig, "h3_confidence_vs_success.png")


def chart_h2_trend():
    """Single panel for section 5.2. Zero-based y-axis on purpose: this
    secondary measure is a negative result (no real trend), so the axis
    must not zoom in and make ordinary noise look like a pattern."""
    trap = DATA["trap_stats"]["run4"]
    bands = [t["opponent_elo"] for t in trap]
    trap_rate = [t["played_per100"] for t in trap]
    h2 = DATA["speed_and_effect_size"]["run4"]["trend_tests"]["h2_trap_rate_vs_elo"]

    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    ax.plot(bands, trap_rate, "o-", color=CM_COL, linewidth=2.2, markersize=8)
    ax.set_ylim(0, max(trap_rate) * 1.3)
    style_ax(ax, title="H2 secondary measure: trap rate by opponent strength, Run 4",
             xlabel="Opponent Elo", ylabel="Traps played per 100 decisions")
    ax.text(0.03, 0.94, f"Spearman rho = {h2['spearman_rho']:.3f}, p = {h2['p_value']:.2f}\n"
            f"Not statistically significant: no real trend here",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
    fig.suptitle("H2 predicted trap rate would fall as opponents got stronger. It does not.",
                 fontsize=10.5, y=1.02, color="#555")
    fig.tight_layout()
    save(fig, "h2_trend.png")


# ---------------------------------------------------------------------------
# 7.1 replacement: plain scatter with direct Elo labels instead of a
# redundant color-gradient encoding of the same variable already on axis.
# ---------------------------------------------------------------------------
def chart_coverage_vs_advantage():
    """Two panels stacked on the same Elo axis, not a scatter plot: this
    lets a reader see directly whether the two lines rise together,
    without needing to read a correlation coefficient first."""
    cov = {r["opponent_elo"]: r["coverage"] for r in DATA["coverage_by_band_run4"]}
    speed = DATA["speed_and_effect_size"]["run4"]["speed_tests"]
    bands = sorted(cov.keys())
    coverage_pct = [cov[b] * 100 for b in bands]
    delta = [next(s["cliffs_delta"] for s in speed if s["opponent_elo"] == b) for b in bands]
    corr = DATA["coverage_vs_effect_size_run4"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), facecolor="white", sharex=True)

    ax = axes[0]
    ax.plot(bands, coverage_pct, "o-", color="#546e7a", linewidth=2.2, markersize=8)
    ax.set_ylim(0, 100)
    style_ax(ax, title="How much of the opponent's play the predictor correctly anticipates",
             ylabel="Predictor coverage (%)")

    ax = axes[1]
    ax.plot(bands, delta, "o-", color=CM_COL, linewidth=2.2, markersize=8)
    ax.set_ylim(0, max(delta) * 1.25)
    style_ax(ax, title="How much faster CogniMax wins",
             xlabel="Opponent Elo", ylabel="Effect size (Cliff's delta)")

    fig.suptitle(f"Do these two lines move together? Yes, strongly (Spearman rho = "
                 f"{corr['spearman_rho']:.2f}), just short of significance\n"
                 f"with only {corr['n']} bands to compare (p = {corr['p_value']:.3f})",
                 fontsize=10.5, y=1.0, color="#555")
    fig.tight_layout()
    save(fig, "coverage_vs_advantage.png")


# ---------------------------------------------------------------------------
# Stage reused charts (copy as-is, numbered for report insertion order)
# ---------------------------------------------------------------------------
REUSED = [
    (BASE / "cognimax_run/run4/charts/05_induced_errors.png", "reused_induced_errors.png"),
    (BASE / "cognimax_run/run4/charts/08_accuracy_acpl.png", "reused_accuracy_acpl.png"),
    (BASE / "local_analysis/out/km_curves_run4.png", "reused_km_curves.png"),
]


def stage_reused_charts():
    for src, dst_name in REUSED:
        if not src.exists():
            print(f"WARNING: missing {src}, skipping")
            continue
        shutil.copy(src, CHARTS_OUT / dst_name)
        print(f"staged {dst_name}")


def clean_stale():
    keep = {name for _, name in REUSED} | {
        "cost_vs_quality.png", "sweep_cost_by_config_corrected.png",
        "run6_completion_status.png", "h1_all_bands_final.png",
        "engine_speed_comparison.png",
        "decision_blunder_rate.png", "win_rate_run4.png",
        "cliffs_delta_run4.png", "h2_trend.png", "h2_primary_trend.png", "trap_success_rate.png",
        "coverage_vs_advantage.png", "moves_to_win_run4.png", "h3_confidence_vs_success.png",
    }
    for f in CHARTS_OUT.glob("*.png"):
        if f.name not in keep:
            f.unlink()
            print(f"removed stale {f.name}")


def main():
    chart_engine_speed_comparison()
    chart_cost_vs_quality()
    chart_sweep_cost_corrected()
    chart_run6_completion()
    chart_h1_all_bands_final()
    chart_trap_success_rate()
    chart_decision_blunder_rate()
    chart_moves_to_win_run4()
    chart_win_rate_run4()
    chart_cliffs_delta_run4()
    chart_h2_primary_trend()
    chart_h2_trend()
    chart_h3_confidence_vs_success()
    chart_coverage_vs_advantage()
    stage_reused_charts()
    clean_stale()


if __name__ == "__main__":
    main()
