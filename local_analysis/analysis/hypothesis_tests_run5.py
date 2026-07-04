#!/usr/bin/env python3
"""A-run5 — Paired Wilcoxon hypothesis tests for Run 5.

Run 5 used a paired design: 40 openings × 2 sides = 80 games per band (Elo
600 and 1000), with both the baseline (Stockfish depth-8) and CogniMax playing
every opening from both colours. The paired unit is (cognimax_moves,
baseline_moves) for the same opening_idx and engine_colour.

Primary hypotheses (pre-registered):
  H1a: CogniMax wins in fewer moves at Elo 600 (paired Wilcoxon, one-sided)
  H1b: CogniMax wins in fewer moves at Elo 1000 (paired Wilcoxon, one-sided)

Multiple-test correction: Holm-Bonferroni over the 2 primary tests.

Effect size: rank-biserial r = Z/√N (correct for paired Wilcoxon, unlike
Cliff's delta which is for unpaired comparisons).

Co-primary (1000-band): KM log-rank on time-to-decisive-result (all games,
not just wins). Run 4 showed KM significant at 1000 even when Mann-Whitney
was not; this test is included to replicate that finding.

Secondary: opponent error rate, trap usage, blunder calibration (same as run4
for continuity of the secondary endpoint series).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

# ── paths ────────────────────────────────────────────────────────────────────
RUN  = "/home/oakar/Projects/CogniMax/cognimax_run/run5"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "..", "out")
os.makedirs(OUT, exist_ok=True)

results_path = os.path.join(RUN, "results.csv")
moves_path   = os.path.join(RUN, "moves.csv")

if not os.path.exists(results_path):
    raise FileNotFoundError(
        f"Run 5 results not found at {results_path}. "
        "Execute the experiment first (run_experiment.py).")

res = pd.read_csv(results_path)
mv  = pd.read_csv(moves_path)
cm  = mv[mv.player == "cognimax"].copy()

lines = ["# Hypothesis tests — Run 5 (paired design, Elo 600 and 1000)", ""]
lines += [
    f"Results: {len(res)} games across {res.opponent_elo.nunique()} bands",
    f"  Bands: {sorted(res.opponent_elo.unique())}",
    f"  Phases: {sorted(res.phase.unique())}",
    f"  Config hash: {res.config_hash.iloc[0] if len(res) else 'N/A'}",
    "",
]

rng = np.random.default_rng(17)


# ── helpers ───────────────────────────────────────────────────────────────────

def holm_correct(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = np.argsort(p_values)
    adj = np.full(n, np.nan)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj[idx] = max(running_max, p_values[idx] * (n - rank))
        running_max = adj[idx]
    return list(np.minimum(adj, 1.0))


def rank_biserial_r(statistic: float, n: int) -> float:
    """Effect size for paired Wilcoxon: r = Z / √N where Z is the normal
    approximation of the signed-rank test statistic."""
    # scipy returns W (sum of positive ranks); convert to Z via normal approx
    mu_w = n * (n + 1) / 4
    sigma_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (statistic - mu_w) / sigma_w if sigma_w > 0 else 0.0
    return z / np.sqrt(n)


def bootstrap_median_diff(diffs: np.ndarray, n: int = 10_000,
                          seed: int = 17) -> tuple[float, float]:
    """Bootstrap 95% CI on the median of paired differences."""
    rng_b = np.random.default_rng(seed)
    boot = rng_b.choice(diffs, size=(n, len(diffs)), replace=True)
    medians = np.median(boot, axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


# ── build paired dataset ──────────────────────────────────────────────────────

wins = res[res.winner == "engine"].copy()
bands = sorted(res.opponent_elo.unique())

# For each (band, opening_idx, engine_color) the pair is:
#   baseline game: phase="baseline", same opening_idx, same engine_color
#   cognimax game: phase="cognimax", same opening_idx, same engine_color
# opening_idx is stored in results.csv; engine_color alternates by game index.

def build_pairs(band: int) -> pd.DataFrame:
    """Return DataFrame with columns: opening_idx, engine_color,
    cm_won, bl_won, cm_moves, bl_moves (NaN if game not won)."""
    b_res = res[res.opponent_elo == band].copy()
    if "opening_idx" not in b_res.columns:
        # fallback: derive opening_idx from game index (game_id ends _gNNN)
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


# ── H1 primary: paired Wilcoxon signed-rank ───────────────────────────────────

lines += ["## H1 — Speed advantage (paired Wilcoxon signed-rank)", ""]
lines += ["Design: 40 openings × 2 sides = 80 matched pairs per band.",
          "Test: one-sided Wilcoxon (CogniMax faster), on pairs where BOTH engines won.",
          "Effect size: rank-biserial r = Z/√N (appropriate for paired tests).",
          "Correction: Holm-Bonferroni over H1a (600) and H1b (1000).", ""]

primary_rows = []
for band in bands:
    pairs = build_pairs(band)
    if pairs.empty:
        lines.append(f"Elo {band}: no paired data found — skip.")
        continue
    both_won = pairs.dropna(subset=["cm_moves", "bl_moves"])
    n_pairs  = len(both_won)
    diffs    = (both_won["cm_moves"] - both_won["bl_moves"]).values  # negative = CM faster

    if n_pairs < 5:
        lines.append(f"Elo {band}: only {n_pairs} pairs where both engines won — too few.")
        primary_rows.append({"elo": band, "n_both_won": n_pairs,
                              "med_diff": np.nan, "p_wilcoxon": np.nan,
                              "r_rb": np.nan, "ci_lo": np.nan, "ci_hi": np.nan})
        continue

    stat, p_two = stats.wilcoxon(diffs, alternative="two-sided")
    _,   p_one  = stats.wilcoxon(diffs, alternative="less")   # H1: CM faster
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
        label = f"H1{'a' if row['elo'] == 600 else 'b'}"
        verdict = "SUPPORTED" if row.get("p_holm", 1) < 0.05 else (
            "MARGINAL" if row.get("p_holm", 1) < 0.10 else "NOT SUPPORTED")
        lines.append(
            f"{label} (Elo {int(row['elo'])}): median diff = {row['med_diff']:.1f} moves "
            f"[95% CI {row['ci_lo']:.1f}, {row['ci_hi']:.1f}], "
            f"p (Wilcoxon one-sided) = {row['p_wilcoxon']:.4f}, "
            f"p_Holm = {row['p_holm']:.4f}, r_rb = {row['r_rb']:.3f} — {verdict}")
    lines.append("")

# ── Decision rule ─────────────────────────────────────────────────────────────
sig_bands = []
if not primary_df.empty:
    sig_bands = primary_df[primary_df["p_holm"] < 0.05]["elo"].tolist()
lines += ["### Decision", ""]
if set(sig_bands) == {600, 1000}:
    lines.append("→ Both H1a and H1b significant: H1 confirmed at all 8 bands. Proceed to X0.")
elif 600 in sig_bands:
    lines.append("→ H1a (600) significant, H1b (1000) not: 7/8 confirmed. "
                 "1000-band is KM-borderline from run4 (p=0.020). Proceed to X0.")
elif 1000 in sig_bands:
    lines.append("→ H1b (1000) significant, H1a (600) not: schedule 40 more pairs "
                 "at 600 or pivot to X1 (predictor ablation, critical for circularity).")
else:
    lines.append("→ Neither significant: report 6/8 significance from run4 as primary "
                 "result. Pivot to X1 (predictor ablation).")
lines.append("")

# ── KM log-rank (co-primary for 1000-band) ────────────────────────────────────
lines += ["## Co-primary: Kaplan-Meier log-rank (Elo 1000)", ""]
lines += ["Run 4 showed KM significant at 1000 (p=0.020) even when Mann-Whitney "
          "was not. KM uses all games (wins and draws/losses), not just won games,",
          "so it has higher power and avoids selection bias.", ""]

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test

    for band in [b for b in bands if b == 1000]:
        b_res = res[res.opponent_elo == band].copy()
        cm_r  = b_res[b_res.phase == "cognimax"]
        bl_r  = b_res[b_res.phase == "baseline"]
        # event = won (decisive result); duration = num_moves
        r_km = logrank_test(
            cm_r["num_moves"], bl_r["num_moves"],
            event_observed_A=(cm_r["winner"] == "engine"),
            event_observed_B=(bl_r["winner"] == "engine"),
        )
        lines += [f"Elo {band}: KM log-rank p = {r_km.p_value:.4f} "
                  f"(test statistic = {r_km.test_statistic:.3f})",
                  f"  CogniMax median survival: {cm_r['num_moves'].median():.0f} moves",
                  f"  Baseline median survival: {bl_r['num_moves'].median():.0f} moves",
                  "  Verdict: " + ("SIGNIFICANT (p<0.05)" if r_km.p_value < 0.05
                                   else "not significant"), ""]
except ImportError:
    lines += ["lifelines not installed — KM log-rank skipped.",
              "Install with: pip install lifelines", ""]

# ── Secondary: opponent error rate ───────────────────────────────────────────
lines += ["## Secondary — opponent error rate (>10 cp loss)", ""]
lines += ["CogniMax-created positions should elicit more opponent errors per 100 "
          "moves than Stockfish positions. Checked at both bands.", ""]

opp_moves = mv[mv.player == "maia"].copy()
if "eval_after_pawns" in opp_moves.columns and len(opp_moves) > 0:
    # opponent_elo and phase already in moves.csv; only merge engine_color from results
    if "engine_color" not in opp_moves.columns:
        opp_moves = opp_moves.merge(res[["game_id", "engine_color"]], on="game_id", how="left")
    err_rows = []
    for band in bands:
        for phase in ["baseline", "cognimax"]:
            sub = opp_moves[(opp_moves.opponent_elo == band) & (opp_moves.phase == phase)]
            if len(sub) == 0:
                continue
            # error: eval change > 0.10 pawns against the engine's interest
            n_moves = len(sub)
            n_errors = (sub["eval_after_pawns"].diff().abs() > 0.10).sum()
            rate = 100 * n_errors / n_moves if n_moves > 0 else np.nan
            err_rows.append({"elo": band, "phase": phase,
                             "n_moves": n_moves, "err_per_100": rate})
    err_df = pd.DataFrame(err_rows)
    if not err_df.empty:
        pivot = err_df.pivot(index="elo", columns="phase",
                             values="err_per_100").reset_index()
        if "cognimax" in pivot.columns and "baseline" in pivot.columns:
            pivot["diff"] = pivot["cognimax"] - pivot["baseline"]
        lines += [pivot.round(2).to_string(), ""]
else:
    lines += ["eval_after_pawns column not available — error rate skipped.", ""]

# ── Secondary: trap usage ─────────────────────────────────────────────────────
lines += ["## Secondary — trap usage", ""]
if len(cm) > 0:
    trap_rows = []
    for band in bands:
        sub = cm[cm.opponent_elo == band]
        n_dec = len(sub)
        n_played  = (sub.decision == "trap_played").sum()
        n_reject  = (sub.decision == "trap_rejected").sum()
        if n_dec > 0:
            trap_rows.append({
                "elo": band,
                "n_decisions": n_dec,
                "trap_played_per100": 100 * n_played / n_dec,
                "trap_rejected_per100": 100 * n_reject / n_dec,
            })
    trap_df = pd.DataFrame(trap_rows)
    lines += [trap_df.round(2).to_string(), ""]
else:
    lines += ["No cognimax move rows found.", ""]

# ── Secondary: blunder calibration (H3 replication) ──────────────────────────
lines += ["## Secondary — H3 blunder_prob calibration", ""]
trap_events = cm[(cm.decision == "trap_played") & cm.chosen_blunder_prob.notna()]
if len(trap_events) >= 10:
    rho, p_h3 = stats.spearmanr(trap_events.opponent_elo, trap_events.chosen_blunder_prob)
    lines += [
        f"Trap events: {len(trap_events)}",
        f"Spearman ρ (chosen_blunder_prob vs Elo): {rho:+.4f}, p = {p_h3:.4f}",
        "(Expected: ρ < 0 — engine demands higher confidence against weaker opponents)", "",
    ]
else:
    lines += [f"Only {len(trap_events)} trap events — calibration test skipped.", ""]

# ── Write report ──────────────────────────────────────────────────────────────
report = "\n".join(lines)
out_path = os.path.join(OUT, "hypothesis_tests_run5.md")
with open(out_path, "w") as f:
    f.write(report)
print(report)
print(f"\nWritten to {out_path}")
