#!/usr/bin/env python3
"""A1 - Paired moves-to-win analysis of run4's built-in lambda sweep.

run4 includes a full lambda sweep alongside the main experiment:
  cognimax_run/run4/lambda_sweep/results.csv
  - 960 rows: 8 bands x 4 arms x 15 openings x 2 colors
  - arms: control, cognimax_l-16, cognimax_l+0, cognimax_l+16
  - paired by (band, opening_idx, engine_color)  -> N=30 pairs per band

The lambda_sweep_summary.json already computed eval_slope30 Wilcoxon.
This script does the same for moves-to-win (the primary endpoint of the
main experiment) and adds:
  1. Per-band paired Wilcoxon on num_moves (Holm-corrected, 24 cells)
  2. Per-band Cliff's delta (paired version: P(CM < ctrl) - P(CM > ctrl))
  3. Advantage curve trend: Kendall tau of per-band effect vs Elo per arm
  4. Trap rate vs Elo per lambda arm
  5. Side-by-side table: moves-to-win vs eval_slope30 per arm/band
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
DATA = os.path.join(HERE, "..", "..", "cognimax_run", "run4", "lambda_sweep")


def load_and_validate():
    df = pd.read_csv(os.path.join(DATA, "results.csv"))
    # Verify pairing: each (band, opening_idx, engine_color, arm) should appear exactly once
    dupes = df.groupby(["band", "opening_idx", "engine_color", "arm"]).size()
    if (dupes > 1).any():
        raise ValueError(f"Duplicate rows found: {dupes[dupes > 1]}")
    print(f"Loaded {len(df)} rows. Arms: {sorted(df.arm.unique())}. "
          f"Bands: {sorted(df.band.unique())}.")
    print(f"N pairs per band (arm vs control): "
          f"{len(df[(df.arm=='control') & (df.band==600)]) * (df.arm.nunique()-1)} "
          f"(opening_idx x color combinations)")
    return df


def paired_cliff_delta(a, b):
    """Paired Cliff's delta: P(a < b) - P(a > b) for paired sequences a, b."""
    diffs = np.array(a) - np.array(b)
    return ((diffs < 0).sum() - (diffs > 0).sum()) / len(diffs)


def holm_correct(pvals, labels):
    """Holm-Bonferroni correction. Returns dict label -> adjusted p."""
    order = np.argsort(pvals)
    n = len(pvals)
    adj = np.full(n, np.nan)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj[idx] = max(running_max, pvals[idx] * (n - rank))
        running_max = adj[idx]
    adj = np.minimum(adj, 1.0)
    return {labels[i]: adj[i] for i in range(n)}


def main():
    df = load_and_validate()
    ctrl = df[df.arm == "control"].set_index(["band", "opening_idx", "engine_color"])
    cm_arms = [a for a in sorted(df.arm.unique()) if a != "control"]
    bands = sorted(df.band.unique())

    lines = ["# A1 — Run4 Lambda Sweep: Paired Moves-to-Win Analysis", "",
             f"Data: `cognimax_run/run4/lambda_sweep/results.csv`  ",
             f"N = {len(df)} rows; arms: {cm_arms}; bands: {bands}",
             f"Design: paired by (opening_idx, engine_color), N=30 pairs/band.",
             ""]

    # ------------------------------------------------------------------ MTW --
    lines += ["## 1. Paired moves-to-win: median delta, Wilcoxon, Cliff's delta", ""]
    lines += ["*(negative delta = CogniMax faster than control)*", ""]

    all_p, all_labels, cell_results = [], [], {}
    for arm in cm_arms:
        rows = df[df.arm == arm].set_index(["band", "opening_idx", "engine_color"])
        for band in bands:
            c_moves = ctrl.loc[band]["num_moves"]
            a_moves = rows.loc[band]["num_moves"]
            # align by index
            paired = pd.DataFrame({"ctrl": c_moves, "arm": a_moves}).dropna()
            diffs = paired["arm"] - paired["ctrl"]
            med = diffs.median()
            cd = paired_cliff_delta(paired["arm"].values, paired["ctrl"].values)
            try:
                _, p = wilcoxon(paired["arm"].values, paired["ctrl"].values,
                                alternative="less", zero_method="pratt")
            except Exception:
                p = np.nan
            lbl = f"{arm}|{band}"
            all_p.append(p)
            all_labels.append(lbl)
            cell_results[lbl] = {"arm": arm, "band": band, "n": len(paired),
                                  "median_delta": med, "cliff_d": cd, "p": p}

    holm = holm_correct(all_p, all_labels)

    header = f"{'arm':<18} {'band':>5} {'n':>4} {'med_delta':>10} {'cliff_d':>9} {'p_wilcox':>10} {'p_holm':>10} {'sig':>5}"
    lines.append(header)
    lines.append("-" * len(header))
    for arm in cm_arms:
        for band in bands:
            k = f"{arm}|{band}"
            r = cell_results[k]
            p_h = holm[k]
            sig = "**" if p_h < 0.05 else ("*" if r["p"] < 0.05 else "")
            lines.append(
                f"{arm:<18} {band:>5} {r['n']:>4} {r['median_delta']:>10.2f} "
                f"{r['cliff_d']:>9.3f} {r['p']:>10.4f} {p_h:>10.4f} {sig:>5}"
            )
        lines.append("")

    # ---------------------------------------------------------- trend tests --
    lines += ["## 2. Advantage curve trend: Kendall tau (effect vs Elo per arm)", ""]
    lines += ["*Negative tau = advantage grows with Elo (same pattern as run4 main experiment)*", ""]
    for arm in cm_arms:
        deltas = [cell_results[f"{arm}|{b}"]["median_delta"] for b in bands]
        tau, p_tau = stats.kendalltau(bands, deltas)
        lines.append(f"- **{arm}**: Kendall tau = {tau:+.3f}, p = {p_tau:.4f}  "
                     f"({'grows' if tau < 0 else 'decays'} with Elo)")
    lines.append("")

    # ------------------------------------------------------- trap rate table --
    lines += ["## 3. Trap rate vs Elo per lambda arm (traps played / n_decisions)", ""]
    header2 = f"{'arm':<18} " + " ".join(f"{b:>6}" for b in bands)
    lines.append(header2)
    lines.append("-" * len(header2))
    for arm in cm_arms:
        arm_df = df[df.arm == arm]
        rates = []
        for band in bands:
            g = arm_df[arm_df.band == band]
            total_dec = g["n_decisions"].sum()
            total_trap = g["traps_played"].sum()
            rates.append(f"{100*total_trap/total_dec:>6.2f}" if total_dec > 0 else "   n/a")
        lines.append(f"{arm:<18} " + " ".join(rates))
    lines.append("")

    # ------------------------------------------------ side-by-side comparison -
    lines += ["## 4. Moves-to-win vs eval_slope30 paired effect summary", ""]
    sum_path = os.path.join(DATA, "lambda_sweep_summary.json")
    with open(sum_path) as f:
        summary = json.load(f)
    slope_cells = {(e["band"], e["arm"]): e for e in summary.get("paired_vs_control", [])}

    lines += [f"{'arm':<18} {'band':>5} {'MTW_delta':>10} {'MTW_p_holm':>11} {'slope_delta':>12} {'slope_p_holm':>13}"]
    lines.append("-" * 75)
    for arm in cm_arms:
        for band in bands:
            k = f"{arm}|{band}"
            mtw = cell_results[k]
            slope = slope_cells.get((band, arm), {})
            s_d = slope.get("mean_delta_slope", float("nan"))
            s_p = slope.get("p_holm", float("nan"))
            lines.append(
                f"{arm:<18} {band:>5} {mtw['median_delta']:>10.2f} "
                f"{holm[k]:>11.4f} {s_d:>12.6f} {s_p:>13.4f}"
            )
        lines.append("")

    # ------------------------------------------------------- conclusion notes --
    lines += ["## 5. Notes", ""]
    # find best arm
    best_cells = {arm: sum(cell_results[f"{arm}|{b}"]["median_delta"] < 0 for b in bands)
                  for arm in cm_arms}
    lines += [
        f"- Arms faster than control (median_delta < 0): "
        + ", ".join(f"{a}: {c}/8 bands" for a, c in best_cells.items()),
        f"- Cells significant at Holm p<0.05: "
        + str(sum(v < 0.05 for v in holm.values())),
        f"- Cells nominally significant (raw p<0.05, pre-Holm): "
        + str(sum(r['p'] < 0.05 for r in cell_results.values())),
        "",
        "Sweep3 (8 games/arm) showed lambda=+16 fastest. This paired analysis ",
        "at N=30 pairs/band is the highest-power lambda comparison available.",
    ]

    report = "\n".join(lines)
    out_path = os.path.join(OUT, "lambda_sweep_mtw.md")
    with open(out_path, "w") as f:
        f.write(report)
    print(report)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
