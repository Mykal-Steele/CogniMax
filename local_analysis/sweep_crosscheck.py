#!/usr/bin/env python3
"""Tier 3 - evaluate the preregistered predictions (FINDINGS.md S5) against
sweep2 results the moment they arrive from Colab.

Usage:
    .venv/bin/python local_analysis/sweep_crosscheck.py --sweep <dir>

where <dir> contains sweep2's results.csv (and optionally moves.csv).
Expected results.csv schema (from build_sweep_notebook.py): one row per game
with at least: arm, elo (or opponent_elo), winner, num_moves, plus the usual
game columns. The script is defensive about column names.
"""
import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def moves_to_win(df, arm, elo):
    g = df[(df.arm == arm) & (df.elo == elo) & (df.winner == "engine")]
    return g.num_moves


def mw(a, b):
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return u, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help="dir with sweep2 results.csv")
    args = ap.parse_args()
    df = pd.read_csv(os.path.join(args.sweep, "results.csv"))
    if "arm" not in df.columns and "phase" in df.columns:
        df["arm"] = df.phase
    if "elo" not in df.columns and "opponent_elo" in df.columns:
        df["elo"] = df.opponent_elo
    anchor = 800

    lines = ["# sweep2 cross-check vs preregistered predictions",
             f"\nInput: {args.sweep}, {len(df)} games, arms: "
             f"{sorted(df.arm.unique())}\n"]

    def med(arm, elo=anchor):
        m = moves_to_win(df, arm, elo)
        return m.median(), len(m)

    base_med, base_n = med("cognimax")
    ctrl_med, ctrl_n = med("baseline")
    lines.append(f"Default arm median {base_med} (n={base_n}); control "
                 f"{ctrl_med} (n={ctrl_n}).\n")

    checks = [
        ("P1", "LEAF_NODES 10k/6k arms ~ default",
         ["cm_LEAF_NODES_10000", "cm_LEAF_NODES_6000"]),
        ("P3", "K_TOP 6 >= K_TOP 4 (default)", ["cm_K_TOP_6", "cm_K_TOP_3"]),
        ("P4", "K_PROVOCATIVE 0 loses little speed but kills trap rate",
         ["cm_K_PROVOCATIVE_0", "cm_K_PROVOCATIVE_2", "cm_K_PROVOCATIVE_6"]),
        ("P5", "DEPTH 4/5: no detectable gain at their n",
         ["cm_DEPTH_LIMIT_4", "cm_DEPTH_LIMIT_5"]),
        ("P6", "EV_TIEBREAK 0.06/0.08 ~ default (near-replicates, R1)",
         ["cm_EV_TIEBREAK_MAX_0.06", "cm_EV_TIEBREAK_MAX_0.08"]),
        ("P2/P7", "PROB_THRESHOLD arms; candidate vs control",
         ["cm_PROB_THRESHOLD_0.05", "cm_PROB_THRESHOLD_0.08", "candidate"]),
    ]
    for pid, desc, arms in checks:
        lines.append(f"## {pid}: {desc}")
        for arm in arms:
            if arm not in set(df.arm):
                lines.append(f"- {arm}: ABSENT from results")
                continue
            m, n = med(arm)
            a = moves_to_win(df, arm, anchor)
            b = moves_to_win(df, "cognimax", anchor)
            _, p = mw(a, b)
            lines.append(f"- {arm}: median {m} (n={n}) vs default {base_med}; "
                         f"MW p={p:.3f}" if p == p else
                         f"- {arm}: median {m} (n={n}) vs default {base_med}")
        lines.append("")

    # P2 shape check: candidate vs control at 600 and 1800
    lines.append("## P2 shape arms (candidate config at 600/1800 vs control)")
    for elo in (600, 1800):
        for arm in ("candidate", "baseline"):
            m = moves_to_win(df, arm, elo)
            lines.append(f"- elo {elo} {arm}: median {m.median()} (n={len(m)})")
    lines.append("")
    lines.append("## P8 reminder")
    lines.append("Any per-arm significance with |delta| < ~6 moves at n<=20 "
                 "should not survive Holm correction (study B power floor) - "
                 "verify before believing it.")

    report = "\n".join(lines)
    with open(os.path.join(OUT, "sweep2_crosscheck.md"), "w") as f:
        f.write(report)
    print(report)
    print("\nNext: feed sweep2 moves.csv through decision_replay.py "
          "(wider pools remove the run2 top-4 caveat).")


if __name__ == "__main__":
    main()
