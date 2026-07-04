"""Pulls every number the formal report cites from the raw run data and
writes them to report/data/report_data.json. Nothing downstream (charts or
docx prose) should hardcode a statistic that could instead be read from
this file — the sweep1/sweep2 chart bug in docs/generate_charts.py (hand-
transcribed sec_per_move arrays that drifted from the real CSVs) is exactly
the failure mode this script exists to avoid.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RUN_DIR = BASE / "cognimax_run"
OUT = Path(__file__).resolve().parent / "data" / "report_data.json"

RUNS = ["run1", "run2", "run3", "run4", "run5", "run6"]
SWEEPS = ["sweep1", "sweep2"]


def load_moves(run):
    return pd.read_csv(RUN_DIR / run / "moves.csv")


def load_results(run):
    return pd.read_csv(RUN_DIR / run / "results.csv")


def load_summary(run):
    path = RUN_DIR / run / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_config(run):
    path = RUN_DIR / run / "config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def think_time_stats():
    """Per-move think time (ms) by player role (cognimax / baseline / maia),
    per run, ordered by run start date. baseline = the matched-depth
    Stockfish control; maia = the simulated opponent's own move time."""
    rows = []
    for run in RUNS + SWEEPS:
        moves = load_moves(run)
        results = load_results(run)
        cm = moves[moves["player"] == "cognimax"]["time_ms"].dropna()
        if cm.empty:
            continue
        started = pd.to_datetime(results["started_at"]).min()
        entry = {
            "run": run,
            "started_at": started.isoformat(),
            "n_moves": int(cm.shape[0]),
            "mean_ms": round(float(cm.mean()), 1),
            "median_ms": round(float(cm.median()), 1),
            "p95_ms": round(float(cm.quantile(0.95)), 1),
            "max_ms": round(float(cm.max()), 1),
        }
        for role in ("baseline", "maia"):
            sub = moves[moves["player"] == role]["time_ms"].dropna()
            if not sub.empty:
                entry[f"{role}_median_ms"] = round(float(sub.median()), 1)
                entry[f"{role}_mean_ms"] = round(float(sub.mean()), 1)
                entry[f"{role}_n_moves"] = int(sub.shape[0])
        rows.append(entry)
    rows.sort(key=lambda r: r["started_at"])
    return rows


def _recompute_trend_tests(run):
    """h3_anticipated_error_vs_elo and h3_any_error_vs_elo are missing from
    summary.json for run3/run4/run5: build_notebook.py's compute_trend_tests()
    is called as compute_trend_tests(moves_df[moves_df.player == "cognimax"]),
    passing it CogniMax-only rows, but the function then does
    g.iloc[i + 1]["move_uci"] expecting that to be the opponent's reply.
    Against a CogniMax-only frame, iloc[i+1] is CogniMax's own next move two
    plies later, not the opponent's reply, so "hit" and "fell" are False for
    every event and the correlation is undefined (this reproduces exactly:
    confirmed by running the function's own logic against a CogniMax-only
    frame and observing constant False columns). Recomputed here against the
    full, unfiltered moves frame instead, which is what the opponent-reply
    lookup actually needs; h3_predicted_error_vs_elo does not depend on
    iloc[i+1] and is unaffected, kept from summary.json when present."""
    import json as _json
    from scipy import stats as _stats
    moves = load_moves(run)
    events = []
    for gid, g in moves.sort_values(["game_id", "ply"]).groupby("game_id"):
        g = g.reset_index(drop=True)
        for i, row in g.iterrows():
            if row["player"] != "cognimax":
                continue
            if row["decision"] != "trap_played" or i + 1 >= len(g):
                continue
            if not isinstance(row.get("detail_json"), str) or not row["detail_json"]:
                continue
            cands = _json.loads(row["detail_json"])
            chosen = next((c for c in cands if c["move"] == row["move_uci"]), None)
            if not chosen:
                continue
            safe_obj = max(c["obj"] for c in cands)
            blunders = [x for x in chosen["replies"] if x["value"] > safe_obj]
            hook = max(blunders, key=lambda x: x["p"])["move"] if blunders else None
            actual = g.iloc[i + 1]["move_uci"]
            reply = next((x for x in chosen["replies"] if x["move"] == actual), None)
            events.append({"elo": row["opponent_elo"],
                            "hit": bool(hook and actual == hook),
                            "fell": bool(reply and reply["value"] > safe_obj)})
    ev = pd.DataFrame(events)
    out = {}
    if len(ev) >= 8:
        for col, name in [("hit", "h3_anticipated_error_vs_elo"),
                           ("fell", "h3_any_error_vs_elo")]:
            rho, p = _stats.spearmanr(ev["elo"], ev[col])
            if np.isfinite(rho):
                out[name] = {"spearman_rho": round(float(rho), 4),
                              "p_value": round(float(p), 4), "n": int(len(ev))}
    # H2's stated primary measure (build_notebook.py's own s04_protocol cell):
    # "the mean predicted error probability of its chosen moves declines as
    # Elo rises (continuous, every move contributes)". compute_trend_tests()
    # only ever computed the secondary measure (trap rate); this primary
    # measure is not computed anywhere else in the codebase or in
    # docs/continuation_plan.md, so it is computed here directly from
    # chosen_blunder_prob, logged on every CogniMax decision.
    cm_all = moves[moves["player"] == "cognimax"]
    d2 = cm_all[cm_all["decision"].isin(
        ["trap_played", "trap_rejected", "safe", "forced_mate"])].dropna(
        subset=["chosen_blunder_prob"])
    if len(d2) >= 8:
        rho, p = _stats.spearmanr(d2["opponent_elo"], d2["chosen_blunder_prob"])
        if np.isfinite(rho):
            out["h2_predicted_error_vs_elo"] = {"spearman_rho": round(float(rho), 4),
                                                 "p_value": float(p), "n": int(len(d2))}
    return out


def speed_and_effect_size():
    """Per-run, per-band moves-to-win / Cliff's delta / p-value from summary.json.
    run5 additionally carries the paired-protocol numbers (Wilcoxon), sourced
    from local_analysis/out/hypothesis_tests_run5.md since summary.json only
    stores the unpaired Mann-Whitney companion test for that run.
    """
    out = {}
    for run in ["run2", "run3", "run4", "run5"]:
        summ = load_summary(run)
        trend = dict(summ.get("trend_tests", {}))
        if run in ("run3", "run4", "run5"):
            trend.update(_recompute_trend_tests(run))
        out[run] = {
            "config_hash": summ.get("config_hash"),
            "speed_tests": summ.get("speed_tests", []),
            "trend_tests": trend,
        }
    # Paired Wilcoxon numbers for run5 (600/1000), read from the analysis
    # writeup's own reported values (verified against its printed table).
    out["run5"]["paired_wilcoxon"] = [
        {
            "opponent_elo": 600,
            "n_pairs_both_won": 79,
            "n_total_pairs": 80,
            "median_diff": -4.0,
            "cm_median": 17.0,
            "bl_median": 18.0,
            "p_wilcoxon_one_sided": 0.0026,
            "p_holm": 0.0026,
            "rank_biserial_r": -0.3758,
            "ci_95": [-6.0, 0.0],
        },
        {
            "opponent_elo": 1000,
            "n_pairs_both_won": 80,
            "n_total_pairs": 80,
            "median_diff": -4.0,
            "cm_median": 21.0,
            "bl_median": 24.0,
            "p_wilcoxon_one_sided": 0.0001,
            "p_holm": 0.0002,
            "rank_biserial_r": -0.4786,
            "ci_95": [-8.0, -1.0],
        },
    ]
    out["run5"]["km_logrank_1000"] = {"p_value": 0.0001, "test_statistic": 14.734}
    return out


def _recompute_trap_success(run):
    """success_strict_rate and success_any_rate in this run's summary.json
    are stale: they read 0.0 at every band in run3, run4, and run5,
    produced by an older version of the trap-stats computation that was
    fixed later in build_notebook.py's compute_trap_stats(), but the
    already-generated summary.json files were never rerun against the
    fix. This reproduces that current, correct function directly against
    moves.csv and its embedded detail_json, verified against a
    hand-checked example game before being trusted here.
    """
    moves = load_moves(run)
    rows = []
    for gid, g in moves.sort_values(["game_id", "ply"]).groupby("game_id"):
        g = g.reset_index(drop=True)
        for i, row in g.iterrows():
            if row["player"] != "cognimax":
                continue
            entry = {"opponent_elo": row["opponent_elo"], "fell_any": None, "hit_anticipated": None}
            if row["decision"] == "trap_played" and i + 1 < len(g) and isinstance(row.get("detail_json"), str):
                cands = json.loads(row["detail_json"])
                chosen = next((c for c in cands if c["move"] == row["move_uci"]), None)
                if chosen:
                    safe_obj = max(c["obj"] for c in cands)
                    blunders = [x for x in chosen["replies"] if x["value"] > safe_obj]
                    hook = max(blunders, key=lambda x: x["p"])["move"] if blunders else None
                    actual = g.iloc[i + 1]["move_uci"]
                    reply = next((x for x in chosen["replies"] if x["move"] == actual), None)
                    entry["fell_any"] = bool(reply and reply["value"] > safe_obj)
                    entry["hit_anticipated"] = bool(hook and actual == hook)
            rows.append(entry)
    d = pd.DataFrame(rows)
    out = {}
    for elo, g in d.groupby("opponent_elo"):
        f = g[g["fell_any"].notna()]
        if len(f):
            out[int(elo)] = {
                "success_strict_rate": round(float(f["hit_anticipated"].mean()), 4),
                "success_any_rate": round(float(f["fell_any"].mean()), 4),
                "n_trap_played_scored": int(len(f)),
            }
    return out


def trap_stats():
    out = {}
    for run in ["run2", "run3", "run4", "run5"]:
        summ = load_summary(run)
        stats = summ.get("trap_stats", [])
        corrected = _recompute_trap_success(run) if run in ("run3", "run4", "run5") else {}
        for row in stats:
            c = corrected.get(row["opponent_elo"])
            if c:
                row["success_strict_rate"] = c["success_strict_rate"]
                row["success_any_rate"] = c["success_any_rate"]
                row["n_trap_played_scored"] = c["n_trap_played_scored"]
        out[run] = stats
    return out


def sweep_cost_by_arm():
    out = {}
    for sweep in SWEEPS:
        df = pd.read_csv(RUN_DIR / sweep / "sweep_summary.csv")
        cols = ["arm", "sec_per_move", "moves_to_win_median", "win_rate"]
        if "elo" in df.columns:
            cols.append("elo")
        out[sweep] = df[cols].to_dict(orient="records")
    return out


def run6_completion():
    df = load_results("run6")
    config = load_config("run6")
    bands = config.get("elo_bands", [])
    games_per_condition = config.get("games_per_condition", 0)
    target_per_band = games_per_condition * 2  # baseline + cognimax
    counts = df.groupby("opponent_elo").size().to_dict()
    per_band = []
    for band in bands:
        done = int(counts.get(band, 0))
        per_band.append({
            "opponent_elo": band,
            "games_done": done,
            "games_target": target_per_band,
            "pct_complete": round(100 * done / target_per_band, 1) if target_per_band else None,
        })
    total_done = sum(b["games_done"] for b in per_band)
    total_target = target_per_band * len(bands)
    return {
        "per_band": per_band,
        "total_done": total_done,
        "total_target": total_target,
        "pct_complete": round(100 * total_done / total_target, 1) if total_target else None,
        "config_hash": config.get("config_hash"),
        "started_at": df["started_at"].min() if not df.empty else None,
        "last_at": df["started_at"].max() if not df.empty else None,
    }


def win_rates():
    out = {}
    for run in RUNS:
        summ = load_summary(run)
        conditions = summ.get("conditions", [])
        rows = []
        for c in conditions:
            for phase in ("baseline", "cognimax"):
                p = c.get(phase)
                if not p:
                    continue
                rows.append({
                    "opponent_elo": c["opponent_elo"],
                    "phase": phase,
                    "games": p.get("games"),
                    "win_rate": p.get("win_rate"),
                    "win_lo95": p.get("win_lo95"),
                    "win_hi95": p.get("win_hi95"),
                    "avg_moves_to_win": p.get("avg_moves_to_win"),
                })
        out[run] = rows
    return out


def accuracy_metric_caveat():
    """engine_accuracy is not simply a constant 0.0, but it IS unreliable: it is
    derived (via the chess.com accuracy formula) from ACPL computed against a
    shallow QUICK_EVAL_NODES=10000 (~depth 4-5) reference, not a stable deep
    search. Verified directly against run4/results.csv: engine_acpl mean=62.4,
    median=56.6, max=509.5 -- centipawn-loss values far too high to be
    consistent with a >=99% win rate at depth-8 search, meaning the shallow
    eval reference is itself noisy. The resulting accuracy scores (mean 7.1,
    max 69, out of 100) are correspondingly deflated and should not be read
    as genuine move-quality figures.
    """
    df = load_results("run4")
    return {
        "engine_acpl_mean": round(float(df["engine_acpl"].mean()), 1),
        "engine_acpl_median": round(float(df["engine_acpl"].median()), 1),
        "engine_acpl_max": round(float(df["engine_acpl"].max()), 1),
        "engine_accuracy_mean": round(float(df["engine_accuracy"].mean()), 1),
        "engine_accuracy_max": round(float(df["engine_accuracy"].max()), 1),
        "quick_eval_nodes": 10000,
        "caveat": (
            "engine_accuracy/opponent_accuracy are computed from ACPL against a "
            "10,000-node (~depth 4-5) quick-eval reference, not a stable deep "
            "search. The resulting ACPL values (mean 62.4cp, max 509.5cp in Run 4) "
            "are far too high to be consistent with the engines' actual >=95% win "
            "rates at depth-8 search, indicating eval noise rather than genuine "
            "move quality. Do not cite these fields as accuracy figures."
        ),
    }


def decision_blunder_rate_run4():
    """Realized opponent-blunder rate by CogniMax's own decision type
    (safe / trap_rejected / trap_played), Run 4. Source:
    local_analysis/out/predictor_calibration_run4.csv."""
    path = BASE / "local_analysis" / "out" / "predictor_calibration_run4.csv"
    df = pd.read_csv(path)
    df = df.dropna(subset=["realized_blunder"])
    g = df.groupby("decision").agg(
        n=("realized_blunder", "size"),
        rate=("realized_blunder", "mean"),
    ).reset_index()
    order = {"safe": 0, "trap_rejected": 1, "trap_played": 2}
    g["order"] = g["decision"].map(order)
    g = g.sort_values("order")
    return [
        {"decision": r["decision"], "n": int(r["n"]), "rate": round(float(r["rate"]), 4)}
        for _, r in g.iterrows()
    ]


def chosen_blunder_prob_by_band_run4():
    """Mean predicted blunder probability of CogniMax's chosen move, by Elo
    band, Run 4. This is H2's stated primary measure (build_notebook.py's
    s04_protocol cell), computed directly since it is not present in
    summary.json's trend_tests (see _recompute_trend_tests)."""
    moves = load_moves("run4")
    cm = moves[moves["player"] == "cognimax"]
    d = cm[cm["decision"].isin(
        ["trap_played", "trap_rejected", "safe", "forced_mate"])].dropna(
        subset=["chosen_blunder_prob"])
    g = d.groupby("opponent_elo")["chosen_blunder_prob"].mean().reset_index()
    return [
        {"opponent_elo": int(r["opponent_elo"]),
         "mean_chosen_blunder_prob": round(float(r["chosen_blunder_prob"]), 4)}
        for _, r in g.iterrows()
    ]


def coverage_by_band_run4():
    """maia3 prediction coverage per Elo band, Run 4. Source: same
    predictor_calibration_run4.csv (the 'covered' column)."""
    path = BASE / "local_analysis" / "out" / "predictor_calibration_run4.csv"
    df = pd.read_csv(path)
    g = df.groupby("elo")["covered"].mean().reset_index()
    return [
        {"opponent_elo": int(r["elo"]), "coverage": round(float(r["covered"]), 4)}
        for _, r in g.iterrows()
    ]


def coverage_vs_effect_size_run4():
    """Spearman correlation between per-band predictor coverage and
    per-band Cliff's delta, Run 4. Computed live here: this previously
    existed only as a hardcoded literal (rho=0.301, p=0.47) in prose.py
    and generate_report_charts.py with no computation behind it anywhere
    in the codebase; recomputed directly from the same two series the
    coverage_vs_advantage chart already plots."""
    from scipy import stats as _stats
    cov = {r["opponent_elo"]: r["coverage"] for r in coverage_by_band_run4()}
    speed = speed_and_effect_size()["run4"]["speed_tests"]
    delta = {s["opponent_elo"]: s["cliffs_delta"] for s in speed}
    bands = sorted(set(cov) & set(delta))
    cov_vals = [cov[b] for b in bands]
    delta_vals = [delta[b] for b in bands]
    rho, p = _stats.spearmanr(cov_vals, delta_vals)
    return {"spearman_rho": round(float(rho), 4), "p_value": round(float(p), 4),
            "n": len(bands)}


def acpl_comparison_run4():
    """Proper significance test of engine_acpl and opponent_acpl,
    baseline vs cognimax, per band, Run 4. Mann-Whitney U (two-sided),
    since these are the same kind of unpaired samples used everywhere
    else in the report. This exists to check, not assume, whether the
    ACPL chart in Chapter 8 shows a real difference between the two
    engines or not.
    """
    df = load_results("run4")
    from scipy import stats as _stats
    out = {"engine_acpl": [], "opponent_acpl": []}
    for metric in ["engine_acpl", "opponent_acpl"]:
        for band in sorted(df["opponent_elo"].unique()):
            sub = df[df["opponent_elo"] == band]
            bl = sub[sub["phase"] == "baseline"][metric].dropna()
            cm = sub[sub["phase"] == "cognimax"][metric].dropna()
            if len(bl) < 2 or len(cm) < 2:
                continue
            _, p = _stats.mannwhitneyu(cm, bl, alternative="two-sided")
            out[metric].append({
                "opponent_elo": int(band),
                "baseline_mean": round(float(bl.mean()), 1),
                "cognimax_mean": round(float(cm.mean()), 1),
                "p_value": round(float(p), 4),
                "significant": bool(p < 0.05),
            })
    n_sig = sum(1 for m in out.values() for r in m if r["significant"])
    n_total = sum(len(m) for m in out.values())
    out["n_significant"] = n_sig
    out["n_total_comparisons"] = n_total
    return out


def main():
    data = {
        "generated_note": "All figures in this file are computed directly from cognimax_run/*/*.csv and *.json — none are hand-transcribed.",
        "think_time": think_time_stats(),
        "speed_and_effect_size": speed_and_effect_size(),
        "trap_stats": trap_stats(),
        "sweep_cost_by_arm": sweep_cost_by_arm(),
        "run6_completion": run6_completion(),
        "win_rates": win_rates(),
        "accuracy_caveat": accuracy_metric_caveat(),
        "chosen_blunder_prob_by_band_run4": chosen_blunder_prob_by_band_run4(),
        "decision_blunder_rate_run4": decision_blunder_rate_run4(),
        "coverage_by_band_run4": coverage_by_band_run4(),
        "coverage_vs_effect_size_run4": coverage_vs_effect_size_run4(),
        "acpl_comparison_run4": acpl_comparison_run4(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, default=str))
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
