#!/usr/bin/env python3
"""A2 - Hypothesis tests on run4 (N=100/arm, 8 bands, current engine).

Ports hypothesis_tests.py (run2) to run4. Same tests; run4 uses the
current engine (EV_TIEBREAK band rule live, candidate bundle config).

H1: CogniMax wins in fewer moves than matched Stockfish control; advantage
    decays with Elo.  Test: per-band Cliff's delta + permutation trend test
    (Kendall tau between Elo and per-band Cliff's delta; H1 predicts tau>0).

H2: trap usage declines with Elo.
    (a) trap decisions per 100 decisions vs Elo
    (b) chosen-move blunder_prob vs Elo
    (c) trap EV premium (best-trap EV - best-safe EV) vs Elo

H3: blunder_prob calibrated (engine's trap threshold correlates with Elo).
    Spearman correlation of chosen_blunder_prob vs Elo on trap events.

Also includes a live Stockfish verification pass (same as run2 version,
adapted to run4 PGN/moves structure).
"""
import glob
import json
import os
import random
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd
from scipy import stats

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
SF = os.path.join(HERE, "..", "stockfish", "stockfish-ubuntu-x86-64-avx2")
rng = np.random.default_rng(17)

res = pd.read_csv(os.path.join(RUN, "results.csv"))
mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
cm = mv[mv.player == "cognimax"].copy()

lines = ["# Hypothesis tests on run4 (N=100/arm, current engine)", ""]


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


# ============================================================== H1 =========
wins = res[res.winner == "engine"]
bands = sorted(res.opponent_elo.unique())
deltas = {}
for elo in bands:
    ct = wins[(wins.opponent_elo == elo) & (wins.phase == "baseline")].num_moves
    cg = wins[(wins.opponent_elo == elo) & (wins.phase == "cognimax")].num_moves
    deltas[elo] = cliffs_delta(cg, ct)

obs_tau = stats.kendalltau(list(deltas.keys()), list(deltas.values())).statistic

B = 4000
perm_taus = np.empty(B)
grp = {e: wins[wins.opponent_elo == e] for e in bands}
for i in range(B):
    ds = []
    for e in bands:
        g = grp[e]
        lab = rng.permutation(g.phase.values)
        ds.append(cliffs_delta(g.num_moves[lab == "cognimax"],
                               g.num_moves[lab == "baseline"]))
    perm_taus[i] = stats.kendalltau(bands, ds).statistic
p_h1 = (np.sum(perm_taus >= obs_tau) + 1) / (B + 1)
p_two = (np.sum(np.abs(perm_taus) >= abs(obs_tau)) + 1) / (B + 1)

lines += ["## H1 — advantage curve (run4, N=100/arm, current engine)", "",
          "Cliff's delta on moves-to-win (cognimax − control; negative = "
          "CogniMax faster):", ""]
lines += [f"- Elo {e}: delta = {d:+.3f}" for e, d in deltas.items()]
lines += ["",
          f"Trend (Kendall tau between Elo and delta): **{obs_tau:+.3f}** — "
          f"{'NEGATIVE means advantage GROWS with Elo (opposite of H1 decay prediction).' if obs_tau < 0 else 'POSITIVE means advantage DECAYS with Elo (H1 direction).'}",
          f"Permutation test (B={B}): one-sided p (H1 direction: tau>0) = "
          f"{p_h1:.4f}; two-sided p = {p_two:.4f}.", ""]

# Per-band Mann-Whitney with Holm correction
from scipy.stats import mannwhitneyu

mw_rows = []
for elo in bands:
    ct = wins[(wins.opponent_elo == elo) & (wins.phase == "baseline")].num_moves
    cg = wins[(wins.opponent_elo == elo) & (wins.phase == "cognimax")].num_moves
    u, p = mannwhitneyu(cg, ct, alternative="less")
    mw_rows.append({"elo": elo, "n_cm": len(cg), "n_ctrl": len(ct),
                    "med_cm": cg.median(), "med_ctrl": ct.median(),
                    "delta_med": cg.median() - ct.median(),
                    "cliff_d": deltas[elo], "p_mw": p})
mw_df = pd.DataFrame(mw_rows).set_index("elo")

# Holm correction
ps = mw_df["p_mw"].values
order = np.argsort(ps)
n = len(ps)
adj = np.full(n, np.nan)
running_max = 0.0
for rank, idx in enumerate(order):
    adj[idx] = max(running_max, ps[idx] * (n - rank))
    running_max = adj[idx]
mw_df["p_holm"] = np.minimum(adj, 1.0)
mw_df["sig"] = mw_df["p_holm"].apply(lambda p: "**" if p < 0.05 else ("*" if p < 0.1 else ""))

lines += ["### Per-band Mann-Whitney U (one-sided: CogniMax fewer moves)", ""]
lines.append(mw_df.round(4).to_string())
lines.append("")

# ============================================================== H2 =========
cm["is_trap_dec"] = cm.decision.isin(["trap_played", "trap_rejected"])
lines += ["## H2 — trap usage and exploitative pressure vs opponent Elo (run4)", ""]


def per_game(frame, col):
    g = frame.groupby("game_id")[col].agg(["sum", "count"])
    return g["sum"].values.astype(float), g["count"].values.astype(float)


def boot_ratio(sums, counts, n=4000):
    k = len(sums)
    idx = rng.integers(0, k, size=(n, k))
    num, den = sums[idx].sum(axis=1), counts[idx].sum(axis=1)
    vals = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
    return np.nanpercentile(vals, [2.5, 97.5])


def trend_pvalue(frame, col, n=4000):
    gstat = frame.groupby(["opponent_elo", "game_id"])[col].mean().reset_index()
    obs = gstat.groupby("opponent_elo")[col].mean()
    obs_tau = stats.kendalltau(obs.index, obs.values).statistic
    taus = np.empty(n)
    labels = gstat.opponent_elo.values.copy()
    for i in range(n):
        lab = rng.permutation(labels)
        m = pd.DataFrame({"e": lab, "v": gstat[col].values}).groupby("e").v.mean()
        taus[i] = stats.kendalltau(m.index, m.values).statistic
    p_one = (np.sum(taus <= obs_tau) + 1) / (n + 1)
    return obs_tau, p_one


for label, col, frame in [
        ("(a) trap decisions per 100 decisions", "is_trap_dec", cm),
        ("(b) chosen-move blunder_prob", "chosen_blunder_prob",
         cm[cm.chosen_blunder_prob.notna()])]:
    rows = []
    for elo, g in frame.groupby("opponent_elo"):
        s, c = per_game(g.assign(v=g[col].astype(float)), "v")
        lo, hi = boot_ratio(s, c)
        scale = 100 if col == "is_trap_dec" else 1
        rows.append(f"- Elo {elo}: {g[col].astype(float).mean()*scale:.2f} "
                    f"[{lo*scale:.2f}, {hi*scale:.2f}]")
    tau, p = trend_pvalue(frame.assign(**{col: frame[col].astype(float)}), col)
    lines += [f"### {label}", ""] + rows + [
        "", f"Trend: Kendall tau = {tau:+.3f}, one-sided p (decline with "
        f"Elo) = {p:.4f}", ""]

# (c) trap EV premium from detail_json
prem_rows = []
for r in cm[cm.detail_json.notna() & (cm.detail_json != "")].itertuples():
    try:
        cands = json.loads(r.detail_json)
    except Exception:
        continue
    traps = [c for c in cands if c.get("is_trap")]
    safes = [c for c in cands if not c.get("is_trap")]
    if traps and safes:
        prem_rows.append({"game_id": r.game_id, "opponent_elo": r.opponent_elo,
                          "premium": max(t["ev"] for t in traps)
                          - max(s["ev"] for s in safes)})
prem = pd.DataFrame(prem_rows)
rows = []
for elo, g in prem.groupby("opponent_elo"):
    s, c = per_game(g.assign(v=g.premium), "v")
    lo, hi = boot_ratio(s, c)
    rows.append(f"- Elo {elo}: {g.premium.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                f"(n={len(g)})")
tau_c, p_c = trend_pvalue(prem, "premium")
lines += ["### (c) trap EV premium (best-trap EV - best-safe EV, decisions "
          "with a trap candidate)", ""] + rows + [
    "", f"Trend: Kendall tau = {tau_c:+.3f}, one-sided p (decline with Elo) "
    f"= {p_c:.4f}",
    "", "A negative premium = model judges trap worse than safe move against "
    "this opponent; H2 predicts premium falls as Elo rises.", ""]

# ============================================================== H3 =========
lines += ["## H3 — blunder_prob calibration (Spearman, trap events)", ""]
trap_events = cm[(cm.decision == "trap_played") & cm.chosen_blunder_prob.notna()]
if len(trap_events) > 0:
    rho, p_h3 = stats.spearmanr(trap_events.opponent_elo, trap_events.chosen_blunder_prob)
    lines += [
        f"Trap events: {len(trap_events)} (decisions where engine played a trap)",
        f"Spearman ρ (chosen_blunder_prob vs Elo): **{rho:+.4f}**, p = {p_h3:.4f}",
        "(Negative ρ = engine demanded higher blunder probability to play traps "
        "against weaker opponents — H3 supported if ρ < 0 and significant)", ""
    ]
else:
    lines += ["No trap_played decisions found.", ""]

# ====================================================== LIVE STOCKFISH =====
def load_positions():
    fens = {}
    for path in sorted(glob.glob(os.path.join(RUN, "games", "*.pgn"))):
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                gid = game.headers.get("GameId", "")
                board = game.board()
                for i, move in enumerate(game.mainline_moves(), start=1):
                    fens[(gid, i)] = board.fen()
                    board.push(move)
    return fens


def live_check(args):
    fen, logged = args
    board = chess.Board(fen)
    mover = board.turn
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 128})
    try:
        infos = eng.analyse(board, chess.engine.Limit(depth=8), multipv=12)
        local = {i["pv"][0].uci():
                 i["score"].pov(mover).wdl(model="sf",
                                           ply=board.ply()).expectation()
                 for i in infos if "pv" in i}
        out = []
        for movu, obj_logged in logged.items():
            if movu in local:
                out.append({"move": movu, "logged": obj_logged,
                            "local": local[movu],
                            "abs_err": abs(local[movu] - obj_logged)})
        top_logged = max(logged, key=logged.get)
        top_local = max(local, key=local.get) if local else None
        return out, (top_logged == top_local), (top_logged in local)
    finally:
        eng.quit()


fens = load_positions()
sample_df = cm[cm.detail_json.notna() & (cm.detail_json != "")].sample(
    min(120, len(cm[cm.detail_json.notna() & (cm.detail_json != "")])),
    random_state=5)
work = []
for r in sample_df.itertuples():
    fen = fens.get((r.game_id, r.ply))
    if fen is None:
        continue
    try:
        cands = json.loads(r.detail_json)
    except Exception:
        continue
    work.append((fen, {c["move"]: c["obj"] for c in cands}))

err_rows, top_match, top_in = [], 0, 0
import multiprocessing as _mp
_Pool = _mp.get_context("fork").Pool
with _Pool(min(12, os.cpu_count() or 4)) as pool:
    for out, tmatch, tin in pool.imap_unordered(live_check, work):
        err_rows.extend(out)
        top_match += bool(tmatch)
        top_in += bool(tin)
edf = pd.DataFrame(err_rows)
lines += ["## Live Stockfish verification (run4 positions)", "",
          f"{len(work)} positions reconstructed from run4 PGNs; real "
          "Stockfish 18 re-run locally at depth 8, multipv 12, Threads 1.",
          f"- candidate evals compared: {len(edf)}",
          f"- |logged obj - locally recomputed obj|: median "
          f"{edf.abs_err.median():.4f}, mean {edf.abs_err.mean():.4f}, "
          f"95p {edf.abs_err.quantile(0.95):.4f}" if len(edf) else "- no evals compared",
          f"- logged top candidate also local top: "
          f"{top_match}/{len(work)}",
          f"- logged top candidate in local multipv list: "
          f"{top_in}/{len(work)}", ""]

report = "\n".join(lines)
with open(os.path.join(OUT, "hypothesis_tests_run4.md"), "w") as f:
    f.write(report)
print(report)
