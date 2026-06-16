#!/usr/bin/env python3
"""Trap-threshold experiment: does the RISK_FACTOR dial behave like a
sliding P(mistake) threshold on REAL trap positions with REAL engines?

Design (scientific, no logged shortcuts):
  1. POSITIONS: real trap positions from run2 games - decisions the engine
     logged as trap_played or trap_rejected. Boards reconstructed by PGN
     replay. Deduplicated, stratified across Elo bands.
  2. OPPONENT SIMULATION: for each position, query REAL maia3-5m (CPU) at
     four opponent levels (600/1000/1400/1800) for the reply distribution
     to (a) the trap move and (b) the safe move.
  3. VALUES: every predicted reply position evaluated by REAL Stockfish 18
     (nodes=10000, Threads=1), win-expectation from CogniMax's POV - the
     same convention as the engine.
  4. DIAL: for lambda in {-16,-8,-4,0,+4,+8,+16}: play the trap iff
     EV_lambda(trap) > EV_lambda(safe).
  HYPOTHESES UNDER TEST:
  T1 monotone in lambda: for a fixed position x opponent level, once the
     trap is played at some lambda it stays played for all higher lambda
     (single switch point).
  T2 threshold ordering: the empirical P(mistake) required to play the
     trap DECREASES as lambda increases (cautious lambda demands
     near-certainty; aggressive lambda accepts low probability).
  T3 opponent-level response: for fixed lambda, raising opponent Elo
     (lower P(mistake)) flips trap decisions OFF, not on.

Run: local_analysis/.venv-maia/bin/python local_analysis/trap_threshold_experiment.py
"""
import glob
import json
import os
import random

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
SF = os.path.join(HERE, "..", "stockfish", "stockfish-ubuntu-x86-64-avx2")
RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
LAMBDAS = [-16, -8, -4, 0, 4, 8, 16]
ELOS = [600, 1000, 1400, 1800]
LEAF_NODES = 10_000
N_POSITIONS = 16
SEED = 31


def load_fens():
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


def make_maia():
    from maia3.uci import parse_args, Maia3UCIEngine
    args = parse_args(["--model", "maia3-5m", "--device", "cpu",
                       "--temperature", "1.0", "--multipv", "20",
                       "--seed", str(SEED)])
    m = Maia3UCIEngine(args)
    m.ensure_model_loaded()
    return m


def maia_policy(maia, board, elo):
    maia.self_elo = elo
    maia.oppo_elo = elo
    maia.multipv = 20
    maia.board = board.copy()
    maia._reset_history()
    _, top = maia.score_moves()
    dist = [(it["move"], float(it["policy"])) for it in top
            if board.is_legal(it["move"])]
    total = sum(p for _, p in dist)
    return [(m, p / total) for m, p in dist]


def exp_of(eng, board, pov, limit):
    if board.is_game_over(claim_draw=True):
        r = board.result(claim_draw=True)
        v = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
        return v if pov == chess.WHITE else 1.0 - v
    info = eng.analyse(board, limit)
    return info["score"].pov(pov).wdl(model="sf", ply=board.ply()).expectation()


def ev_lambda(pv, lam):
    p = np.array([x[0] for x in pv])
    v = np.array([x[1] for x in pv])
    p = p / p.sum()
    if abs(lam) < 1e-9:
        return float((p * v).sum())
    return float(logsumexp(lam * v, b=p) / lam)


def main():
    mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
    traps = mv[mv.decision.isin(["trap_played", "trap_rejected"])
               & mv.detail_json.notna() & (mv.trap_move_uci != "")].copy()
    fens = load_fens()
    traps["fen"] = [fens.get((r.game_id, r.ply)) for r in traps.itertuples()]
    traps = traps[traps.fen.notna()].drop_duplicates("fen")
    # stratify across bands, fixed seed
    def _pick(g):
        s = g.sample(min(2, len(g)), random_state=SEED)
        s["opponent_elo"] = g.name
        return s
    sample = traps.groupby("opponent_elo", group_keys=False).apply(_pick)
    if len(sample) < N_POSITIONS:
        extra = traps[~traps.fen.isin(sample.fen)].sample(
            min(N_POSITIONS - len(sample), len(traps) - len(sample)),
            random_state=SEED)
        sample = pd.concat([sample, extra])
    sample = sample.head(N_POSITIONS)
    print(f"{len(sample)} unique real trap positions selected "
          f"({(sample.decision == 'trap_played').sum()} played / "
          f"{(sample.decision == 'trap_rejected').sum()} rejected in run2)")

    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 2, "Hash": 256})
    maia = make_maia()
    leaf = chess.engine.Limit(nodes=LEAF_NODES)

    rows = []
    for k, r in enumerate(sample.itertuples()):
        board = chess.Board(r.fen)
        us = board.turn
        cands = json.loads(r.detail_json)
        safe_mv = max(cands, key=lambda c: c["obj"])["move"]
        trap_mv = r.trap_move_uci
        if trap_mv == safe_mv:
            continue
        # our-POV objective anchor for P(mistake): eval after the SAFE move
        b_safe = board.copy(); b_safe.push(chess.Move.from_uci(safe_mv))
        safe_obj = exp_of(eng, b_safe, us, chess.engine.Limit(depth=8))
        for elo in ELOS:
            data = {}
            for tag, mvu in (("trap", trap_mv), ("safe", safe_mv)):
                child = board.copy(); child.push(chess.Move.from_uci(mvu))
                pv = []
                for reply, p in maia_policy(maia, child, elo):
                    after = child.copy(); after.push(reply)
                    pv.append((p, exp_of(eng, after, us, leaf)))
                data[tag] = pv
            p_mistake = sum(p for p, v in data["trap"] if v > safe_obj)
            for lam in LAMBDAS:
                rows.append({
                    "pos": k, "fen": r.fen, "band_orig": r.opponent_elo,
                    "orig_decision": r.decision, "sim_elo": elo,
                    "p_mistake": p_mistake, "lam": lam,
                    "ev_trap": ev_lambda(data["trap"], lam),
                    "ev_safe": ev_lambda(data["safe"], lam),
                    "plays_trap": ev_lambda(data["trap"], lam)
                    > ev_lambda(data["safe"], lam),
                })
        print(f"  position {k+1}/{len(sample)} done", flush=True)
    eng.quit()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "trap_threshold_experiment.csv"), index=False)

    # T1 monotonicity: single switch point in lambda per (pos, elo)
    viol = 0
    cells = 0
    for (pos, elo), g in df.groupby(["pos", "sim_elo"]):
        seq = g.sort_values("lam").plays_trap.astype(int).values
        cells += 1
        if np.any(np.diff(seq) < 0):
            viol += 1
    # T2: per-lambda empirical threshold = midpoint between highest
    # p_mistake NOT played and lowest p_mistake played
    t2 = []
    for lam, g in df.groupby("lam"):
        played = g[g.plays_trap]
        not_played = g[~g.plays_trap]
        t2.append({
            "lam": lam,
            "play_rate": g.plays_trap.mean(),
            "min_p_played": played.p_mistake.min() if len(played) else np.nan,
            "max_p_not_played": (not_played.p_mistake.max()
                                 if len(not_played) else np.nan),
            "mean_p_played": played.p_mistake.mean() if len(played) else np.nan,
        })
    t2 = pd.DataFrame(t2).round(3)
    # T3: for fixed lambda, does raising elo ever turn a trap ON that was
    # OFF at a lower elo with HIGHER p_mistake? count direction flips
    t3_on_flips = 0
    t3_cells = 0
    for (pos, lam), g in df.groupby(["pos", "lam"]):
        g = g.sort_values("sim_elo")
        if g.p_mistake.is_monotonic_decreasing:
            t3_cells += 1
            seq = g.plays_trap.astype(int).values
            if np.any(np.diff(seq) > 0):
                t3_on_flips += 1

    with open(os.path.join(OUT, "trap_threshold_experiment.md"), "w") as f:
        f.write("# Trap-threshold experiment - real positions, real maia3, "
                "real Stockfish\n\n")
        f.write(f"{df.pos.nunique()} real trap positions x {len(ELOS)} "
                f"simulated opponent levels x {len(LAMBDAS)} lambda values "
                f"({len(df)} decisions).\n\n")
        f.write("## T2 - the sliding threshold\n\n" + t2.to_string(index=False)
                + "\n\n")
        f.write(f"## T1 - monotone in lambda: {cells - viol}/{cells} "
                f"(pos x elo) cells have a single switch point\n\n")
        f.write(f"## T3 - opponent-level response: {t3_on_flips}/{t3_cells} "
                "cells turned a trap ON when the opponent got stronger "
                "(0 expected)\n\n")
        f.write("p_mistake = real maia3 probability mass on replies that "
                "leave us better than the safe line (Stockfish-valued).\n")
    print(t2.to_string(index=False))
    print(f"T1 single-switch: {cells - viol}/{cells}; "
          f"T3 wrong-direction flips: {t3_on_flips}/{t3_cells}")


if __name__ == "__main__":
    main()
