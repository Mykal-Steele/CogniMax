#!/usr/bin/env python3
"""Sweep3: does the RISK_FACTOR dial change the moves-to-win and
trap-usage trends across opponent strength?

Two new arms - cognimax at lambda=-16 (cautious/risk-averse, rho=0) and
lambda=+16 (max risk, rho=1) - replayed against the SAME maia3-CPU opponents
and SAME opening suite already used by the local paired pilot
(local_paired_experiment.py), at bands 600 and 1600. The existing
"baseline" arm (Stockfish at CONTROL_DEPTH, matched budget) from that pilot
is reused unchanged as the same-depth reference - not rerun.

Lambda is applied ONLY at the root candidate's immediate-reply distribution
(the `collect=replies` call in choose_move), via entropic EV =
logsumexp(lambda*v, b=p)/lambda - exactly the mechanism validated in
risk_factor_study.py (3102/3102 reproduction at rho=0.5) and
trap_threshold_experiment.py (T1/T2/T3). Deeper search plies are unchanged
(plain expectation), so this isolates the root risk-appetite knob.

Usage (inside .venv-maia):
  local_analysis/.venv-maia/bin/python local_analysis/sweep3_risk_factor.py \
      [--bands 600 1600] [--openings 4] [--workers 6] [--smoke]

Resumable: finished games append to out/sweep3/results.csv.
"""
import argparse
import json
import os
import sys
import time
import multiprocessing as mp

import chess
import chess.engine
import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out", "sweep3")
PILOT_OUT = os.path.join(HERE, "out", "local_pilot")
SF = os.path.join(HERE, "stockfish", "stockfish-ubuntu-x86-64-avx2")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)

QUICK_NODES = 10_000
MAX_PLIES = 300
SEED = 42
LAMBDAS = [-16.0, 16.0]

_worker = {}


def _entropic_chance_node(lam):
    def _chance_node(self, board, depth, collect=None):
        ev = 0.0
        pairs = []
        for move, p in self.opponent_dist(board):
            board.push(move)
            v = self.value(board, depth - 1)
            board.pop()
            ev += p * v
            pairs.append((p, v))
            if collect is not None:
                collect.append({"move": move.uci(), "p": round(p, 4), "value": round(v, 4)})
        if collect is not None and pairs:
            p = np.array([x[0] for x in pairs])
            v = np.array([x[1] for x in pairs])
            p = p / p.sum()
            return float(logsumexp(lam * v, b=p) / lam)
        return ev
    return _chance_node


def build_namespace(lam):
    import build_notebook
    src = {name: s for kind, name, s in build_notebook.CELLS if kind == "code"}
    ns = {"__name__": "__cognimax_local__", "display": print,
          "OUTPUT_BASE": OUT, "STOCKFISH_PATH": SF}
    exec(compile(src["c_output"], "<c_output>", "exec"), ns)
    exec(compile(src["c_config"], "<c_config>", "exec"), ns)

    scorer = chess.engine.SimpleEngine.popen_uci(SF)
    scorer.configure({"Threads": 1, "Hash": 256})
    ns["scorer"] = scorer
    ns["MAIA_CALLS"] = {"n": 0}

    from maia3.uci import parse_args, Maia3UCIEngine
    args = parse_args(["--model", "maia3-5m", "--device", "cpu",
                       "--temperature", "1.0", "--multipv", "20",
                       "--seed", str(SEED)])
    maia = Maia3UCIEngine(args)
    maia.ensure_model_loaded()

    def maia_query(board, elo):
        maia.self_elo = elo
        maia.oppo_elo = elo
        maia.multipv = 20
        maia.board = board.copy()
        maia._reset_history()
        ns["MAIA_CALLS"]["n"] += 1
        sampled, top = maia.score_moves()
        dist = [(item["move"], float(item["policy"])) for item in top]
        legal = [(m, p) for m, p in dist if board.is_legal(m)]
        if not legal:
            raise RuntimeError(f"maia3 returned no legal moves at {board.fen()}")
        total = sum(p for _, p in legal)
        legal = [(m, p / total) for m, p in legal]
        if not board.is_legal(sampled):
            sampled = max(legal, key=lambda t: t[1])[0]
        return sampled, legal

    ns["maia_query"] = maia_query
    ns["maia_policy"] = lambda board, elo: maia_query(board, elo)[1]
    ns["maia_sample"] = lambda board, elo: maia_query(board, elo)[0]
    exec(compile(src["c_evalhelpers"], "<c_evalhelpers>", "exec"), ns)
    exec(compile(src["c_sces"], "<c_sces>", "exec"), ns)

    # entropic risk dial: only the root-level reply distribution is
    # re-aggregated with logsumexp(lambda*v)/lambda instead of the mean.
    ns["SCESEngine"]._chance_node = _entropic_chance_node(lam)
    return ns


def init_worker(lam):
    import torch
    torch.set_num_threads(2)
    ns = build_namespace(lam)
    _worker.update(ns=ns, lam=lam)


def quick_eval_white(board):
    if board.is_game_over(claim_draw=True):
        r = board.result(claim_draw=True)
        return {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
    info = _worker["ns"]["scorer"].analyse(board, chess.engine.Limit(nodes=QUICK_NODES))
    return info["score"].pov(chess.WHITE).wdl(
        model="sf", ply=board.ply()).expectation()


def opponent_move(board, elo, rng):
    dist = _worker["ns"]["maia_policy"](board, elo)
    moves, probs = zip(*dist)
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return moves[rng.choice(len(moves), p=probs)]


def play_game(task):
    band, opening_idx, opening_uci, engine_white, lam = task
    ns = _worker["ns"]
    board = chess.Board()
    for u in opening_uci:
        board.push(chess.Move.from_uci(u))
    rng = np.random.default_rng(
        abs(hash((SEED, band, opening_idx, engine_white))) % (2**32))

    eng = ns["SCESEngine"](opponent_elo=band)
    eng.new_game()
    engine_color = chess.WHITE if engine_white else chess.BLACK

    decisions = []
    evals = [quick_eval_white(board)]
    t0 = time.time()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if board.turn == engine_color:
            move, rec = eng.choose_move(board)
            decisions.append({
                "decision": rec.get("decision"),
                "blunder_prob": rec.get("chosen_blunder_prob")})
        else:
            move = opponent_move(board, band, rng)
        board.push(move)
        evals.append(quick_eval_white(board))

    result = board.result(claim_draw=True)
    if result == "*":
        result = "1/2-1/2"
    score_white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    engine_score = score_white if engine_white else 1.0 - score_white
    ev = np.asarray(evals)
    ev_engine = ev if engine_white else 1.0 - ev
    horizon = min(len(ev_engine) - 1, 30)
    slope = (ev_engine[horizon] - ev_engine[0]) / max(horizon, 1)
    return {
        "band": band, "opening_idx": opening_idx,
        "engine_color": "white" if engine_white else "black",
        "arm": f"cognimax_l{lam:+.0f}",
        "lam": lam,
        "result": result, "engine_score": engine_score,
        "num_moves": (board.ply() + 1) // 2, "num_plies": board.ply(),
        "termination": ("checkmate" if board.is_checkmate() else
                        "draw" if engine_score == 0.5 else "other"),
        "eval_slope30": float(slope),
        "traps_played": sum(d["decision"] == "trap_played" for d in decisions),
        "traps_rejected": sum(d["decision"] == "trap_rejected" for d in decisions),
        "n_decisions": len(decisions),
        "mean_blunder_prob": (float(np.mean([d["blunder_prob"] for d in decisions
                                             if d["blunder_prob"] is not None]))
                              if any(d["blunder_prob"] is not None
                                     for d in decisions) else None),
        "duration_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", type=int, nargs="+", default=[600, 1600])
    ap.add_argument("--openings", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.bands, args.openings, args.workers = [600], 1, 1

    opath = os.path.join(PILOT_OUT, "openings.json")
    suites = {int(k): v for k, v in json.load(open(opath)).items()}
    for b in args.bands:
        assert b in suites and len(suites[b]) >= args.openings, \
            f"need >= {args.openings} openings for band {b}, have {len(suites.get(b, []))}"

    csv_path = os.path.join(OUT, "results.csv")
    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        done = {(r.band, r.opening_idx, r.engine_color, r.lam) for r in old.itertuples()}
        print(f"resume: {len(done)} games already recorded", flush=True)

    tasks = []
    for band in args.bands:
        for i in range(args.openings):
            for white in (True, False):
                for lam in LAMBDAS:
                    key = (band, i, "white" if white else "black", lam)
                    if key not in done:
                        tasks.append((band, i, suites[band][i], white, lam))
    tasks.sort(key=lambda t: (t[4], t[0], t[1], t[3]))
    print(f"{len(tasks)} games to play", flush=True)

    # group by lambda so each worker pool only builds one namespace per run;
    # spawn (not fork) - torch is loaded inside build_namespace.
    ctx = mp.get_context("spawn")
    for lam in LAMBDAS:
        lam_tasks = [t for t in tasks if t[4] == lam]
        if not lam_tasks:
            continue
        with ctx.Pool(args.workers, initializer=init_worker, initargs=(lam,)) as pool:
            for i, row in enumerate(pool.imap_unordered(play_game, lam_tasks)):
                pd.DataFrame([row]).to_csv(csv_path, mode="a",
                                           header=not os.path.exists(csv_path),
                                           index=False)
                print(f"[lam={lam:+.0f} {i+1}/{len(lam_tasks)}] band={row['band']} "
                      f"open={row['opening_idx']} {row['engine_color']}: "
                      f"score={row['engine_score']} moves={row['num_moves']} "
                      f"traps={row['traps_played']}/{row['traps_played']+row['traps_rejected']} "
                      f"({row['duration_sec']}s)", flush=True)
    print("ALL GAMES DONE")


if __name__ == "__main__":
    main()
