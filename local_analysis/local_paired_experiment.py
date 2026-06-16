#!/usr/bin/env python3
"""Local PAIRED pilot experiment with REAL engines - the unbiased H1/H2 test.

Why paired: in unpaired play, game-length variance (SD ~ 8 moves) swamps
small effects, and low-Elo games are short for BOTH engines (floor effect),
which can fake or hide an advantage gradient. The standard remedy from
engine testing (fishtest/TCEC style) is a shared OPENING SUITE: CogniMax and
the control play the *same* openings, with the *same* colors, against
opponents whose sampling RNG starts from the *same* seed. Every opening is
its own control; the per-opening DIFFERENCE is the measurement.

What runs: the actual notebook engine code (cells exec'd from
build_notebook.py - zero re-implementation of SCES), real Stockfish 18,
real maia3-5m on CPU. Control = full-strength Stockfish at CONTROL_DEPTH
(matched budget). Opponent = maia3 policy at TEMPERATURE=1.0, sampled with
a per-game seeded RNG (note: sampling is done from maia3's reported policy
distribution with our own seeded RNG for reproducibility).

Endpoints (per band):
  H1  paired delta moves-to-win (Wilcoxon signed-rank over opening x color
      cells where both arms won), win rates, and the floor-effect check
      (eval-slope: win-expectation gained per ply, which has no length floor)
  H2  trap_played / trap_rejected per 100 decisions + chosen blunder_prob +
      trap EV premium, by band

Usage (inside .venv-maia):
  local_analysis/.venv-maia/bin/python local_analysis/local_paired_experiment.py \
      [--bands 600 1600] [--openings 15] [--workers 7] [--smoke]

Resumable: finished games append to out/local_pilot/results.csv and are
never replayed.
"""
import argparse
import json
import os
import random
import sys
import time
import multiprocessing as mp

import chess
import chess.engine
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out", "local_pilot")
SF = os.path.join(HERE, "stockfish", "stockfish-ubuntu-x86-64-avx2")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)

OPENING_PLIES = 6
QUICK_NODES = 10_000
MAX_PLIES = 300
SEED = 42

# ---------------------------------------------------------------- engine ns
_worker = {}


def build_namespace():
    """Exec the REAL notebook cells with real engines injected - mirrors
    test_local.py's mechanism, but nothing is stubbed."""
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
    return ns


def init_worker():
    import torch
    torch.set_num_threads(2)   # 7 workers x 2 threads fits the box
    ns = build_namespace()
    control = chess.engine.SimpleEngine.popen_uci(SF)
    control.configure({"Threads": 1, "Hash": 256})
    quick = chess.engine.SimpleEngine.popen_uci(SF)
    quick.configure({"Threads": 1, "Hash": 64})
    _worker.update(ns=ns, control=control, quick=quick)


def cleanup_worker_engines():
    """Quit engines loaded in the MAIN process (opening generation) so they
    don't linger; workers manage their own."""
    for key in ("control", "quick"):
        try:
            _worker[key].quit()
        except Exception:
            pass
    try:
        _worker["ns"]["scorer"].quit()
    except Exception:
        pass
    _worker.clear()


def quick_eval_white(board):
    if board.is_game_over(claim_draw=True):
        r = board.result(claim_draw=True)
        return {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
    info = _worker["quick"].analyse(board, chess.engine.Limit(nodes=QUICK_NODES))
    return info["score"].pov(chess.WHITE).wdl(
        model="sf", ply=board.ply()).expectation()


def opponent_move(board, elo, rng):
    """Sample maia3 policy with OUR seeded rng (reproducible pairing)."""
    dist = _worker["ns"]["maia_policy"](board, elo)
    moves, probs = zip(*dist)
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return moves[rng.choice(len(moves), p=probs)]


def play_game(task):
    band, opening_idx, opening_uci, engine_white, arm = task
    ns = _worker["ns"]
    board = chess.Board()
    for u in opening_uci:
        board.push(chess.Move.from_uci(u))
    rng = np.random.default_rng(
        abs(hash((SEED, band, opening_idx, engine_white))) % (2**32))

    eng = None
    if arm == "cognimax":
        eng = ns["SCESEngine"](opponent_elo=band)
        eng.new_game()
    control_limit = chess.engine.Limit(depth=ns["CONTROL_DEPTH"])
    engine_color = chess.WHITE if engine_white else chess.BLACK

    decisions = []
    evals = [quick_eval_white(board)]
    t0 = time.time()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if board.turn == engine_color:
            if arm == "cognimax":
                move, rec = eng.choose_move(board)
                decisions.append({
                    "decision": rec.get("decision"),
                    "blunder_prob": rec.get("chosen_blunder_prob"),
                    "ev_best_safe": rec.get("ev_best_safe"),
                    "ev_best_trap": rec.get("ev_best_trap")})
            else:
                move = _worker["control"].play(board, control_limit).move
        else:
            move = opponent_move(board, band, rng)
        board.push(move)
        evals.append(quick_eval_white(board))

    result = board.result(claim_draw=True)
    if result == "*":
        result = "1/2-1/2"
    score_white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    engine_score = score_white if engine_white else 1.0 - score_white
    # eval slope: engine win-exp gained per ply over the early-middle game
    ev = np.asarray(evals)
    ev_engine = ev if engine_white else 1.0 - ev
    horizon = min(len(ev_engine) - 1, 30)
    slope = (ev_engine[horizon] - ev_engine[0]) / max(horizon, 1)
    return {
        "band": band, "opening_idx": opening_idx,
        "engine_color": "white" if engine_white else "black", "arm": arm,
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
        "decisions_json": json.dumps(decisions),
    }


OPENING_EVAL_WINDOW = 1.5   # pawns; standard suite practice - realistic
                            # lines, but no decided/mate positions at start


def gen_openings(bands, n_openings):
    """Shared opening suite per band: maia3-vs-maia3 at the band Elo,
    sampled with seeded rng, OPENING_PLIES plies, deduplicated, and
    FILTERED to |Stockfish depth-16 eval| <= OPENING_EVAL_WINDOW pawns
    (no mate scores). The eval audit of an unfiltered 600-band suite found
    a forced-mate start (scholar's mate line) - a pair starting there is
    dead data."""
    init_worker()  # use main process engines for generation
    suites = {}
    for band in bands:
        seen, suite, audit = set(), [], []
        attempt = 0
        while len(suite) < n_openings:
            rng = np.random.default_rng(abs(hash((SEED, "open", band,
                                                  attempt))) % (2**32))
            board = chess.Board()
            line = []
            for _ in range(OPENING_PLIES):
                mv = opponent_move(board, band, rng)
                line.append(mv.uci())
                board.push(mv)
                if board.is_game_over():
                    break
            key = tuple(line)
            attempt += 1
            if len(line) != OPENING_PLIES or key in seen:
                continue
            seen.add(key)
            info = _worker["quick"].analyse(board,
                                            chess.engine.Limit(depth=16))
            score = info["score"].pov(chess.WHITE)
            cp = score.score(mate_score=10000)
            if cp is None or abs(cp) > OPENING_EVAL_WINDOW * 100:
                audit.append({"line": list(line), "eval_cp": cp,
                              "rejected": True})
                continue
            audit.append({"line": list(line), "eval_cp": cp,
                          "rejected": False})
            suite.append(list(line))
        suites[band] = suite
        with open(os.path.join(OUT, f"opening_audit_{band}.json"), "w") as f:
            json.dump(audit, f, indent=1)
    with open(os.path.join(OUT, "openings.json"), "w") as f:
        json.dump({str(k): v for k, v in suites.items()}, f, indent=1)
    return suites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", type=int, nargs="+", default=[600, 1600])
    ap.add_argument("--openings", type=int, default=15)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.bands, args.openings, args.workers = [600], 1, 1

    opath = os.path.join(OUT, "openings.json")
    if os.path.exists(opath) and not args.smoke:
        suites = {int(k): v for k, v in json.load(open(opath)).items()}
        if not all(b in suites and len(suites[b]) >= args.openings
                   for b in args.bands):
            suites = gen_openings(args.bands, args.openings)
    else:
        suites = gen_openings(args.bands, args.openings)
    if _worker:
        cleanup_worker_engines()
    print("opening suites ready", flush=True)

    csv_path = os.path.join(OUT, "results.csv")
    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        done = {(r.band, r.opening_idx, r.engine_color, r.arm)
                for r in old.itertuples()}
        print(f"resume: {len(done)} games already recorded", flush=True)

    tasks = []
    for band in args.bands:
        for i in range(args.openings):
            for white in (True, False):
                for arm in ("cognimax", "baseline"):
                    key = (band, i, "white" if white else "black", arm)
                    if key not in done:
                        tasks.append((band, i, suites[band][i], white, arm))
    # interleave arms/bands so partial results stay balanced
    tasks.sort(key=lambda t: (t[1], t[0], t[3]))
    print(f"{len(tasks)} games to play", flush=True)

    # spawn, not fork: the main process has loaded torch (opening generation),
    # and forking after torch init inherits dead OpenMP locks -> deadlock.
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=init_worker) as pool:
        for i, row in enumerate(pool.imap_unordered(play_game, tasks)):
            pd.DataFrame([row]).to_csv(csv_path, mode="a",
                                       header=not os.path.exists(csv_path),
                                       index=False)
            print(f"[{i+1}/{len(tasks)}] {row['arm']} band={row['band']} "
                  f"open={row['opening_idx']} {row['engine_color']}: "
                  f"score={row['engine_score']} moves={row['num_moves']} "
                  f"({row['duration_sec']}s)", flush=True)
    print("ALL GAMES DONE")


if __name__ == "__main__":
    main()
