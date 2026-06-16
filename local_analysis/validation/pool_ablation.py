#!/usr/bin/env python3
"""R3 - MAX_SACRIFICE x ROOT_MULTIPV ablation (Stockfish-only).

Neither constant has ever been swept (EVIDENCE_AUDIT E06/E07). One depth-8
multipv-20 search per position yields every ROOT_MULTIPV value by prefix;
the MAX_SACRIFICE filter is applied offline. A depth-18 search provides the
"deep best" reference (same convention as study D).

Metrics per (ROOT_MULTIPV, MAX_SACRIFICE):
  retention      - P(deep-best move is in the filtered pool)
  pool_size      - mean filtered-pool size (compute cost proxy: SCES evaluates
                   up to K_TOP+K_PROVOCATIVE=8 of these, but maia/leaf work
                   scales with what the pool offers)
  trap_zone      - mean # pool moves OUTSIDE the objective top-4 (provocative
                   supply: what K_PROVOCATIVE has to choose from)
  filter_binds   - P(filter removed at least one multipv move)

Usage: .venv/bin/python local_analysis/pool_ablation.py [--positions 400]
"""
import argparse
import glob
import os
import random
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
OUT = os.path.join(HERE, "..", "out")
SF = os.path.join(HERE, "..", "stockfish", "stockfish-ubuntu-x86-64-avx2")

CANDIDATE_DEPTH = 8
DEEP_DEPTH = 18
MULTIPV_FULL = 20
GRID_MS = [0.08, 0.10, 0.15, 0.20, 0.30]
GRID_MPV = [8, 12, 16, 20]


def exp_of(info, pov, board):
    return info["score"].pov(pov).wdl(model="sf", ply=board.ply()).expectation()


def sample_positions(n, seed=13):
    seen, pool = set(), []
    for path in sorted(glob.glob(os.path.join(RUN, "games", "*.pgn"))):
        name = os.path.basename(path).replace(".pgn", "")
        phase, elo = name.split("_elo")
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                board = game.board()
                for i, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if 8 <= i <= 60:
                        key = board.board_fen() + (" w" if board.turn else " b")
                        if key not in seen and not board.is_game_over():
                            seen.add(key)
                            pool.append((board.fen(), int(elo), phase, i))
    random.Random(seed).shuffle(pool)
    return pool[:n]


def analyze(args):
    fen, band, phase, ply = args
    board = chess.Board(fen)
    mover = board.turn
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 128})
    try:
        infos = eng.analyse(board, chess.engine.Limit(depth=CANDIDATE_DEPTH),
                            multipv=MULTIPV_FULL)
        cands = [(i["pv"][0], exp_of(i, mover, board)) for i in infos if "pv" in i]
        if len(cands) < 4:
            return None
        deep = eng.analyse(board, chess.engine.Limit(depth=DEEP_DEPTH))
        deep_best = deep["pv"][0]
        top4 = {m for m, _ in sorted(cands, key=lambda t: -t[1])[:4]}
        rows = []
        for mpv in GRID_MPV:
            sub = cands[:mpv]
            best = max(e for _, e in sub)
            for ms in GRID_MS:
                kept = [(m, e) for m, e in sub if e >= best - ms]
                rows.append({
                    "fen": fen, "band": band, "ply": ply,
                    "root_multipv": mpv, "max_sacrifice": ms,
                    "retention": deep_best in {m for m, _ in kept},
                    "pool_size": len(kept),
                    "trap_zone": sum(1 for m, _ in kept if m not in top4),
                    "filter_binds": len(kept) < len(sub),
                })
        return rows
    finally:
        eng.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    work = sample_positions(args.positions)
    print(f"{len(work)} positions")
    rows = []
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(analyze, work)):
            if out:
                rows.extend(out)
            if (i + 1) % 40 == 0:
                print(f"  {i + 1}/{len(work)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pool_ablation.csv"), index=False)

    summ = df.groupby(["root_multipv", "max_sacrifice"]).agg(
        retention=("retention", "mean"),
        pool_size=("pool_size", "mean"),
        trap_zone=("trap_zone", "mean"),
        filter_binds=("filter_binds", "mean"),
    ).round(4)
    # low-band slice: traps matter most where opponents are weak
    lo = df[df.band <= 1000].groupby(["root_multipv", "max_sacrifice"]).agg(
        retention=("retention", "mean"), trap_zone=("trap_zone", "mean")).round(4)

    with open(os.path.join(OUT, "pool_ablation.md"), "w") as f:
        f.write("# R3 - MAX_SACRIFICE x ROOT_MULTIPV pool ablation\n\n")
        f.write(f"{df.fen.nunique()} positions, depth-{CANDIDATE_DEPTH} "
                f"multipv-{MULTIPV_FULL} base searches, deep ref depth "
                f"{DEEP_DEPTH}. Default config marked: multipv=12, ms=0.15.\n\n")
        f.write("## All bands\n\n" + summ.to_string() + "\n\n")
        f.write("## Bands <= 1000 only\n\n" + lo.to_string() + "\n")
    print(summ.to_string())


if __name__ == "__main__":
    main()
