#!/usr/bin/env python3
"""R4 - QUICK_EVAL_NODES fidelity for the induced-error metric.

moves.csv's eval_after columns (QUICK_EVAL_NODES=10000) feed study F's
"opponent lost >=0.10 win-expectation" label and run3's secondary endpoint.
How often does the 10k-node label disagree with a 200k-node reference on the
same reply? Sampled consecutive-ply pairs from run2 games.

Usage: .venv/bin/python local_analysis/quickeval_fidelity.py [--pairs 600]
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
QUICK = 10_000
REF = 200_000
THRESH = 0.10


def exp_white(eng, board, nodes):
    if board.is_game_over(claim_draw=True):
        r = board.result(claim_draw=True)
        return {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
    info = eng.analyse(board, chess.engine.Limit(nodes=nodes))
    return info["score"].pov(chess.WHITE).wdl(
        model="sf", ply=board.ply()).expectation()


def sample_pairs(n, seed=21):
    """(fen_before_reply, reply_uci, band, phase) for opponent (maia) replies:
    positions right before a black-box opponent move, plies 8-80."""
    pairs, seen = [], set()
    for path in sorted(glob.glob(os.path.join(RUN, "games", "*.pgn"))):
        name = os.path.basename(path).replace(".pgn", "")
        phase, elo = name.split("_elo")
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                board = game.board()
                white_engine = "CogniMax" in (game.headers.get("White", "")) or \
                               "Stockfish" in (game.headers.get("White", ""))
                for i, move in enumerate(game.mainline_moves()):
                    opp_to_move = (board.turn == chess.WHITE) != white_engine
                    if 8 <= i <= 80 and opp_to_move:
                        key = board.board_fen() + move.uci()
                        if key not in seen:
                            seen.add(key)
                            pairs.append((board.fen(), move.uci(), int(elo),
                                          phase, white_engine))
                    board.push(move)
    random.Random(seed).shuffle(pairs)
    return pairs[:n]


def analyze(args):
    fen, reply, band, phase, white_engine = args
    board = chess.Board(fen)
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 128})
    try:
        rows = {}
        for tag, nodes in (("quick", QUICK), ("ref", REF)):
            before = exp_white(eng, board, nodes)
            after_board = board.copy()
            after_board.push(chess.Move.from_uci(reply))
            after = exp_white(eng, after_board, nodes)
            # engine POV delta caused by the opponent's reply
            sign = 1.0 if white_engine else -1.0
            rows[tag] = sign * (after - before)
        return {"band": band, "phase": phase,
                "delta_quick": rows["quick"], "delta_ref": rows["ref"],
                "err_quick": rows["quick"] >= THRESH,
                "err_ref": rows["ref"] >= THRESH}
    except Exception:
        return None
    finally:
        eng.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=600)
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()
    work = sample_pairs(args.pairs)
    print(f"{len(work)} reply pairs")
    rows = []
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(analyze, work)):
            if out:
                rows.append(out)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(work)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "quickeval_fidelity.csv"), index=False)

    agree = (df.err_quick == df.err_ref).mean()
    flip_fp = ((df.err_quick) & (~df.err_ref)).mean()
    flip_fn = ((~df.err_quick) & (df.err_ref)).mean()
    mae = (df.delta_quick - df.delta_ref).abs().mean()
    corr = df.delta_quick.corr(df.delta_ref)
    per_band = df.groupby("band").apply(
        lambda g: pd.Series({
            "label_agreement": (g.err_quick == g.err_ref).mean(),
            "err_rate_quick": g.err_quick.mean(),
            "err_rate_ref": g.err_ref.mean()}),
        include_groups=False).round(4)

    with open(os.path.join(OUT, "quickeval_fidelity.md"), "w") as f:
        f.write("# R4 - QUICK_EVAL_NODES (10k) vs 200k reference for the "
                f"induced-error label (>= {THRESH} win-exp)\n\n")
        f.write(f"{len(df)} opponent replies. Label agreement {agree:.4f} "
                f"(false-positive {flip_fp:.4f}, false-negative {flip_fn:.4f}); "
                f"delta MAE {mae:.4f}; r={corr:.3f}.\n\n")
        f.write(per_band.to_string() + "\n\n")
        f.write("Verdict: if agreement >= ~0.95 and per-band error rates match, "
                "study F's metric and run3's secondary endpoint are trustworthy "
                "at QUICK_EVAL_NODES=10000.\n")
    print(f"agreement {agree:.4f}  fp {flip_fp:.4f}  fn {flip_fn:.4f}  "
          f"mae {mae:.4f}  r {corr:.3f}")
    print(per_band.to_string())


if __name__ == "__main__":
    main()
