#!/usr/bin/env python3
"""Study E - calibrating the 600-Elo baseline blend (CPU-friendly, needs maia3).

The main experiment's 600-band baseline is Skill-Level-0 Stockfish with a
~150-node cap, which is likely stronger than a real 600 player (UCI_Elo floor
is 1320). plan.md's preferred fix is BASELINE_600_MODE="blend": with
probability BLEND_RANDOM_PROB play a random legal move, otherwise the Skill-0
move. This script finds the BLEND_RANDOM_PROB where the blend scores ~50%
against maia3-600 - i.e. a *calibrated* 600-strength baseline.

No SCES involved: each game is one maia3 forward pass per opponent ply plus a
tiny Stockfish search, so CPU is fine (no GPU needed).

Run inside the maia venv:
    local_analysis/.venv-maia/bin/python local_analysis/blend_calibration.py \
        [--sf PATH] [--games 16] [--probs 0.0 0.2 0.35 0.5]

Resumable: finished games are appended to out/blend_calibration.csv and
never replayed.
"""
import argparse
import os
import random

import chess
import chess.engine
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CSV = os.path.join(OUT, "blend_calibration.csv")
SF_DEFAULT = os.path.join(HERE, "stockfish", "stockfish-ubuntu-x86-64-avx2")

TARGET_ELO = 600
SKILL_NODES = 150          # the main notebook's Skill-0 node cap
MAIA_MODEL = "maia3-5m"
TEMPERATURE = 1.0
MAIA_MULTIPV = 20
MAX_PLIES = 300
SEED = 42


def make_maia():
    from maia3.uci import parse_args, Maia3UCIEngine
    base = ["--model", MAIA_MODEL, "--device", "cpu",
            "--temperature", str(TEMPERATURE), "--multipv", str(MAIA_MULTIPV)]
    for extra in (["--seed", str(SEED)], []):
        try:
            args = parse_args(base + extra)
            break
        except SystemExit:
            continue
    else:
        raise RuntimeError("maia3 parse_args rejected all argument sets")
    maia = Maia3UCIEngine(args)
    maia.ensure_model_loaded()
    return maia


def maia_move(maia, board, elo):
    maia.self_elo = elo
    maia.oppo_elo = elo
    maia.multipv = MAIA_MULTIPV
    maia.board = board.copy()
    maia._reset_history()
    sampled, top = maia.score_moves()
    if not board.is_legal(sampled):
        legal = [(i["move"], i["policy"]) for i in top
                 if board.is_legal(i["move"])]
        if not legal:
            return random.choice(list(board.legal_moves))
        sampled = max(legal, key=lambda t: t[1])[0]
    return sampled


def play_game(sf, maia, blend_prob, engine_white, rng):
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        engine_turn = board.turn == (chess.WHITE if engine_white else chess.BLACK)
        if engine_turn:
            if rng.random() < blend_prob:
                move = rng.choice(list(board.legal_moves))
            else:
                move = sf.play(board, chess.engine.Limit(nodes=SKILL_NODES)).move
        else:
            move = maia_move(maia, board, TARGET_ELO)
        board.push(move)
    result = board.result(claim_draw=True)
    if result == "*":
        return 0.5, board.ply()
    score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    return (score if engine_white else 1.0 - score), board.ply()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default=SF_DEFAULT)
    ap.add_argument("--games", type=int, default=16, help="games per prob")
    ap.add_argument("--probs", type=float, nargs="+",
                    default=[0.0, 0.2, 0.35, 0.5])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    done = set()
    if os.path.exists(CSV):
        old = pd.read_csv(CSV)
        done = {(r.blend_prob, r.game_idx) for r in old.itertuples()}
        print(f"resuming: {len(done)} games already recorded")

    sf = chess.engine.SimpleEngine.popen_uci(args.sf)
    sf.configure({"Threads": 1, "Hash": 64, "Skill Level": 0})
    maia = make_maia()
    try:
        for prob in args.probs:
            for g in range(args.games):
                if (prob, g) in done:
                    continue
                rng = random.Random(hash((SEED, prob, g)) & 0xFFFFFFFF)
                score, plies = play_game(sf, maia, prob, engine_white=(g % 2 == 0),
                                         rng=rng)
                pd.DataFrame([{"blend_prob": prob, "game_idx": g,
                               "engine_score": score, "plies": plies}]).to_csv(
                    CSV, mode="a", header=not os.path.exists(CSV), index=False)
                print(f"blend={prob} game {g}: score {score} ({plies} plies)")
    finally:
        sf.quit()
        try:
            maia._engine.quit()
        except Exception:
            pass

    df = pd.read_csv(CSV)
    summ = df.groupby("blend_prob").engine_score.agg(["count", "mean"]).round(3)
    print("\n== blend calibration ==\n", summ.to_string())
    print("\nA calibrated 600 baseline scores ~0.50 against maia3-600. "
          "Interpolate between the two probs bracketing 0.5.")
    with open(os.path.join(OUT, "blend_calibration.md"), "w") as f:
        f.write("# Study E - 600-Elo blend baseline calibration\n\n")
        f.write(summ.to_string() + "\n\nTarget: engine_score mean ~ 0.50 -> "
                "that BLEND_RANDOM_PROB is the calibrated 600 baseline.\n")


if __name__ == "__main__":
    main()
