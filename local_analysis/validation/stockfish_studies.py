#!/usr/bin/env python3
"""Studies C & D - Stockfish-only, no GPU / no maia needed.

C. Leaf-eval fidelity: how much do SCES leaf evaluations move when the node
   budget changes? Sweep2 tests LEAF_NODES 20k/10k/6k through full games
   (noisy); here every budget is measured on the same positions against a
   200k-node reference, which answers "how low can LEAF_NODES go before the
   EVs the search maximizes stop being trustworthy" directly.

D. Candidate-pool coverage: SCES can only play moves from the depth-8
   multipv-12 list (top-4 objective + 4 provocative after the MAX_SACRIFICE
   filter). How often does that pool miss the move a deeper search (depth 18)
   prefers, and does the depth-8 ordering agree with deep ordering?

Positions are sampled from run2 PGNs (plies 8-60, deduplicated by FEN,
stratified across game phase). Conversions replicate the engine exactly:
score.pov(mover).wdl(model="sf", ply=board.ply()).expectation().

Usage:
    .venv/bin/python local_analysis/stockfish_studies.py \
        [--sf PATH] [--positions 240] [--workers 14]
"""
import argparse
import glob
import io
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

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
OUT = os.path.join(HERE, "..", "out")

# engine constants mirrored from build_notebook.py (run3 design)
ROOT_MULTIPV = 12
CANDIDATE_DEPTH = 8
MAX_SACRIFICE = 0.15
BUDGETS = [2_000, 6_000, 10_000, 20_000]
REF_NODES = 200_000
DEEP_DEPTH = 18

SF_DEFAULT = os.path.join(HERE, "..", "stockfish", "stockfish-ubuntu-x86-64-avx2")


def exp_of(info, pov, board):
    return info["score"].pov(pov).wdl(model="sf", ply=board.ply()).expectation()


def sample_positions(n, seed=42):
    """(fen, band, phase, ply) from run2 PGNs, deduped, ply 8-60."""
    seen, pool = set(), []
    for path in sorted(glob.glob(os.path.join(RUN, "games", "*.pgn"))):
        name = os.path.basename(path)            # e.g. cognimax_elo1400.pgn
        phase, elo = name.replace(".pgn", "").split("_elo")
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


def analyze_position(args):
    fen, band, phase, ply, sf_path = args
    board = chess.Board(fen)
    mover = board.turn
    eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    eng.configure({"Threads": 1, "Hash": 128})
    try:
        # ---- candidate generation, exactly like the engine -----------------
        infos = eng.analyse(board, chess.engine.Limit(depth=CANDIDATE_DEPTH),
                            multipv=ROOT_MULTIPV)
        cands = [(i["pv"][0], exp_of(i, mover, board)) for i in infos if "pv" in i]
        if len(cands) < 2:
            return None
        best8 = max(e for _, e in cands)
        pool_moves = [(m, e) for m, e in cands if e >= best8 - MAX_SACRIFICE]

        # ---- C: child evals at each budget vs reference ---------------------
        evals = {}  # move -> {budget: exp}
        for m, _ in pool_moves:
            child = board.copy()
            child.push(m)
            evals[m] = {}
            if child.is_game_over(claim_draw=True):
                r = child.result(claim_draw=True)
                v = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
                if mover == chess.BLACK:
                    v = 1.0 - v
                for b in BUDGETS + [REF_NODES]:
                    evals[m][b] = v
                continue
            for b in BUDGETS + [REF_NODES]:
                inf = eng.analyse(child, chess.engine.Limit(nodes=b))
                evals[m][b] = exp_of(inf, mover, child)

        moves = list(evals)
        ref = np.array([evals[m][REF_NODES] for m in moves])
        crows = []
        for b in BUDGETS:
            cur = np.array([evals[m][b] for m in moves])
            tau = stats.kendalltau(cur, ref).statistic if len(moves) > 2 else np.nan
            crows.append({
                "fen": fen, "band": band, "phase": phase, "ply": ply,
                "budget": b, "n_pool": len(moves),
                "mae": float(np.mean(np.abs(cur - ref))),
                "max_err": float(np.max(np.abs(cur - ref))),
                "kendall_tau": tau,
                "top1_match": bool(moves[int(np.argmax(cur))] ==
                                   moves[int(np.argmax(ref))]),
                "top1_regret": float(ref.max() - ref[int(np.argmax(cur))]),
            })

        # ---- D: deep-search agreement ---------------------------------------
        deep = eng.analyse(board, chess.engine.Limit(depth=DEEP_DEPTH))
        deep_best = deep["pv"][0]
        cand_moves = [m for m, _ in cands]
        in_12 = deep_best in cand_moves
        rank12 = cand_moves.index(deep_best) + 1 if in_12 else None
        top4 = [m for m, _ in sorted(cands, key=lambda t: -t[1])[:4]]
        drow = {
            "fen": fen, "band": band, "phase": phase, "ply": ply,
            "deep_best": deep_best.uci(),
            "in_multipv12": in_12, "rank_in_12": rank12,
            "in_pool_after_filter": deep_best in [m for m, _ in pool_moves],
            "in_top4_obj": deep_best in top4,
            "depth8_top1_match": deep_best == max(cands, key=lambda t: t[1])[0],
        }
        return crows, drow
    finally:
        eng.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default=SF_DEFAULT)
    ap.add_argument("--positions", type=int, default=240)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    args = ap.parse_args()
    if not os.path.exists(args.sf):
        raise SystemExit(
            f"Stockfish not found at {args.sf}.\nFetch it with:\n"
            "  curl -sL -o local_analysis/sf.tar https://github.com/official-stockfish/"
            "Stockfish/releases/latest/download/stockfish-ubuntu-x86-64-avx2.tar\n"
            "  tar -xf local_analysis/sf.tar -C local_analysis/")
    os.makedirs(OUT, exist_ok=True)

    positions = sample_positions(args.positions, seed=args.seed)
    print(f"{len(positions)} unique positions sampled from run2 PGNs")
    work = [(f, b, p, q, args.sf) for f, b, p, q in positions]
    crows, drows = [], []
    with Pool(args.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(analyze_position, work)):
            if out:
                crows.extend(out[0])
                drows.append(out[1])
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(work)} positions done")

    cdf = pd.DataFrame(crows)
    ddf = pd.DataFrame(drows)
    cdf.to_csv(os.path.join(OUT, f"leaf_fidelity{args.tag}.csv"), index=False)
    ddf.to_csv(os.path.join(OUT, f"pool_coverage{args.tag}.csv"), index=False)

    csum = cdf.groupby("budget").agg(
        mae=("mae", "mean"), max_err=("max_err", "mean"),
        kendall_tau=("kendall_tau", "mean"),
        top1_match=("top1_match", "mean"),
        top1_regret_mean=("top1_regret", "mean"),
        top1_regret_p90=("top1_regret", lambda s: s.quantile(0.9)),
    ).round(4)

    dsum = pd.Series({
        "positions": len(ddf),
        "deep_best_in_multipv12": ddf.in_multipv12.mean(),
        "deep_best_in_filtered_pool": ddf.in_pool_after_filter.mean(),
        "deep_best_in_top4_obj": ddf.in_top4_obj.mean(),
        "depth8_top1_agrees_with_deep": ddf.depth8_top1_match.mean(),
        "mean_rank_when_present": ddf.rank_in_12.dropna().mean(),
    }).round(4)

    with open(os.path.join(OUT, f"stockfish_studies{args.tag}.md"), "w") as f:
        f.write("# Studies C & D - leaf-eval fidelity and candidate-pool "
                "coverage\n\n")
        f.write(f"{len(ddf)} positions from run2 PGNs; pool = depth-"
                f"{CANDIDATE_DEPTH} multipv-{ROOT_MULTIPV} filtered at "
                f"MAX_SACRIFICE={MAX_SACRIFICE}; reference = {REF_NODES:,} "
                f"nodes; deep search = depth {DEEP_DEPTH}.\n\n")
        f.write("## C. Leaf eval vs node budget (reference 200k nodes)\n\n")
        f.write(csum.to_string() + "\n\n")
        f.write("- top1_regret: win-expectation lost if the search picked the "
                "budget-best child instead of the reference-best child.\n\n")
        f.write("## D. Candidate-pool coverage vs depth-18 search\n\n")
        f.write(dsum.to_string() + "\n")

    print("\n== C. leaf fidelity ==\n", csum.to_string())
    print("\n== D. pool coverage ==\n", dsum.to_string())
    print("\nWrote", OUT)


if __name__ == "__main__":
    main()
