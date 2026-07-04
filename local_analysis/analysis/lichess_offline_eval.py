#!/usr/bin/env python3
"""X7 – offline evaluation against Lichess positions using logistic regression.

For each Elo band, find positions from real rated games where:
  1. Player Elo is within ±50 of the band center
  2. Position is between moves 12 and 35
  3. |Stockfish eval| < 0.30 pawns (balanced)
  4. SCES disagrees with Stockfish top move
  5. Rated game with ≥ 30 moves total

Compare: after SCES-endorsed move vs Stockfish top move, does the opponent
make an error (Δeval ≥ 0.15 within 5 moves)?

Primary test: logistic regression
  DV: opponent_error
  IV: endorser (1=SCES, 0=Stockfish), plus covariates opponent_elo, game_phase

NOTE: This script runs in SIMULATION mode by default — it does not download
any Lichess data. Set DOWNLOAD_DATA=True and provide a Lichess game database
URL to run with real positions. In simulation mode it generates synthetic
positions matching the expected statistical properties of the real analysis.

Outputs:
  out/lichess_offline_eval.md     report (real or simulation)
"""
import os
import json
import numpy as np
import pandas as pd
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
os.makedirs(OUT, exist_ok=True)

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------
ELO_BANDS = [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
ELO_TOLERANCE = 50
TARGET_PER_BAND = 500
MOVE_MIN, MOVE_MAX = 12, 35
EVAL_THRESHOLD = 0.30  # balanced position
ERROR_DELTA = 0.15     # opponent error threshold (pawns)
ERROR_WINDOW = 5       # moves within which to detect error
DOWNLOAD_DATA = False  # set True and fill LICHESS_URL to run for real

LICHESS_URL = (
    # Replace with actual month URL from database.lichess.org/standard/
    "https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.bz2"
)

# -----------------------------------------------------------------------
# Simulation mode (run without live Lichess data)
# -----------------------------------------------------------------------
def simulate_positions(rng):
    """Generate synthetic positions for design validation."""
    rows = []
    for band in ELO_BANDS:
        n = TARGET_PER_BAND
        # Simulate: SCES-endorsed moves cause slightly more opponent errors
        # Null hypothesis: same error rate. Let's assume a small positive effect.
        base_error_rate = 0.18 + (2000 - band) * 0.00005
        sces_effect = 0.04  # SCES endorsement raises error rate by ~4pp
        for i in range(n):
            endorser = rng.integers(0, 2)  # 0=Stockfish, 1=SCES
            error_prob = base_error_rate + (sces_effect if endorser else 0)
            opponent_error = int(rng.random() < error_prob)
            move_num = rng.integers(MOVE_MIN, MOVE_MAX + 1)
            game_phase = "opening" if move_num < 15 else ("midgame" if move_num < 25 else "endgame")
            time_remaining = rng.integers(10, 180)
            rows.append({
                "band": band,
                "endorser": endorser,
                "opponent_error": opponent_error,
                "move_num": move_num,
                "game_phase": game_phase,
                "time_remaining": int(time_remaining),
            })
    return pd.DataFrame(rows)

# -----------------------------------------------------------------------
# Real data extraction (requires DOWNLOAD_DATA=True)
# -----------------------------------------------------------------------
def extract_real_positions():
    """Stream Lichess PGN, extract positions meeting all filters.

    Requires: python-chess, stockfish at STOCKFISH_PATH, and the
    SCES engine initialized with build_notebook.py namespace.
    This is a scaffold — fill in the SCES call and Stockfish eval call
    to match the actual experiment harness.
    """
    import urllib.request
    import bz2
    import chess
    import chess.pgn
    import chess.engine
    import io

    # These imports assume build_notebook.py is on sys.path
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    positions = {band: [] for band in ELO_BANDS}
    sf_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "local_analysis",
        "stockfish", "stockfish-ubuntu-x86-64-avx2")

    try:
        scorer = chess.engine.SimpleEngine.popen_uci(sf_path, timeout=30)
    except Exception as e:
        print(f"Could not start Stockfish: {e}")
        return None

    try:
        buf = b""
        decompressor = bz2.BZ2Decompressor()
        with urllib.request.urlopen(LICHESS_URL, timeout=60) as resp:
            while any(len(v) < TARGET_PER_BAND for v in positions.values()):
                chunk = resp.read(131072)
                if not chunk:
                    break
                buf += decompressor.decompress(chunk)
                # Split on double newline (game separator)
                text = buf.decode("utf-8", errors="ignore")
                games_raw = text.split("\n\n\n")
                buf = games_raw[-1].encode("utf-8")
                for game_text in games_raw[:-1]:
                    try:
                        game = chess.pgn.read_game(io.StringIO(game_text))
                    except Exception:
                        continue
                    if game is None:
                        continue
                    welo_str = game.headers.get("WhiteElo", "?")
                    belo_str = game.headers.get("BlackElo", "?")
                    if "?" in (welo_str, belo_str):
                        continue
                    try:
                        welo, belo = int(welo_str), int(belo_str)
                    except ValueError:
                        continue
                    total_moves = sum(1 for _ in game.mainline_moves())
                    if total_moves < 30:
                        continue
                    board = game.board()
                    evals = []
                    for node in game.mainline():
                        evals.append(node.eval())
                    board2 = game.board()
                    mv_list = list(game.mainline_moves())
                    for idx, move in enumerate(mv_list):
                        half_move = idx + 1
                        if half_move < MOVE_MIN * 2 or half_move > MOVE_MAX * 2:
                            board2.push(move)
                            continue
                        player_elo = welo if board2.turn else belo
                        matched_band = next(
                            (b for b in ELO_BANDS
                             if abs(player_elo - b) <= ELO_TOLERANCE
                             and len(positions[b]) < TARGET_PER_BAND), None)
                        if matched_band is None:
                            board2.push(move)
                            continue
                        ev = evals[idx]
                        if ev is None:
                            board2.push(move)
                            continue
                        cp = ev.pov(board2.turn).score(mate_score=1000)
                        if cp is None or abs(cp) > EVAL_THRESHOLD * 100:
                            board2.push(move)
                            continue
                        # Get Stockfish top move
                        sf_result = scorer.analyse(
                            board2, chess.engine.Limit(nodes=10000))
                        sf_move = sf_result["pv"][0] if sf_result.get("pv") else move
                        board2.push(move)
                        # (SCES call would go here — scaffold only)
                        # positions[matched_band].append({...})
    finally:
        scorer.quit()
    return {b: pd.DataFrame(v) for b, v in positions.items()}


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
rng = np.random.default_rng(42)

if DOWNLOAD_DATA:
    print("Extracting real Lichess positions (this will take several minutes)...")
    positions = extract_real_positions()
    if positions is None:
        print("Extraction failed — falling back to simulation mode.")
        DOWNLOAD_DATA = False

if not DOWNLOAD_DATA:
    print("Running in SIMULATION mode (synthetic data for design validation).")
    df = simulate_positions(rng)
    sim_note = (
        "> **Simulation mode**: results below use synthetic data with a planted "
        "4pp SCES effect. Run with `DOWNLOAD_DATA=True` and a valid Lichess URL "
        "for real analysis.\n"
    )
else:
    sim_note = ""
    dfs = []
    for band, df_band in positions.items():
        df_band["band"] = band
        dfs.append(df_band)
    df = pd.concat(dfs, ignore_index=True)

# -----------------------------------------------------------------------
# Logistic regression
# -----------------------------------------------------------------------
try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

band_rows = []
for band in ELO_BANDS:
    sub = df[df.band == band]
    n = len(sub)
    n_sces = (sub.endorser == 1).sum()
    n_sf = (sub.endorser == 0).sum()
    err_sces = sub[sub.endorser == 1].opponent_error.mean() if n_sces > 0 else np.nan
    err_sf = sub[sub.endorser == 0].opponent_error.mean() if n_sf > 0 else np.nan
    band_rows.append({
        "band": band, "n": n, "n_sces": int(n_sces), "n_sf": int(n_sf),
        "error_rate_sces": round(err_sces, 3) if not np.isnan(err_sces) else np.nan,
        "error_rate_sf": round(err_sf, 3) if not np.isnan(err_sf) else np.nan,
        "underpowered": n < 100,
    })

band_df = pd.DataFrame(band_rows)

if HAS_SM:
    df["opponent_elo_z"] = (df["band"] - df["band"].mean()) / df["band"].std()
    df["time_z"] = (df["time_remaining"] - df["time_remaining"].mean()) / df["time_remaining"].std()
    formula = "opponent_error ~ endorser + opponent_elo_z + time_z + C(game_phase)"
    try:
        model = smf.logit(formula, data=df).fit(disp=False)
        coef = model.params["endorser"]
        pval = model.pvalues["endorser"]
        ci_lo, ci_hi = model.conf_int().loc["endorser"]
        odds_ratio = np.exp(coef)
        logit_section = "\n".join([
            "## Logistic regression",
            "",
            f"Formula: `{formula}`",
            "",
            f"| Predictor | Coef | OR | 95% CI | p |",
            f"|---|---|---|---|---|",
            f"| endorser (SCES vs SF) | {coef:.3f} | {odds_ratio:.3f} | "
            f"[{np.exp(ci_lo):.3f}, {np.exp(ci_hi):.3f}] | {pval:.4f} |",
            "",
            ("SCES endorsement is associated with significantly more opponent errors "
             f"(OR = {odds_ratio:.3f}, p = {pval:.4f}).")
            if pval < 0.05 else
            (f"SCES endorsement effect not significant (OR = {odds_ratio:.3f}, p = {pval:.4f}) "
             "in this simulation."),
        ])
    except Exception as e:
        logit_section = f"_Logistic regression failed: {e}_"
else:
    logit_section = "_statsmodels not installed; run `pip install statsmodels` and re-run._"

# -----------------------------------------------------------------------
# Report
# -----------------------------------------------------------------------
underpowered_note = ""
up = band_df[band_df.underpowered].band.tolist()
if up:
    underpowered_note = (
        f"\n> **Power warning**: bands {up} have n < 100 positions. "
        "Estimates at these bands are unreliable.\n"
    )

report_lines = [
    "# Lichess Offline Evaluation – X7",
    "",
    sim_note,
    "Tests whether SCES-endorsed moves lead to more opponent errors than",
    "Stockfish top moves, using real (or simulated) positions from rated games.",
    "",
    "**Filters**: move 12–35, |eval| < 0.30, rated game ≥ 30 moves, SCES ≠ Stockfish",
    "**Endpoint**: opponent makes an error (Δeval ≥ 0.15) within 5 moves",
    "",
    "## Per-band raw error rates",
    "",
    band_df.to_markdown(index=False),
    underpowered_note,
    "",
    logit_section,
    "",
    "## Notes",
    "",
    "- Primary test is logistic regression with Elo and time covariates.",
    "- Fisher's exact test per band is a secondary check (not shown — high false positive risk).",
    "- Apply Holm correction across the 8 per-band comparisons for confirmatory claims.",
]

with open(os.path.join(OUT, "lichess_offline_eval.md"), "w") as f:
    f.write("\n".join(report_lines) + "\n")

mode = "SIMULATION" if not DOWNLOAD_DATA else "REAL DATA"
print(f"lichess_offline_eval [{mode}]: {len(df)} positions across {len(ELO_BANDS)} bands")
print(band_df[["band", "n", "error_rate_sces", "error_rate_sf"]].to_string(index=False))
print(f"Written: {OUT}/lichess_offline_eval.md")
