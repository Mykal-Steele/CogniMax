#!/usr/bin/env python3
"""Stub test for CogniMax_Experiment.ipynb — no GPU, no network, no Stockfish.

Execs the notebook's pure-logic cells (from build_notebook.CELLS) with fake
engines, plays a few games end-to-end, and checks the dataset files and the
dashboard come out right. Output goes to ./sample_run/ so you can open
sample_run/run1/dashboard.html in a browser to preview the dashboard with
FAKE stub data.

Usage:  python test_local.py     (needs: pip install chess pandas matplotlib tqdm)
"""
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")

import chess
import chess.engine
import chess.pgn
import chess.polyglot

import build_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "sample_run")
if os.path.exists(SAMPLE):
    shutil.rmtree(SAMPLE)
os.makedirs(SAMPLE)

SRC = {name: src for kind, name, src in build_notebook.CELLS if kind == "code"}
# the build step injects the dashboard template into the cell; mirror that here
SRC["c_dashboard"] = SRC["c_dashboard"].replace(
    "__DASHBOARD_TEMPLATE__", build_notebook.DASHBOARD_TEMPLATE)

# ---------------------------------------------------------------------------
# Stub engines. Deterministic pseudo-evals derived from the position hash so
# games finish (threefold repetition gets claimed) and traps sometimes appear.
# ---------------------------------------------------------------------------

def _stub_cp(board):
    return (chess.polyglot.zobrist_hash(board) % 400) - 200


class StubScorer:
    """Mimics chess.engine.SimpleEngine.analyse for the calls the notebook makes."""

    def analyse(self, board, limit, multipv=None, root_moves=None, game=None):
        moves = sorted(root_moves or board.legal_moves, key=lambda m: m.uci())
        if not moves:  # game over; notebook never calls analyse here, but be safe
            return {"score": chess.engine.PovScore(chess.engine.Cp(0), board.turn)}
        infos = []
        for i, mv in enumerate(moves[: (multipv or 1)]):
            board.push(mv)
            cp = -_stub_cp(board) - 40 * i  # negate: child eval is from opponent's view
            board.pop()
            infos.append({
                "score": chess.engine.PovScore(chess.engine.Cp(cp), board.turn),
                "pv": [mv],
            })
        infos.sort(key=lambda d: -d["score"].relative.score())
        return infos if multipv else infos[0]

    def configure(self, options):
        pass

    def quit(self):
        pass


class StubBaseline:
    def play(self, board, limit, game=None):
        result = chess.engine.PlayResult(
            sorted(board.legal_moves, key=lambda m: m.uci())[0], None)
        return result

    def configure(self, options):
        pass

    def quit(self):
        pass


def make_stub_maia(ns):
    def maia_query(board, elo):
        ns["MAIA_CALLS"]["n"] += 1
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        # higher elo -> sharper distribution (mimics skill conditioning)
        sharp = 1.0 + elo / 1000.0
        weights = [1.0 / (i + 1) ** sharp for i in range(min(5, len(legal)))]
        total = sum(weights)
        dist = [(m, w / total) for m, w in zip(legal, weights)]
        return dist[0][0], dist

    ns["maia_query"] = maia_query
    ns["maia_policy"] = lambda board, elo: maia_query(board, elo)[1]
    ns["maia_sample"] = lambda board, elo: maia_query(board, elo)[0]


# ---------------------------------------------------------------------------
# Build the namespace and exec the logic cells in notebook order.
# ---------------------------------------------------------------------------
ns = {
    "__name__": "__main__",
    "display": print,                 # Colab builtin, not present locally
    "OUTPUT_BASE": SAMPLE,            # normally set by the Drive cell
    "STOCKFISH_PATH": "/nonexistent", # never spawned: engines are stubbed
}

failures = []


def run_cell(name):
    print(f"--- exec {name}")
    exec(compile(SRC[name], f"<cell:{name}>", "exec"), ns)


run_cell("c_output")    # logging setup: tee + session log under OUTPUT_BASE/logs
run_cell("c_config")
ns["scorer"] = StubScorer()
ns["MAIA_CALLS"] = {"n": 0}
make_stub_maia(ns)
run_cell("c_evalhelpers")
run_cell("c_sces")
run_cell("c_harness")

# Make the baseline phase use the stub engine instead of spawning Stockfish.
ns["make_baseline_engine"] = lambda elo: (StubBaseline(), None)

# ---------------------------------------------------------------------------
# 1. One SCES decision: record contract.
# ---------------------------------------------------------------------------
board = chess.Board()
engine = ns["SCESEngine"](opponent_elo=600)
move, rec = engine.choose_move(board)
assert move in board.legal_moves, "choose_move returned illegal move"
assert rec["decision"] in {"trap_played", "trap_rejected", "safe", "forced_mate", "only_move"}
assert rec["candidates"], "no candidate table in the record"
for c in rec["candidates"]:
    assert set(c) >= {"move", "san", "obj", "ev", "is_trap", "blunder_prob",
                      "pre_prune_mass", "replies"}, \
        f"candidate missing keys: {set(c)}"
    assert len(str(c["ev"]).split(".")[-1]) >= 4, \
        f"ev precision below 4 dp: {c['ev']}"
print(f"SCES decision OK: {board.san(move)} ({rec['decision']}, "
      f"{rec['maia_calls']} maia calls, {rec['time_ms']} ms)")

# LAMBDA_SCHEDULE: empty dict uses global LAMBDA; per-band entries override it.
_orig_schedule = ns["LAMBDA_SCHEDULE"]
ns["LAMBDA_SCHEDULE"] = {}
assert ns["SCESEngine"](opponent_elo=800).lam == ns["LAMBDA"], \
    "empty LAMBDA_SCHEDULE should use global LAMBDA"
ns["LAMBDA_SCHEDULE"] = {600: -8.0, 1200: 4.0}
assert ns["SCESEngine"](opponent_elo=600).lam == -8.0, \
    "LAMBDA_SCHEDULE[600] should override global LAMBDA"
assert ns["SCESEngine"](opponent_elo=1200).lam == 4.0, \
    "LAMBDA_SCHEDULE[1200] should override global LAMBDA"
assert ns["SCESEngine"](opponent_elo=800).lam == ns["LAMBDA"], \
    "LAMBDA_SCHEDULE miss should fall back to global LAMBDA"
ns["LAMBDA_SCHEDULE"] = _orig_schedule
print("LAMBDA_SCHEDULE tests OK")

# TT must actually cache: second identical call should add hits.
engine.choose_move(board)
assert engine.tt.hits > 0, "transposition table never hit on a repeated search"
print(f"TT OK: {engine.tt.hits} hits / {engine.tt.misses} misses")

# ---------------------------------------------------------------------------
# 2. Mini end-to-end run: 2 games x 2 phases x 2 bands, with resume check.
#    Lambda sweep runs concurrently in run_all(), so its cells must load first.
# ---------------------------------------------------------------------------
ns["GAMES_PER_CONDITION"] = 2
ns["ELO_BANDS"] = [600, 1900]
ns["PAIRED_N_OPENINGS"] = 1    # 1 opening x 2 sides = 2 games (matches GAMES_PER_CONDITION)
# Load paired openings before c_run so run_all() can find PAIRED_OPENINGS.
run_cell("c_paired_openings")
# Load lambda prerequisites before c_run so run_all() can find them.
run_cell("c_lambda_config")
ns["LAMBDA_BANDS"] = [600, 1900]
ns["N_OPENINGS_LAMBDA"] = 1      # 1 opening x 2 bands x 2 colors x 4 arms = 16 lambda games
run_cell("c_lambda_openings")
run_cell("c_lambda_run_fn")
run_cell("c_run")                # defines run_match + run_all; runs run_all()
done_first = ns["load_completed_ids"]()
assert len(done_first) == 8, f"expected 8 games, got {len(done_first)}"
import pandas as _pd_lam
lam_csv = ns["LAMBDA_RESULTS_CSV"]
lam_first = _pd_lam.read_csv(lam_csv)
assert len(lam_first) == 16, f"expected 16 lambda games from run_all, got {len(lam_first)}"
print(f"run_all OK (8 main + 16 lambda games, no errors)")
ns["run_match"]()            # second invocation must skip everything
assert len(ns["load_completed_ids"]()) == 8, "resume re-played finished games"
ns["run_all"]()              # re-run must skip all lambda games too
assert len(_pd_lam.read_csv(lam_csv)) == 16, "lambda resume re-played games"
print("run_match/run_all resume OK (no duplicates)")

# ---------------------------------------------------------------------------
# 3. Dataset files sane.
# ---------------------------------------------------------------------------
import pandas as pd

results = pd.read_csv(ns["RESULTS_CSV"])
moves = pd.read_csv(ns["MOVES_CSV"])
assert len(results) == 8
assert set(results["phase"]) == {"baseline", "cognimax"}
assert (results["num_plies"] == moves.groupby("game_id").size().reindex(results["game_id"]).values).all(), \
    "moves.csv ply counts disagree with results.csv"
assert set(moves["decision"]).issubset(
    {"trap_played", "trap_rejected", "safe", "forced_mate", "only_move", "opponent", "baseline"})
cm = moves[moves["player"] == "cognimax"]
assert cm["ev_chosen"].notna().any(), "no EVs logged for cognimax moves"
print(f"dataset OK: {len(results)} games, {len(moves)} move rows, "
      f"decisions: {dict(cm['decision'].value_counts())}")

# PGN parses back and carries annotations.
pgn_path = os.path.join(ns["GAMES_DIR"], "cognimax_elo600.pgn")
with open(pgn_path) as f:
    game = chess.pgn.read_game(f)
assert game is not None and game.headers["Phase"] == "cognimax"
import re as _re
assert _re.match(r"cognimax_e600_g\d{3}$", game.headers.get("GameId", "")), \
    f"unexpected GameId: {game.headers.get('GameId')}"
assert any("%eval" in node.comment for node in game.mainline()), "PGN lacks eval annotations"
print("PGN OK:", game.headers["White"], "vs", game.headers["Black"], game.headers["Result"])

# ---------------------------------------------------------------------------
# 3b. Integrity machinery: corrupt data is rejected before it is saved,
#     and artifacts of interrupted saves are quarantined at load time.
# ---------------------------------------------------------------------------
import csv

# validate_game_record must refuse an inconsistent record
row99, moves99, board99 = ns["play_game"]("cognimax", 600, 99)
try:
    ns["validate_game_record"](row99, moves99[:-1], board99)   # truncated
    raise SystemExit("FAIL: validate_game_record accepted a truncated record")
except ValueError:
    pass
ns["validate_game_record"](row99, moves99, board99)            # intact passes
print("validate_game_record OK (rejects truncated, accepts intact)")

# trap science fields: every trap decision must carry a plan, every cognimax
# decision a chosen blunder probability
assert {"trap_plan", "chosen_blunder_prob"} <= set(moves.columns)
traps = moves[moves["decision"].isin(["trap_played", "trap_rejected"])]
assert len(traps) and traps["trap_plan"].fillna("").str.len().gt(0).any(), \
    "no trap plans recorded"
cm_rows = moves[moves["player"] == "cognimax"]
assert cm_rows["chosen_blunder_prob"].notna().any(), "chosen_blunder_prob never set"
print(f"trap plans OK (e.g. {traps[traps['trap_plan'].fillna('') != ''].iloc[0]['trap_plan']!r})")

# simulate an interrupted save: an uncommitted (orphan) move row + duplicates
n_moves_clean = len(moves)
with open(ns["MOVES_CSV"]) as f:
    mrows = list(csv.DictReader(f))
orphan = dict(mrows[0], game_id="cognimax_e600_g099")  # never committed
ns["append_csv"](ns["MOVES_CSV"], ns["MOVES_FIELDS"], [orphan, dict(mrows[0])])
with open(ns["RESULTS_CSV"]) as f:
    rrows = list(csv.DictReader(f))
ns["append_csv"](ns["RESULTS_CSV"], ns["RESULTS_FIELDS"], [dict(rrows[0])])

# the config-change guard must refuse to resume with different settings
import json

cfg_path = os.path.join(ns["RUN_DIR"], "config.json")
with open(cfg_path) as f:
    cfg_orig = f.read()
cfg = json.loads(cfg_orig)
cfg["prob_threshold"] = 0.5
with open(cfg_path, "w") as f:
    json.dump(cfg, f)
try:
    run_cell("c_config")
    raise SystemExit("FAIL: config-change guard did not fire")
except RuntimeError:
    print("config-change guard OK")
with open(cfg_path, "w") as f:
    f.write(cfg_orig)
run_cell("c_config")   # restore a consistent namespace for the analysis cells

# ---------------------------------------------------------------------------
# 3c. Session logging: the log file exists and captured both streams.
# ---------------------------------------------------------------------------
import glob

logs = glob.glob(os.path.join(SAMPLE, "logs", "session_*.log"))
assert logs, "no session log file was created"
log_text = open(logs[0], encoding="utf-8").read()
assert "STDOUT" in log_text, "stdout prints were not teed into the session log"
assert "cognimax: run=" in log_text, "config echo missing from the session log"
assert "session start" in log_text, "environment snapshot missing from the session log"
print(f"session log OK ({logs[0]}, {len(log_text.splitlines())} lines)")

# ---------------------------------------------------------------------------
# 4. Analysis + dashboard cells run end-to-end (on the polluted CSVs - the
#    loader must quarantine the junk injected above).
# ---------------------------------------------------------------------------
run_cell("c_tables")
assert len(ns["results_df"]) == 8, "loader did not dedupe results.csv"
assert len(ns["moves_df"]) == n_moves_clean, "loader did not quarantine orphan/duplicate move rows"
assert {"win_lo95", "win_hi95"} <= set(ns["stats"].columns), "Wilson CI columns missing"
assert {"p_value", "cliffs_delta"} <= set(ns["speed_tests"].columns), \
    "H1 significance test columns missing"
assert {"success_strict_rate", "success_any_rate"} <= set(ns["trap_stats"].columns), \
    "strict/any trap success columns missing"
assert {"phase", "errors_per100"} <= set(ns["pressure_stats"].columns), \
    "induced-pressure stats missing"
assert ((ns["stats"]["win_lo95"] <= ns["stats"]["win_rate"]) &
        (ns["stats"]["win_rate"] <= ns["stats"]["win_hi95"])).all(), "CI must contain the rate"
for k, n in [(0, 10), (10, 10), (5, 10)]:   # boundary cases that broke plotting
    lo, hi = ns["wilson95"](k, n)
    assert lo <= k / n <= hi, f"wilson95({k},{n}) excludes p"
print("load_clean_dataset OK (dedup + orphan quarantine + Wilson CI)")
run_cell("c_curve")
run_cell("c_summary")

# ---------------------------------------------------------------------------
# 4b. Lambda sweep: verify data from run_all() + run analysis cell.
#     c_lambda_config / c_lambda_openings / c_lambda_run_fn were already loaded
#     before c_run above; run_all() populated the lambda CSV.
# ---------------------------------------------------------------------------
for b in ns["LAMBDA_BANDS"]:
    assert len(ns["LAMBDA_OPENINGS"][b]) == 1, "opening suite size mismatch"
lam_results = pd.read_csv(ns["LAMBDA_RESULTS_CSV"])
assert len(lam_results) == 16, f"expected 16 lambda-sweep games, got {len(lam_results)}"
assert set(lam_results["arm"]) == {"control", "cognimax_l-16", "cognimax_l+0", "cognimax_l+16"}
print("lambda sweep CSV OK (16 games, correct arms)")
run_cell("c_lambda_analysis")
assert os.path.exists(os.path.join(ns["LAMBDA_DIR"], "lambda_sweep_shape.png"))
lam_summary = json.load(open(os.path.join(ns["LAMBDA_DIR"], "lambda_sweep_summary.json")))
assert {"win_rate", "eval_slope30", "paired_vs_control", "advantage_curve_trend"} <= set(lam_summary)
print("lambda sweep analysis OK")

# ---------------------------------------------------------------------------
# 4c. ARM_CONFIG + predictor/tiebreak parameters
# ---------------------------------------------------------------------------
sces_uniform = ns["SCESEngine"](opponent_elo=800, predictor="uniform")
assert sces_uniform.predictor == "uniform"
assert sces_uniform.prob_threshold == 0.0, "uniform predictor must set prob_threshold=0"

sces_no_tb = ns["SCESEngine"](opponent_elo=800, tiebreak=False)
assert sces_no_tb.tiebreak == False

assert ns["ARM_LAMBDAS"]["control"] is None
assert ns["ARM_LAMBDAS"]["cognimax_l+0"] == 0.0
assert "control" in ns["ARM_CONFIG"]
assert ns["ARM_CONFIG"]["cognimax_l-16"]["lam"] == -16.0
print("ARM_CONFIG + predictor/tiebreak tests OK")

run_cell("c_dashboard")

dash = os.path.join(ns["RUN_DIR"], "dashboard.html")
html = open(dash, encoding="utf-8").read()
assert "__RUN_ID__" not in html, "RUN_ID token not replaced"
assert "/*__DATA_JSON__*/ null" not in html, "data not embedded"
assert '"results"' in html and '"fens"' in html
assert "trapSuccessChart" in html and "evalbar" in html and "gamebanner" in html, \
    "dashboard missing new UI components"
assert '"plan"' in html, "trap plans not embedded in dashboard data"
summary = json.load(open(os.path.join(ns["RUN_DIR"], "summary.json")))
assert {"versions", "speed_tests", "trend_tests", "trap_stats", "pressure_stats"} <= set(summary), \
    "summary.json missing publication metadata sections"
assert summary["versions"]["python_chess"] == chess.__version__
assert os.path.exists(os.path.join(ns["RUN_DIR"], "advantage_curve.png"))
print(f"dashboard OK ({os.path.getsize(dash) / 1e3:.0f} kB)")

# ---------------------------------------------------------------------------
# 5. Sweep notebook: config, override machinery, run loop, analysis.
# ---------------------------------------------------------------------------
import build_sweep_notebook

SRC_SW = {name: src for kind, name, src in build_sweep_notebook.CELLS if kind == "code"}

run_sw = lambda name: exec(compile(SRC_SW[name], f"<sweep:{name}>", "exec"), ns)
print("--- exec c_sweep_config")
exec(compile(SRC_SW["c_sweep_config"], "<sweep:c_sweep_config>", "exec"), ns)
# trim the study for the stub test: 1 game per arm, arms covering all three
# override paths (constructor param, module-global patch, multi-override)
ns["ARMS"] = [
    {"arm": "baseline", "overrides": None, "elo": 800, "games": 1},
    {"arm": "cognimax", "overrides": {}, "elo": 800, "games": 1},
    {"arm": "candidate", "overrides": {"PROB_THRESHOLD": 0.05,
                                       "MAX_SACRIFICE": 0.3}, "elo": 800, "games": 1},
    {"arm": "cm_K_PROVOCATIVE_2", "overrides": {"K_PROVOCATIVE": 2},
     "elo": 800, "games": 1},
    {"arm": "baseline", "overrides": None, "elo": 600, "games": 1},
    {"arm": "candidate", "overrides": {"PROB_THRESHOLD": 0.05,
                                       "MAX_SACRIFICE": 0.3}, "elo": 600, "games": 1},
]
ns["SWEPT_PARAMS"] = ["K_PROVOCATIVE"]
ns["CANDIDATE_CONFIG"] = {"PROB_THRESHOLD": 0.05, "MAX_SACRIFICE": 0.3}
# rebind harness paths to the sweep RUN_DIR, then restore the stub baseline
run_cell("c_harness")
ns["make_baseline_engine"] = lambda elo: (StubBaseline(), None)
print("--- exec c_sweep_run")
run_sw("c_sweep_run")
sweep_results = pd.read_csv(ns["RESULTS_CSV"])
assert len(sweep_results) == 6, f"expected 6 sweep games, got {len(sweep_results)}"
assert set(sweep_results["phase"]) == {"baseline", "cognimax", "candidate",
                                       "cm_K_PROVOCATIVE_2"}
assert set(sweep_results["opponent_elo"]) == {600, 800}
assert ns["MAX_SACRIFICE"] == 0.15, "module-global patch was not restored"
print("--- exec c_sweep_analysis")
run_sw("c_sweep_analysis")
assert os.path.exists(os.path.join(ns["RUN_DIR"], "sweep_summary.csv"))
assert os.path.exists(os.path.join(ns["RUN_DIR"], "sweep_results.png"))
assert os.path.exists(os.path.join(ns["RUN_DIR"], "sweep_shape.png"))
assert {"p_vs_default", "p_holm", "sec_per_move", "traps_per100",
        "induced_err_per100"} <= set(ns["summary"].columns)
print("sweep OK (override machinery, shape arms, analysis artifacts)")

# resume check: a second invocation must skip everything
run_sw("c_sweep_run")
assert len(pd.read_csv(ns["RESULTS_CSV"])) == 6, "sweep resume re-played games"
print("sweep resume OK")

print("\nALL STUB TESTS PASSED.")
print(f"Preview the dashboard (fake data): file://{dash}")
