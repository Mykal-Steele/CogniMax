#!/usr/bin/env python3
"""Generates CogniMax_Experiment.ipynb.

This file is the canonical source of the notebook. Edit the cell strings here,
then run `python build_notebook.py` to regenerate the ipynb. The dashboard
template is read from dashboard_template.html and embedded into the dashboard
cell at build time. Run `python test_local.py` afterwards to sanity-check the
pure-Python logic with stub engines.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "dashboard_template.html"), encoding="utf-8") as f:
    DASHBOARD_TEMPLATE = f.read()

assert '"""' not in DASHBOARD_TEMPLATE, "template may not contain triple double-quotes"

# --------------------------------------------------------------------------
# Cells. Each entry: (kind, name, source). `name` is used by test_local.py to
# exec individual code cells with stub engines.
# --------------------------------------------------------------------------
CELLS = []


def md(name, src):
    CELLS.append(("markdown", name, src))


def code(name, src):
    CELLS.append(("code", name, src))


# ===========================================================================
md("s00_intro", """\
# CogniMax — Skill-Conditioned Exploitative Search (SCES)

**Run this notebook in Google Colab with a GPU runtime** (`Runtime → Change runtime type → T4 GPU`), then `Runtime → Run all`. Safe to re-run: finished games are never replayed (how resume works is explained in section 04).

## The idea in one paragraph

Normal chess engines assume the opponent always finds the best reply, so they never set traps — a trap is pointless against perfect defense. CogniMax drops that assumption. For every candidate move it asks **maia3** (a neural network trained on millions of human games) *"what would a player rated X actually play here?"*, asks **Stockfish** *"how good is each of those outcomes?"*, and plays the move with the highest **probability-weighted expected value against that specific skill level** — even when that move is objectively worse. That is Skill-Conditioned Exploitative Search.

## Objective

Measure how much **faster** SCES beats simulated humans (Elo **600–2000**, every 200 points) than a generic engine with the *same* search budget that simply plays the objectively best move. Both players will usually win, so the metrics that matter are **moves needed to win**, **trap usage**, and **trap success rate** — and how each decays as the opponent gets stronger (the *Exploitative Advantage Curve*).

## What a full run produces (the dataset)

| File | Contents |
|---|---|
| `results.csv` | one row per game (winner, length, traps used, …) |
| `moves.csv` | one row per half-move of every game: current eval, decision type (**trap played / trap rejected / safe / forced mate**), expected values, opponent blunder probability |
| `games/*.pgn` | every game, with trap/eval annotations in the comments |
| `config.json`, `summary.json`, `advantage_curve.png` | run settings + headline results |
| `lambda_sweep/results.csv`, `lambda_sweep/lambda_sweep_summary.json`, `lambda_sweep/lambda_sweep_shape.png`, `lambda_sweep/openings.json` | section 06's RISK_FACTOR sweep: paired-opening games, win rate/eval-slope30/trap-usage summaries with Holm-corrected paired tests, and the shared opening suite |
| `dashboard.html` | interactive dashboard: charts, **side-by-side game replay** with eval graphs and trap badges, trap explorer, and the RISK_FACTOR sweep summary |

> Background and design decisions are documented in `plan.md` in the project repo. The original brief (`inst.md`) contained a few stale/incorrect URLs and APIs — this notebook uses the verified ones.
""")

# ===========================================================================
md("s01_method", """\
## 01 — Methodology & setup

Two existing engines are connected by Python; we build no neural network ourselves.

| Component | Tool | Job | Why this tool |
|---|---|---|---|
| **Scorer** (value) | Stockfish 18, CPU | objective evaluation of any position | strongest open engine; instant centipawn/WDL scores |
| **Predictor** (policy) | maia3 (Chessformer, ICLR 2026), GPU | probability of each human reply, conditioned on Elo | only open model trained to *imitate* humans across 600–2600 Elo |
| Orchestration | `python-chess` | board state, legal moves, UCI, PGN | standard library for chess research |

Two corrections to the original brief (verified June 2026, details in `plan.md`):
1. maia3 has **no binary release** — it is installed from its git repo, and weights auto-download from HuggingFace (~21 MB).
2. maia3's UCI mode never prints move probabilities, so we call its Python internals directly (`score_moves()` returns the policy). One in-process model plays **both roles**: predictor inside the search, and the simulated human opponent (sampling from the same policy at temperature 1.0).

The next five cells: check the GPU → install packages → download Stockfish → choose the output folder → set every experiment constant in one place.
""")

code("c_gpu", """\
# Step 1 — confirm we have a GPU. maia3 works on CPU too, but ~10x slower.
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU detected. Select Runtime -> Change runtime type -> "
          "T4 GPU, then restart the runtime. maia3 runs ~10x slower on CPU.")
""")

code("c_install", """\
# Step 2 — install the two Python dependencies.
# - `chess` (python-chess): board logic + UCI communication.
# - maia3: no PyPI release exists, so we install from the official repo.
#   If upstream ever changes its internals, pin a known-good commit:
#   %pip install -q git+https://github.com/CSSLab/maia3.git@<commit-sha>
%pip install -q chess
%pip install -q git+https://github.com/CSSLab/maia3.git
""")

code("c_stockfish", """\
# Step 3 — download Stockfish 18 and verify it actually works on THIS VM.
# (The asset is a plain .tar; the old .tar.gz URL from the brief is stale.)
# The probe stress-tests the binary on the position types the experiment
# uses (multipv search, sparse endgame -> small NNUE net) and falls back to
# the conservative sse41-popcnt build if the process dies. NOTE: Stockfish
# segfaults on ILLEGAL positions (e.g. side not to move already in check),
# so every FEN that enters an engine must be board.is_valid() - the probe
# checks its own FENs and SCESEngine enforces it at the root.
import os
import chess
import chess.engine

_RELEASE = "https://github.com/official-stockfish/Stockfish/releases/latest/download"
_BUILDS = ["stockfish-ubuntu-x86-64-avx2", "stockfish-ubuntu-x86-64-sse41-popcnt"]
_PROBE_FENS = [
    chess.STARTING_FEN,                            # middlegame -> big NNUE net
    "8/5pk1/6p1/8/8/4Q1P1/5PK1/3q4 w - - 0 40",    # sparse -> small NNUE net
]
for _fen in _PROBE_FENS:
    assert chess.Board(_fen).is_valid(), f"illegal probe position: {_fen}"


def _probe(path):
    \"\"\"True if this binary survives the eval paths the experiment uses.\"\"\"
    eng = None
    try:
        eng = chess.engine.SimpleEngine.popen_uci(path)
        eng.configure({"Threads": 1, "Hash": 256})
        for fen in _PROBE_FENS:
            eng.analyse(chess.Board(fen), chess.engine.Limit(depth=12), multipv=4)
        eng.quit()
        return True
    except Exception as exc:
        print(f"{os.path.basename(path)} failed the probe: {exc!r}")
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                pass
        return False


# Builds that crashed repeatedly in an earlier run get condemned to this file
# (by ResilientEngine, step 6) and are skipped here on re-run.
_BAD_FILE = "stockfish/bad_builds.txt"
_bad = set(open(_BAD_FILE).read().split()) if os.path.exists(_BAD_FILE) else set()

STOCKFISH_PATH = None
for _build in _BUILDS:
    if _build in _bad:
        print(f"skipping {_build}: crashed repeatedly in an earlier run")
        continue
    _path = os.path.abspath(f"stockfish/{_build}")
    if not os.path.exists(_path):
        !wget -q {_RELEASE}/{_build}.tar
        !tar -xf {_build}.tar
        !chmod +x stockfish/{_build}
    if _probe(_path):
        STOCKFISH_PATH = _path
        break

assert STOCKFISH_PATH, (
    "No Stockfish build passed the probe on this VM. If every build is listed "
    "as condemned above, the VM itself is suspect: Runtime -> Disconnect and "
    "delete runtime, reconnect (new VM), delete stockfish/bad_builds.txt, rerun."
)
print("Stockfish OK:", os.path.basename(STOCKFISH_PATH))
""")

code("c_output", """\
# Step 4 — choose where results are written, and start the session log.
# Why Drive: Colab wipes local files when the runtime recycles. With Drive
# mounted, a long run can span several sessions and lose nothing.
# Set USE_DRIVE = False to skip the mount prompt (results then live only in
# this runtime under /content).
#
# Logging design: one line-buffered log file per session under
# OUTPUT_BASE/logs/. Three sources feed it:
#   1. the `logging` module (engine errors, warnings, our own log.* calls)
#   2. everything printed to stdout/stderr, teed line-by-line with timestamps
#   3. Python warnings (warnings.captureWarnings)
# Limitation: %pip / !wget shell-magic output bypasses Python's streams and
# is not captured; the verification prints that follow those commands are.
import datetime
import io
import logging
import os
import platform
import sys
import time

USE_DRIVE = True

if "OUTPUT_BASE" not in globals():    # predefined when running outside Colab
    _local_dir = os.path.join(os.getcwd(), "cognimax_run")
    if os.path.isdir(_local_dir):
        # local run: a `cognimax_run` folder next to the notebook keeps
        # everything (logs, datasets, dashboard, zip) in one place
        OUTPUT_BASE = _local_dir
    else:
        OUTPUT_BASE = "/content/cognimax_results"
        if USE_DRIVE:
            try:
                from google.colab import drive
                drive.mount("/content/drive")
                OUTPUT_BASE = "/content/drive/MyDrive/cognimax_results"
            except Exception as exc:  # not on Colab, or the mount was declined
                print("Drive not mounted - falling back to runtime storage:", exc)
os.makedirs(OUTPUT_BASE, exist_ok=True)

LOG_DIR = os.path.join(OUTPUT_BASE, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
_session = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = os.path.join(LOG_DIR, f"session_{_session}.log")
# line-buffered: a disconnect loses at most the line being written
_logfile = open(LOG_PATH, "a", buffering=1, encoding="utf-8")


def _ts():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _TeeStream(io.TextIOBase):
    \"\"\"Pass writes through to the original stream and append completed
    lines to the session log. Carriage-return segments (console progress
    bar redraws) are dropped; real lines, including tqdm.write output,
    are kept.\"\"\"

    _cognimax_tee = True   # re-run guard (the class object changes per exec)

    def __init__(self, original, tag):
        self.original = original
        self.tag = tag
        self._buf = ""

    def write(self, s):
        self.original.write(s)
        self._buf += s
        while True:
            cr = self._buf.find("\\r")
            nl = self._buf.find("\\n")
            if nl == -1 and cr == -1:
                break
            if cr != -1 and (nl == -1 or cr < nl):
                self._buf = self._buf[cr + 1:]       # progress-bar redraw
                continue
            line, self._buf = self._buf[:nl], self._buf[nl + 1:]
            if line.strip():
                _logfile.write(f"{_ts()} {self.tag} {line}\\n")
        return len(s)

    def flush(self):
        self.original.flush()


if not getattr(sys.stdout, "_cognimax_tee", False):   # safe to re-run this cell
    sys.stdout = _TeeStream(sys.stdout, "STDOUT ")
    sys.stderr = _TeeStream(sys.stderr, "STDERR ")

_fmt = logging.Formatter("%(asctime)sZ %(levelname)-7s %(name)s: %(message)s",
                         datefmt="%Y-%m-%dT%H:%M:%S")
_fmt.converter = time.gmtime
_fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
_fh.setFormatter(_fmt)
# console handler writes to the ORIGINAL stderr (not the tee), so each
# logging line lands in the file exactly once and on screen exactly once
_sh = logging.StreamHandler(sys.stderr.original)
_sh.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
_root = logging.getLogger()
_root.handlers = [_fh, _sh]
_root.setLevel(logging.INFO)
logging.captureWarnings(True)   # route Python warnings into the log file
log = logging.getLogger("cognimax")

# environment snapshot - reproducibility metadata for the session log
import chess as _chess
log.info("session start | python %s | platform %s", platform.python_version(),
         platform.platform())
try:
    import torch as _torch
    log.info("torch %s | cuda=%s | gpu=%s", _torch.__version__,
             _torch.cuda.is_available(),
             _torch.cuda.get_device_name(0) if _torch.cuda.is_available() else "none")
except ImportError:
    log.info("torch unavailable (local test environment)")
log.info("python-chess %s | stockfish=%s", _chess.__version__,
         os.path.basename(STOCKFISH_PATH))
print("Results folder:", OUTPUT_BASE)
print("Session log   :", LOG_PATH)
""")

code("c_config", """\
# Step 5 — every knob of the experiment, in one place.
# config.json + a hash of these values are saved with the data, so every row
# of the dataset is traceable to the exact settings that produced it.
import hashlib
import json
import os

import chess
import chess.engine

# ---- experiment size -------------------------------------------------------
QUICK_MODE = False           # True: quick validation pass (~1 h)
                             # False: full production run (resumable)
# ---- adaptive lambda design (Run 6) ----------------------------------------
# 50 openings × 2 sides = 100 games/band across all 8 bands (800 total).
# Primary question: does an Elo-scheduled lambda flatten the advantage curve?
# Paired protocol retained so per-opening variance is eliminated (same benefit
# as Run 5 but now across all 8 bands, giving n=100 paired at each).
PAIRED = True                # True: play same openings for both arms
PAIRED_N_OPENINGS = 5 if QUICK_MODE else 50
GAMES_PER_CONDITION = PAIRED_N_OPENINGS * 2   # 10 quick / 100 full
ELO_BANDS = [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]   # all 8 bands
PHASES = ["baseline", "cognimax"]           # phase 1 control, phase 2 SCES

# ---- SCES constants (names/values from the proposal) ------------------------
PROB_THRESHOLD = 0.05   # ignore human replies below 5% probability (pruning)
                        # - run3 candidate value (sweep2 + R7a replay both
                        # favored 0.05 over the original 0.02)
DEPTH_LIMIT = 3         # plies of explicit search: our move -> reply -> our move
TRAP_MARGIN = 0.05      # min sacrifice of win-expectation to call a move a trap
K_TOP = 4               # objectively best candidates evaluated at the root
K_PROVOCATIVE = 4       # additional provocative-but-sound candidates (the trap
                        # zone; traps are rarely among the objective top moves)
ROOT_MULTIPV = 12       # size of the Stockfish list candidates are drawn from
                        # (must be >= K_TOP + K_PROVOCATIVE)
MAX_SACRIFICE = 0.15    # risk floor: a candidate may give up at most this much
                        # win-expectation vs the best move. Defines the "trap
                        # zone" - provocative but never losing outright.
# Skill-conditioned indifference band: when expected scores are within this
# margin they are treated as statistically equal, and the engine prefers the
# move with the highest predicted error probability. The band is WIDER against
# weaker opponents - their replies are more volatile, so small EV differences
# are noise there - and narrows toward strong opponents, where precision wins.
# (Pilot run2 showed why this matters: weak opponents blunder against safe
# moves too, which inflates the safe move's EV and erases the trap premium;
# a fixed narrow band therefore rejected traps exactly where they belong.)
EV_TIEBREAK_MAX = 0.06   # band vs a 600-rated opponent - run3 candidate value
                         # (R1 decision replay + sweep2 supported widening it)
EV_TIEBREAK_MIN = 0.01   # band vs a 2000-rated opponent

# ---- RISK_FACTOR dial (entropic risk-sensitive utility) ---------------------
# RISK_FACTOR in [0, 1] maps to LAMBDA in [-LAMBDA_MAX, +LAMBDA_MAX]. LAMBDA < 0
# is risk-AVERSE (cautious: weights the opponent's likely/safe replies more),
# LAMBDA > 0 is risk-SEEKING (aggressive: weights the opponent's best-for-us
# replies - i.e. their blunders - more). LAMBDA = 0 is plain expectation: the
# default RISK_FACTOR = 0.5 reproduces today's engine bit-for-bit (verified in
# risk_factor_study.py, 3102/3102 decisions reproduced exactly). The entropic
# transform EV_lambda = logsumexp(lambda * v, b=p) / lambda is applied ONLY to
# the root candidates' immediate-reply distribution (the `collect=replies`
# call in choose_move); deeper search plies always stay risk-neutral.
RISK_FACTOR = 0.5
LAMBDA_MAX = 16.0
LAMBDA = LAMBDA_MAX * (2 * RISK_FACTOR - 1)   # = 0.0 at the default
LAMBDA_SCHEDULE = {    # per-band Elo-scheduled lambda (Run 6 primary hypothesis)
    600: -16, 800: -4, 1000: 0, 1200: 4, 1400: 8, 1600: 10, 1800: 12, 2000: 12,
}   # λ<0 = risk-averse (cautious against freely-blundering opponents at low Elo)
    # λ>0 = risk-seeking (exploit patterned mistakes at high Elo)
    # Evidence: Run 4 lambda_sweep showed λ=−16 most significant at 600; all arms beat ctrl

# ---- X0: Stockfish Skill Level opponent (Elo 1400–2000 only; SL doesn't reach <1000 Elo) --
SKILL_LEVEL_MAP = {1400: 5, 1600: 10, 1800: 15, 2000: 18}

# ---- X6: Lc0 opponent at calibrated node count per Elo band ----------------------------
# Defaults — update LCO_NODES_MAP after running calibration (50 games per node count).
# Target: Stockfish depth=8 win rate 65–80% vs Lc0 at each node count.
LCO_BINARY = "lc0"          # on PATH via AUR; default network at /usr/share/lc0/ auto-loaded
LCO_NODES_MAP = {600: 50, 1000: 100, 1600: 200, 2000: 500}


def ev_tiebreak(elo):
    \"\"\"Linear interpolation of the indifference band across the Elo range.\"\"\"
    lo, hi = ELO_BANDS[0], ELO_BANDS[-1]
    frac = min(1.0, max(0.0, (elo - lo) / max(1, hi - lo)))
    return EV_TIEBREAK_MAX + frac * (EV_TIEBREAK_MIN - EV_TIEBREAK_MAX)
K_INNER = 2             # our candidate moves deeper in the tree
MAIA_MULTIPV = 20       # replies requested from maia3 (its hard maximum)

# ---- engine budgets ---------------------------------------------------------
LEAF_NODES = 10_000       # Stockfish nodes per leaf evaluation (~8-15 ms) -
                          # run3 candidate value (study C: robust down to 6k)
CANDIDATE_DEPTH = 8       # Stockfish depth when listing candidate moves
QUICK_EVAL_NODES = 10_000 # cheap eval logged after every half-move
MAX_PLIES = 300           # hard cap; longer games are adjudicated as draws

# ---- models / reproducibility ----------------------------------------------
MAIA_MODEL = "maia3-5m"   # 21 MB; "maia3-23m"/"maia3-79m" = stronger prediction, slower
OPPONENT_MODEL = MAIA_MODEL  # "maia3-5m" normally; set "maia3-23m" for X2 cross-model test
TEMPERATURE = 1.0          # opponent sampling temperature (1.0 = human-like variety)
SEED = 42
RUN_ID = "run6"            # new RUN_ID = fresh dataset folder
                           # run1 = pilot, strength-limited baseline protocol
                           # run2 = pilot, matched control but top-4-only
                           #        candidates (insufficient trap coverage)
                           # run3 = QUICK_MODE validation pass
                           # run4 = full 100 games/condition, 8 bands, LAMBDA=0
                           # run5 = paired top-up at Elo 600 and 1000, LAMBDA=0
                           # run6 = adaptive lambda schedule, all 8 bands, 100 paired/band

# ---- the control player ------------------------------------------------------
# The control is FULL-STRENGTH Stockfish searching to the same depth CogniMax
# uses to generate its candidate moves (CANDIDATE_DEPTH). Both players see the
# position equally deeply; the ONLY difference is the selection policy:
#   control  -> plays the objectively best move (assumes perfect opponent)
#   CogniMax -> plays the highest expected-value move vs THIS opponent's Elo
# Both will likely beat maia at every band (win rate saturates near 100%), so
# the primary metric is SPEED: moves needed to win, plus trap usage/success.
CONTROL_DEPTH = CANDIDATE_DEPTH   # matched search budget, by construction


CONFIG = {
    "control": f"stockfish-full-depth{CONTROL_DEPTH}",
    "quick_mode": QUICK_MODE, "games_per_condition": GAMES_PER_CONDITION,
    "paired": PAIRED, "paired_n_openings": PAIRED_N_OPENINGS,
    "elo_bands": ELO_BANDS, "prob_threshold": PROB_THRESHOLD,
    "depth_limit": DEPTH_LIMIT, "trap_margin": TRAP_MARGIN,
    "k_top": K_TOP, "k_provocative": K_PROVOCATIVE, "root_multipv": ROOT_MULTIPV,
    "max_sacrifice": MAX_SACRIFICE,
    "ev_tiebreak_max": EV_TIEBREAK_MAX, "ev_tiebreak_min": EV_TIEBREAK_MIN,
    "k_inner": K_INNER, "maia_multipv": MAIA_MULTIPV,
    "risk_factor": RISK_FACTOR, "lambda_max": LAMBDA_MAX, "lambda": LAMBDA,
    "lambda_schedule": {str(k): v for k, v in LAMBDA_SCHEDULE.items()},
    "leaf_nodes": LEAF_NODES, "candidate_depth": CANDIDATE_DEPTH,
    "quick_eval_nodes": QUICK_EVAL_NODES, "max_plies": MAX_PLIES,
    "maia_model": MAIA_MODEL, "temperature": TEMPERATURE, "seed": SEED,
}
CONFIG_HASH = hashlib.md5(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:10]

RUN_DIR = os.path.join(OUTPUT_BASE, RUN_ID)
GAMES_DIR = os.path.join(RUN_DIR, "games")
os.makedirs(GAMES_DIR, exist_ok=True)

# Guard: resuming a RUN_ID whose games were played with DIFFERENT settings
# would silently mix incomparable games in one dataset. Sample-size knobs are
# exempt - extending a 10-game quick run to 100 games is a valid resume.
_SIZE_KNOBS = {"quick_mode", "games_per_condition"}
ALLOW_CONFIG_CHANGE = False
_cfg_path = os.path.join(RUN_DIR, "config.json")
# only enforce once games exist - an empty run dir has nothing to corrupt
if os.path.exists(_cfg_path) and os.path.exists(os.path.join(RUN_DIR, "results.csv")):
    with open(_cfg_path) as f:
        _old = json.load(f)
    _changed = [k for k in CONFIG
                if k not in _SIZE_KNOBS and _old.get(k) != CONFIG[k]]
    if _changed and not ALLOW_CONFIG_CHANGE:
        log.error("config guard: run '%s' has data with different settings "
                  "(changed: %s)", RUN_ID, ", ".join(_changed))
        raise RuntimeError(
            f"RUN_ID '{RUN_ID}' already contains games played with different "
            f"settings (changed: {', '.join(_changed)}). Mixing them would "
            "corrupt the dataset. Either pick a new RUN_ID for a fresh run, "
            "revert the changed settings, or set ALLOW_CONFIG_CHANGE = True "
            "if you really intend it (the per-row config_hash column is what "
            "keeps the mixed rows distinguishable).")

with open(_cfg_path, "w") as f:
    json.dump({**CONFIG, "config_hash": CONFIG_HASH}, f, indent=2)

log.info("run=%s config_hash=%s config=%s", RUN_ID, CONFIG_HASH,
         json.dumps(CONFIG, sort_keys=True))
print(f"Run '{RUN_ID}' -> {RUN_DIR}   config hash {CONFIG_HASH}")
print(f"{len(ELO_BANDS)} bands x {len(PHASES)} phases x {GAMES_PER_CONDITION} games "
      f"= {len(ELO_BANDS) * len(PHASES) * GAMES_PER_CONDITION} games")
""")

code("c_engines", """\
# Step 6 — start both engines.
# Scorer: a FULL-STRENGTH Stockfish process. (The weakened baseline used in
# phase 1 is a separate process later - mixing them would corrupt the search.)
# Predictor/opponent: one in-process maia3 model. maia3 exposes no official
# Python API, so we use its UCI engine class directly; the smoke-test cell
# below verifies the exact interface and fails loudly if upstream changed it.
import os
import time

import torch
import chess
import chess.engine


class ResilientEngine:
    \"\"\"SimpleEngine wrapper that respawns the process if it dies mid-call.
    Colab VMs occasionally segfault Stockfish; without this, one dead process
    kills an hours-long run. A restart only clears Stockfish's hash table -
    it costs a little search efficiency on one move, never correctness.\"\"\"

    MAX_RETRIES = 3

    def __init__(self, options, name):
        self.options = dict(options)
        self.name = name
        self.restarts = 0
        self._engine = None
        self._spawn()

    def _spawn(self):
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
        self._engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=60)
        self._engine.configure(self.options)

    def _call(self, method, *args, **kwargs):
        last_exc = None
        for _ in range(self.MAX_RETRIES):
            try:
                return getattr(self._engine, method)(*args, **kwargs)
            except (chess.engine.EngineTerminatedError,
                    chess.engine.EngineError, BrokenPipeError) as exc:
                last_exc = exc
                self.restarts += 1
                log.warning("[%s] engine process died (%r) - respawning "
                            "(restart #%d)", self.name, exc, self.restarts)
                self._spawn()
        fen = args[0].fen() if args and isinstance(args[0], chess.Board) else "?"
        valid = args[0].is_valid() if args and isinstance(args[0], chess.Board) else None
        if valid is not False:   # an illegal position is the caller's bug, not the build's
            try:    # condemn this build so the download cell picks the fallback
                os.makedirs("stockfish", exist_ok=True)
                with open("stockfish/bad_builds.txt", "a") as f:
                    f.write(os.path.basename(STOCKFISH_PATH) + "\\n")
            except Exception:
                pass
        log.error("[%s] engine crashed %dx in a row on %s() at '%s' "
                  "(is_valid=%s) - giving up", self.name, self.MAX_RETRIES,
                  method, fen, valid)
        raise RuntimeError(
            f"[{self.name}] Stockfish crashed {self.MAX_RETRIES}x in a row on "
            f"{method}() at position '{fen}' (board.is_valid()={valid}). A "
            "fresh process dies on the same call, so this is deterministic. "
            "If is_valid is False the position is illegal - fix the caller. "
            "Otherwise the build is incompatible with this VM: re-run the "
            "Stockfish download cell (the probe will switch to the fallback "
            "build), then re-run from there."
        ) from last_exc

    def analyse(self, *args, **kwargs):
        return self._call("analyse", *args, **kwargs)

    def play(self, *args, **kwargs):
        return self._call("play", *args, **kwargs)

    def configure(self, options):
        self.options.update(options)
        self._engine.configure(options)

    def quit(self):
        try:
            self._engine.quit()
        except Exception:
            pass


import threading

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Limit intra-op parallelism so multiple concurrent games don't fight over
# torch threads; each game's maia3 calls are short, inter-game overlap is
# the main source of parallelism.
torch.set_num_threads(4)

# ---------------------------------------------------------------------------
# Thread-local Stockfish proxy — parallel games each get their own Stockfish
# subprocess while using the same global `scorer` name, so no callers change.
# ---------------------------------------------------------------------------
# _SAVE_LOCK is defined in c_run (the first cell that needs it).


class _ThreadLocalResilientEngine:
    \"\"\"One ResilientEngine (one Stockfish process) per OS thread.\"\"\"

    def __init__(self, options, name):
        self._options = options
        self._base_name = name
        self._tls = threading.local()
        self._spawned = []
        self._list_lock = threading.Lock()

    def _engine(self):
        if not hasattr(self._tls, "engine"):
            eng = ResilientEngine(
                self._options,
                f"{self._base_name}-t{threading.get_ident()}")
            self._tls.engine = eng
            with self._list_lock:
                self._spawned.append(eng)
        return self._tls.engine

    def analyse(self, *args, **kwargs): return self._engine().analyse(*args, **kwargs)
    def play(self, *args, **kwargs):    return self._engine().play(*args, **kwargs)
    def configure(self, options):       self._engine().configure(options)

    def quit(self):
        with self._list_lock:
            for eng in self._spawned:
                eng.quit()
            self._spawned.clear()


scorer = _ThreadLocalResilientEngine({"Threads": 1, "Hash": 256}, "scorer")

from maia3.uci import parse_args, Maia3UCIEngine

def _maia_args():
    base = ["--model", MAIA_MODEL, "--device", DEVICE,
            "--temperature", str(TEMPERATURE), "--multipv", str(MAIA_MULTIPV)]
    for extra in (["--seed", str(SEED)], []):  # older versions may lack --seed
        try:
            return parse_args(base + extra)
        except SystemExit:
            continue
    raise RuntimeError("maia3 parse_args rejected all argument sets - API changed? See plan.md.")

maia = Maia3UCIEngine(_maia_args())
for _attempt in range(3):    # HF rate-limits unauthenticated downloads sometimes
    try:
        maia.ensure_model_loaded()   # downloads the checkpoint once, then cached
        break
    except Exception as exc:
        if _attempt == 2:
            raise
        print(f"checkpoint download failed ({exc!r}) - retrying in 30 s")
        time.sleep(30)
MAIA_CALLS = {"n": 0}        # global counter for benchmarking


# GPU dtype alignment: on Colab, maia3 feeds half-precision inputs to
# float32 weights, which disables PyTorch's fused layer-norm kernel (it
# warns about the mismatch). Casting the model to half enables the fused
# path. The cast is kept ONLY if the policy output is numerically unchanged
# (max probability delta < 1e-3 on the start position); otherwise revert.
def _try_half_precision():
    model = getattr(maia, "model", None)
    if DEVICE != "cuda" or model is None or not hasattr(model, "half"):
        return
    try:
        before = dict_of(maia_query(chess.Board(), 1500)[1])
        model.half()
        after = dict_of(maia_query(chess.Board(), 1500)[1])
        common = set(before) & set(after)
        delta = max((abs(before[m] - after[m]) for m in common), default=1.0)
        if set(before) == set(after) and delta < 1e-3:
            log.info("maia3 cast to float16 (fused kernels enabled); "
                     "max policy delta %.2e", delta)
        else:
            model.float()
            log.info("float16 cast changed the policy (delta %.2e) - "
                     "reverted to float32", delta)
    except Exception as exc:
        try:
            model.float()
        except Exception:
            pass
        log.warning("float16 alignment skipped (%r) - using float32", exc)


def dict_of(dist):
    return {m.uci(): p for m, p in dist}


_MAIA_LOCK = threading.Lock()   # maia3 model is not thread-safe; serialise all calls


def maia_query(board, elo):
    \"\"\"Ask maia3: what does a human rated `elo` play here?
    Returns (sampled_move, [(move, probability), ...]).
    The board is copied WITH its move stack - maia3 uses recent move history
    as a feature, so games must pass boards that carry their real history.\"\"\"
    with _MAIA_LOCK:
        maia.self_elo = elo
        maia.oppo_elo = elo
        maia.multipv = MAIA_MULTIPV
        maia.board = board.copy()
        maia._reset_history()
        MAIA_CALLS["n"] += 1
        sampled, top = maia.score_moves()
    dist = [(item["move"], float(item["policy"])) for item in top]
    # Never let a model glitch put an illegal move into a game or the search:
    # filter, renormalize, and fail fast if nothing legal remains.
    legal = [(m, p) for m, p in dist if board.is_legal(m)]
    if not legal:
        raise RuntimeError(
            f"maia3 returned no legal moves at '{board.fen()}' "
            f"(got {[m.uci() for m, _ in dist[:5]]}) - model output is corrupt.")
    if len(legal) < len(dist):
        total = sum(p for _, p in legal)
        legal = [(m, p / total) for m, p in legal]
    if not board.is_legal(sampled):
        sampled = max(legal, key=lambda t: t[1])[0]
    return sampled, legal


def maia_policy(board, elo):
    \"\"\"Probability distribution over the opponent's replies (top 20 moves).\"\"\"
    return maia_query(board, elo)[1]


_MAIA_OPPONENT = None
_MAIA_OPPONENT_LOCK = threading.Lock()


def get_opponent_maia():
    \"\"\"Returns the maia instance used for opponent move sampling.
    Same as predictor by default; X2 cross-model sets OPPONENT_MODEL != MAIA_MODEL.\"\"\"
    global _MAIA_OPPONENT
    if _MAIA_OPPONENT is not None:
        return _MAIA_OPPONENT
    with _MAIA_OPPONENT_LOCK:
        if _MAIA_OPPONENT is None:
            if OPPONENT_MODEL == MAIA_MODEL:
                _MAIA_OPPONENT = maia
            else:
                import maia3 as _maia3_mod
                _MAIA_OPPONENT = _maia3_mod.Maia(model=OPPONENT_MODEL)
    return _MAIA_OPPONENT


def maia_sample(board, elo):
    \"\"\"One human-like move - this is how the simulated opponent plays.\"\"\"
    opp = get_opponent_maia()
    if opp is maia:
        return maia_query(board, elo)[0]  # existing fast path
    # X2 cross-model path: sample from OPPONENT_MODEL (e.g. maia3-23m)
    with _MAIA_LOCK:
        opp.self_elo = elo
        opp.oppo_elo = elo
        opp.multipv = MAIA_MULTIPV
        opp.board = board.copy()
        opp._reset_history()
        sampled, top = opp.score_moves()
    dist = [(item["move"], float(item["policy"])) for item in top]
    legal = [(m, p) for m, p in dist if board.is_legal(m)]
    if not legal:
        legal_moves = list(board.legal_moves)
        return legal_moves[0] if legal_moves else None
    if not board.is_legal(sampled):
        sampled = max(legal, key=lambda t: t[1])[0]
    return sampled


_SL_ENGINES = {}
_SL_ENGINE_LOCK = threading.Lock()


def sl_opponent_move(board, band):
    \"\"\"Stockfish Skill Level opponent — X0 experiment (bands 1400–2000 only).
    One engine instance per Skill Level; reused across games via lock.\"\"\"
    sl = SKILL_LEVEL_MAP.get(band, 10)
    with _SL_ENGINE_LOCK:
        if sl not in _SL_ENGINES:
            eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH, timeout=60)
            eng.configure({"Skill Level": sl, "Threads": 1, "Hash": 64})
            _SL_ENGINES[sl] = eng
        engine = _SL_ENGINES[sl]
        result = engine.play(board, chess.engine.Limit(depth=CONTROL_DEPTH))
    return result.move


_tls_lc0_engine = threading.local()


def _get_lc0_engine():
    \"\"\"Thread-local lc0 engine — each parallel game gets its own lc0 process.\"\"\"
    if not hasattr(_tls_lc0_engine, "engine"):
        _tls_lc0_engine.engine = chess.engine.SimpleEngine.popen_uci(
            LCO_BINARY, timeout=60)
    return _tls_lc0_engine.engine


def lc0_opponent_move(board, band):
    \"\"\"Lc0 opponent at calibrated node count for this Elo band — X6 experiment.\"\"\"
    nodes = LCO_NODES_MAP.get(band, 200)
    engine = _get_lc0_engine()
    result = engine.play(board, chess.engine.Limit(nodes=nodes))
    return result.move


_try_half_precision()
print(f"Engines ready. Stockfish (CPU) + {MAIA_MODEL} on {DEVICE}.")
""")

code("c_smoke", """\
# Step 7 — smoke test. Verifies every assumption this notebook makes about
# the two engines, BEFORE we spend hours on games. If any assert fires, read
# its message - it says what changed and where the fallback is documented.
import chess

# 7a. maia3 internal API contract (it is undocumented, so we pin it down here)
for attr in ("self_elo", "oppo_elo", "multipv", "board",
             "_reset_history", "ensure_model_loaded", "score_moves"):
    assert hasattr(maia, attr), (
        f"maia3 internal API changed: missing '{attr}'. Pin an older commit in the "
        "install cell, or switch to the maia2 fallback described in plan.md.")

# 7b. the policy is a sane probability distribution over legal moves
import time as _time

board = chess.Board()
_t0 = _time.time()
sampled, dist = maia_query(board, 600)
_lat = 1000 * (_time.time() - _t0)
mass = sum(p for _, p in dist)
assert all(m in board.legal_moves for m, _ in dist), "maia3 returned an illegal move"
assert sampled in board.legal_moves, "maia3 sampled an illegal move"
assert 0.5 < mass <= 1.001, f"top-20 policy mass looks wrong: {mass:.3f}"
log.info("maia3 policy query latency: %.1f ms on %s", _lat, DEVICE)
print(f"maia3 OK - top-20 policy covers {mass:.1%} of the start position "
      f"({_lat:.0f} ms per query on {DEVICE})")

# 7c. skill conditioning actually changes the prediction (600 vs 1900)
d600 = dict((m.uci(), p) for m, p in maia_policy(board, 600)[:5])
d1900 = dict((m.uci(), p) for m, p in maia_policy(board, 1900)[:5])
print("top replies @600 :", {k: round(v, 3) for k, v in d600.items()})
print("top replies @1900:", {k: round(v, 3) for k, v in d1900.items()})
assert d600 != d1900, "Elo conditioning had no effect - check maia3 install"

# 7d. move history reaches the model (it is an input feature, see maia_query)
hist = chess.Board()
for san in ["e4", "e5", "Qh5", "Nc6", "Bc4"]:
    hist.push_san(san)
no_hist = chess.Board(hist.fen())  # same position, but history stripped
p_hist = [(m.uci(), round(p, 3)) for m, p in maia_policy(hist, 600)[:3]]
p_flat = [(m.uci(), round(p, 3)) for m, p in maia_policy(no_hist, 600)[:3]]
print("with history   :", p_hist)
print("without history:", p_flat,
      "(differs -> history is used; identical -> history-free, also fine)")

# 7e. Stockfish evaluation works and converts to both score units
info = scorer.analyse(board, chess.engine.Limit(depth=8))
pov = info["score"].white()
print(f"Stockfish eval of startpos: {pov.score(mate_score=100000) / 100:+.2f} pawns, "
      f"win-expectation {pov.wdl(model='sf', ply=0).expectation():.3f}")
print("\\nAll smoke tests passed.")
""")

# ===========================================================================
md("s02_theory", """\
## 02 — The SCES algorithm

For a candidate move $m$ in position $s$, with the opponent's reply distribution from maia3:

$$EV(m) = \\sum_{r \\in replies} P(r \\mid s \\cdot m,\\ elo) \\cdot V(s \\cdot m \\cdot r)$$

CogniMax plays $\\arg\\max_m EV(m)$. A normal engine instead plays $\\arg\\max_m \\min_r V(\\cdot)$ — that single change (probability-weighted **average** instead of worst case) is the whole idea.

**Search shape** (`DEPTH_LIMIT = 3` plies): our move (`K_TOP + K_PROVOCATIVE = 8` candidates) → opponent reply (every maia3 move above `PROB_THRESHOLD=2%`, renormalized) → our best response (`K_INNER=2`) → Stockfish evaluation of the leaf.

**Candidate generation is risk-bounded, not best-only.** Genuine traps are rarely among Stockfish's top moves — an engine restricted to the objective top 4 degenerates into Stockfish itself. So candidates are drawn from a `ROOT_MULTIPV=12` Stockfish list, filtered to moves that sacrifice at most `MAX_SACRIFICE=0.15` win-expectation versus the best move (sound, never losing outright — the risk-bounded search of the speculative-play literature). The evaluated set is the 4 objectively best moves plus the 4 most provocative of the remainder: the trap zone.

**Selection** maximizes expected score. Moves whose expected scores fall within an indifference band count as tied, and the engine breaks the tie toward the move with the highest predicted error probability — equal value, faster conversion. The band is skill-conditioned: `EV_TIEBREAK_MAX=0.04` against a 600-rated opponent, narrowing linearly to `EV_TIEBREAK_MIN=0.01` at 2000. It is wider at low Elo because weak opponents blunder against *safe* moves too, which inflates every move's EV and drowns small differences in noise; a fixed narrow band would reject traps exactly where they belong (a pilot-run finding).

**Score units.** Internally everything is **win-expectation in [0, 1]** (Stockfish's WDL model), from CogniMax's point of view. Why not centipawns? An average is only meaningful in a bounded space — one +20-pawn branch would otherwise drown out everything, and mate scores have no centipawn value at all (here they are simply ~1.0 or ~0.0). Pawn units are still logged everywhere for readability.

**Special cases:** if Stockfish sees a forced mate for us, we play its mating move directly (`forced_mate` — a theoretically won position needs no exploitation); a single legal reply skips the maia call; finished positions score 1 / 0.5 / 0 directly.

**Trap accounting** — the per-move insight this experiment is about. Every root candidate gets two numbers: `objective` (Stockfish: result vs *perfect* play) and `ev` (SCES: result vs *this* opponent). Then:

| Decision | Meaning |
|---|---|
| `trap_played` | a move that sacrifices objective eval (≥ `TRAP_MARGIN`) but has the best EV — the opponent probably falls for it |
| `trap_rejected` | such a move existed, but its EV lost to the safe move — **this opponent is rated high enough to refute it**, so the trap was declined (the rejected move + refutation probability are logged) |
| `safe` | best objective move and best EV move agree |

Every decision lands in `moves.csv` and shows up as badges in the dashboard.
""")

code("c_evalhelpers", """\
# Evaluation helpers + the transposition table.
import chess
import chess.polyglot
from chess.engine import Limit

LEAF_LIMIT = Limit(nodes=LEAF_NODES)
CAND_LIMIT = Limit(depth=CANDIDATE_DEPTH)
QUICK_LIMIT = Limit(nodes=QUICK_EVAL_NODES)
MATE_SCORE = 100_000


def terminal_value(board, pov):
    \"\"\"1 / 0.5 / 0 from `pov`'s view if the game is over here, else None.\"\"\"
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == pov else 0.0


def sf_eval(board, pov, limit=LEAF_LIMIT):
    \"\"\"Win-expectation [0,1] from `pov`'s view. The leaf of the search.\"\"\"
    t = terminal_value(board, pov)
    if t is not None:
        return t
    info = scorer.analyse(board, limit)
    return info["score"].pov(pov).wdl(model="sf", ply=board.ply()).expectation()


def sf_eval_white(board, limit=QUICK_LIMIT):
    \"\"\"(pawns, expectation, mate_in) from White's view - logged after every
    half-move so each game gets a full eval graph in the dataset/dashboard.
    mate_in: None=no forced mate seen; positive=White mates in N;
    negative=Black mates in N; 0=already terminal.\"\"\"
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0, 0.5, 0
        return (99.0, 1.0, 0) if outcome.winner == chess.WHITE else (-99.0, 0.0, 0)
    info = scorer.analyse(board, limit)
    s = info["score"].white()
    mate = s.mate()
    return s.score(mate_score=MATE_SCORE) / 100, s.wdl(model="sf", ply=board.ply()).expectation(), mate


def sf_wdl_policy(board, k=12):
    \"\"\"Stockfish top-k moves normalized by WDL expectation — X1 predictor.

    Returns a probability distribution over the opponent's k best moves,
    weighted by how likely each move is to win for the side to move.
    Models strong-play tendency, not human behavior (unlike maia3).\"\"\"
    analysis = scorer.analyse(
        board, chess.engine.Limit(nodes=QUICK_EVAL_NODES), multipv=k)
    if not isinstance(analysis, list):
        analysis = [analysis]
    result = []
    for info in analysis:
        if "pv" not in info or not info["pv"]:
            continue
        move = info["pv"][0]
        s = info["score"].pov(board.turn)
        exp = s.wdl(model="sf", ply=board.ply()).expectation()
        result.append((move, max(exp, 0.001)))  # floor avoids zeros
    if not result:
        legal = list(board.legal_moves)
        return [(m, 1.0 / len(legal)) for m in legal]
    total = sum(p for _, p in result)
    return [(m, p / total) for m, p in result]


def sf_candidates(board, k, limit=CAND_LIMIT):
    \"\"\"Top-k Stockfish moves: [(move, PovScore), ...] - our candidate moves.\"\"\"
    infos = scorer.analyse(board, limit, multipv=k)
    if isinstance(infos, dict):
        infos = [infos]
    return [(i["pv"][0], i["score"]) for i in infos if i.get("pv")]


class TranspositionTable:
    \"\"\"Cache of computed values keyed by (position hash, remaining depth).
    Chess positions repeat via different move orders; this avoids recomputing
    them (the proposal's 'Memory Caching' safeguard).\"\"\"

    def __init__(self):
        self.table = {}
        self.hits = 0
        self.misses = 0

    def _key(self, board, depth):
        return (chess.polyglot.zobrist_hash(board), depth)

    def get(self, board, depth):
        value = self.table.get(self._key(board, depth))
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, board, depth, value):
        self.table[self._key(board, depth)] = value

    def clear(self):
        self.table.clear()
        self.hits = 0
        self.misses = 0

print("Helpers ready.")
""")

code("c_sces", """\
# The SCES engine itself.
import time
import chess
import numpy as np
from scipy.special import logsumexp


class SCESEngine:
    \"\"\"Skill-Conditioned Exploitative Search.

    choose_move(board) -> (move, record). The record carries everything the
    dataset needs: decision type (trap played/rejected/safe/...), expected
    values, the full candidate table, and the opponent's blunder probability.
    \"\"\"

    def __init__(self, opponent_elo, depth_limit=None, k_top=None,
                 k_provocative=None, k_inner=None, prob_threshold=None,
                 trap_margin=None, lam=None, predictor="maia", tiebreak=True):
        self.elo = opponent_elo
        self.depth_limit = DEPTH_LIMIT if depth_limit is None else depth_limit
        self.k_top = K_TOP if k_top is None else k_top
        self.k_provocative = K_PROVOCATIVE if k_provocative is None else k_provocative
        self.k_inner = K_INNER if k_inner is None else k_inner
        self.prob_threshold = PROB_THRESHOLD if prob_threshold is None else prob_threshold
        self.trap_margin = TRAP_MARGIN if trap_margin is None else trap_margin
        band_lam = LAMBDA_SCHEDULE.get(opponent_elo, LAMBDA)
        self.lam = band_lam if lam is None else lam
        self.predictor = predictor   # "maia" | "uniform" | "stockfish_wdl"
        self.tiebreak = tiebreak     # False = pure argmax (no EV_TIEBREAK band rule)
        if predictor == "uniform":
            self.prob_threshold = 0.0  # never prune a uniform distribution
        self.tt = TranspositionTable()
        self.pov = None

    def new_game(self):
        self.tt.clear()

    # ---- opponent model --------------------------------------------------
    def opponent_dist(self, board, return_mass=False):
        \"\"\"Pruned + renormalized reply distribution for the opponent predictor.
        Predictor is set by self.predictor: 'maia' (default), 'uniform', or
        'stockfish_wdl'. Uniform predictor disables pruning (prob_threshold=0).\"\"\"
        legal = list(board.legal_moves)
        if len(legal) == 1:               # forced reply: no model call needed
            return ([(legal[0], 1.0)], 1.0) if return_mass else [(legal[0], 1.0)]
        if self.predictor == "maia":
            dist = maia_policy(board, self.elo)
        elif self.predictor == "uniform":
            dist = [(m, 1.0 / len(legal)) for m in legal]
        elif self.predictor == "stockfish_wdl":
            dist = sf_wdl_policy(board)
        else:
            raise ValueError(f"Unknown predictor: {self.predictor!r}")
        kept = [(m, p) for m, p in dist if p >= self.prob_threshold]
        if not kept:                      # ultra-flat distribution: keep the top move
            kept = [max(dist, key=lambda t: t[1])]
        total = sum(p for _, p in kept)
        result = [(m, p / total) for m, p in kept]
        return (result, round(total, 4)) if return_mass else result

    # ---- expectimax --------------------------------------------------------
    def value(self, board, depth):
        t = terminal_value(board, self.pov)
        if t is not None:
            return t
        if depth <= 0:
            return sf_eval(board, self.pov)
        cached = self.tt.get(board, depth)
        if cached is not None:
            return cached
        if board.turn == self.pov:
            v = self._max_node(board, depth)
        else:
            v = self._chance_node(board, depth)
        self.tt.put(board, depth, v)
        return v

    def _max_node(self, board, depth):
        \"\"\"Our turn: best of the top K_INNER Stockfish candidates.\"\"\"
        best = None
        for move, _ in sf_candidates(board, self.k_inner):
            board.push(move)
            v = self.value(board, depth - 1)
            board.pop()
            best = v if best is None else max(best, v)
        return sf_eval(board, self.pov) if best is None else best

    def _chance_node(self, board, depth, collect=None, ppm_out=None):
        \"\"\"Opponent's turn: probability-weighted average over their replies.

        When `collect` is given (i.e. only at the root candidates' immediate
        reply distribution) AND self.lam != 0, the returned value is the
        entropic risk-sensitive utility EV_lambda = logsumexp(lambda*v, b=p)/
        lambda instead of the plain expectation - lambda<0 weights the
        opponent's likely/safe replies more (cautious), lambda>0 weights their
        worst-for-us-but-still-possible replies more (aggressive: hunts
        blunders). At lambda=0 (the default) this reduces exactly to the plain
        expectation, so deeper, non-collecting plies are always risk-neutral
        and the default engine is bit-for-bit unchanged.
        `ppm_out`, when provided alongside `collect`, receives the pre-pruning
        probability mass retained by the pruning threshold (for Study A logging).\"\"\"
        ev = 0.0
        pairs = []
        if collect is not None and ppm_out is not None:
            dist, ppm = self.opponent_dist(board, return_mass=True)
            ppm_out[0] = ppm
        else:
            dist = self.opponent_dist(board)
        for move, p in dist:
            board.push(move)
            v = self.value(board, depth - 1)
            board.pop()
            ev += p * v
            if collect is not None:
                collect.append({"move": move.uci(), "p": round(p, 4), "value": round(v, 4)})
                pairs.append((p, v))
        if collect is not None and self.lam and pairs:
            p_arr = np.array([x[0] for x in pairs])
            v_arr = np.array([x[1] for x in pairs])
            p_arr = p_arr / p_arr.sum()
            return float(logsumexp(self.lam * v_arr, b=p_arr) / self.lam)
        return ev

    # ---- trap plan ---------------------------------------------------------
    def _trap_plan(self, board, trap, safe_obj):
        \"\"\"Human-readable plan behind a trap: the most likely blundering reply
        and Stockfish's punishment line after it. Costs one extra analyse,
        only on trap decisions.\"\"\"
        blunders = [r for r in trap["replies"] if r["value"] > safe_obj]
        if not blunders:
            return ""
        hook = max(blunders, key=lambda r: r["p"])   # the bait most likely taken
        board.push(trap["move"])
        try:
            hook_move = chess.Move.from_uci(hook["move"])
            hook_san = board.san(hook_move)
            board.push(hook_move)
            try:
                if board.is_game_over():
                    return (f"if {hook_san}? (p={hook['p']:.0%}) the game is over "
                            f"on the spot")
                pv = scorer.analyse(board, CAND_LIMIT).get("pv", [])[:4]
                punish = board.variation_san(pv) if pv else "winning"
                return (f"if {hook_san}? (p={hook['p']:.0%}) then {punish}")
            finally:
                board.pop()
        finally:
            board.pop()

    # ---- root --------------------------------------------------------------
    def choose_move(self, board):
        # Fail fast on impossible inputs: Stockfish segfaults on illegal
        # positions (learned the hard way from a typo'd benchmark FEN).
        if not board.is_valid():
            raise ValueError(
                f"choose_move got an illegal position ({board.status()!r}): "
                f"{board.fen()} - refusing to send it to the engine.")
        t0 = time.time()
        self.pov = board.turn
        calls0, hits0 = MAIA_CALLS["n"], self.tt.hits

        def finish(move, decision, **extra):
            rec = {"decision": decision, "ev_chosen": None, "ev_best_safe": None,
                   "ev_best_trap": None, "trap_move_uci": "", "trap_move_san": "",
                   "opponent_blunder_prob": None, "chosen_blunder_prob": None,
                   "trap_plan": "", "candidates": [],
                   "maia_calls": MAIA_CALLS["n"] - calls0,
                   "tt_hits": self.tt.hits - hits0,
                   "time_ms": round(1000 * (time.time() - t0))}
            rec.update(extra)
            return move, rec

        legal = list(board.legal_moves)
        if len(legal) == 1:
            return finish(legal[0], "only_move")

        root = sf_candidates(board, ROOT_MULTIPV)
        if not root:                       # engine hiccup: fall back to any move
            return finish(legal[0], "safe")

        # Forced-mate override: in a won position just play the mating line.
        top_rel = root[0][1].pov(self.pov)
        if top_rel.is_mate() and top_rel.mate() > 0:
            return finish(root[0][0], "forced_mate", ev_chosen=1.0)

        # Risk-bounded candidate pool. Traps are rarely among the objectively
        # best moves, so drawing candidates only from Stockfish's top of the
        # list would reduce SCES to Stockfish. Instead: keep every move that
        # sacrifices at most MAX_SACRIFICE win-expectation vs the best move
        # (sound, never losing outright), then evaluate the 4 objectively
        # best plus the most provocative of the rest - the trap zone.
        scored = []
        for move, povscore in root:
            rel = povscore.pov(self.pov)
            scored.append((move, rel.wdl(model="sf", ply=board.ply()).expectation(),
                           rel.score(mate_score=MATE_SCORE) / 100))
        best_obj = max(s[1] for s in scored)
        eligible = [s for s in scored if s[1] >= best_obj - MAX_SACRIFICE]
        eligible.sort(key=lambda s: -s[1])
        if len(eligible) > self.k_top + self.k_provocative:
            keep_top = eligible[:self.k_top]
            provocative = sorted(eligible[self.k_top:],
                                 key=lambda s: s[1])[:self.k_provocative]
            eligible = keep_top + provocative

        # Score every candidate: objective (vs perfect play) and EV (vs THIS opponent).
        cands = []
        for move, obj, obj_pawns in eligible:
            board.push(move)
            t = terminal_value(board, self.pov)
            replies = []
            ppm_out = [None]
            ev = t if t is not None else self._chance_node(
                board, self.depth_limit - 1, collect=replies, ppm_out=ppm_out)
            board.pop()
            cands.append({"move": move, "san": board.san(move), "obj": obj,
                          "obj_pawns": obj_pawns, "ev": ev,
                          "pre_prune_mass": ppm_out[0], "replies": replies})

        safe = max(cands, key=lambda c: c["obj"])     # objectively best candidate

        # Trap = sacrifices objective eval, but has real upside if the opponent errs.
        for c in cands:
            upside = max((r["value"] for r in c["replies"]), default=c["ev"])
            c["is_trap"] = (c["obj"] < safe["obj"] - self.trap_margin
                            and upside > safe["obj"] + self.trap_margin)
            c["blunder_prob"] = sum(r["p"] for r in c["replies"] if r["value"] > safe["obj"])

        # Selection: maximize EV; among moves whose EVs fall within the
        # skill-conditioned indifference band, prefer the one the opponent is
        # most likely to answer with a losing reply - equal expected score,
        # faster conversion. The band widens against weaker opponents (their
        # replies inflate every move's EV, drowning the trap premium in
        # noise) and narrows against strong ones. Without this, ties resolve
        # to the safe move and SCES degenerates into plain Stockfish.
        best_ev = max(c["ev"] for c in cands)
        tband = ev_tiebreak(self.elo) if self.tiebreak else 0.0
        contenders = [c for c in cands if c["ev"] >= best_ev - tband]
        chosen = max(contenders, key=lambda c: (c["blunder_prob"], c["ev"]))

        traps = [c for c in cands if c["is_trap"]]
        best_trap = max(traps, key=lambda c: c["ev"]) if traps else None
        if chosen["is_trap"]:
            decision, trap_ref = "trap_played", chosen
        elif traps:
            decision, trap_ref = "trap_rejected", best_trap
        else:
            decision, trap_ref = "safe", None

        return finish(
            chosen["move"], decision,
            ev_chosen=round(chosen["ev"], 6),
            ev_best_safe=round(safe["ev"], 6),
            ev_best_trap=round(best_trap["ev"], 6) if best_trap else None,
            trap_move_uci=trap_ref["move"].uci() if trap_ref else "",
            trap_move_san=trap_ref["san"] if trap_ref else "",
            trap_plan=self._trap_plan(board, trap_ref, safe["obj"]) if trap_ref else "",
            opponent_blunder_prob=round(trap_ref["blunder_prob"], 4) if trap_ref else None,
            chosen_blunder_prob=round(chosen["blunder_prob"], 4),
            candidates=[{"move": c["move"].uci(), "san": c["san"],
                         "obj": round(c["obj"], 4), "obj_pawns": round(c["obj_pawns"], 2),
                         "ev": round(c["ev"], 6), "is_trap": c["is_trap"],
                         "blunder_prob": round(c["blunder_prob"], 4),
                         "pre_prune_mass": c["pre_prune_mass"],
                         "replies": c["replies"]} for c in cands],
        )

print("SCESEngine ready.")
""")

code("c_example", """\
# Worked example - the exact math from the proposal, then the same idea with
# real engines on the proposal's scholar's-mate position.

# Part 1: the proposal's arithmetic. EV = sum(probability x outcome).
def expected_value(outcomes):
    return sum(p * v for p, v in outcomes)

move_a = expected_value([(0.80, 1.0), (0.20, 1.5)])    # the safe move
move_b = expected_value([(0.90, 8.0), (0.10, -2.0)])   # the trap
print(f"Proposal math  - Move A (safe): {move_a:+.2f}   Move B (trap): {move_b:+.2f}")
print("A perfect-opponent engine picks A (worst case 1.0 > -2.0)."
      " SCES picks B: on average it wins far more.\\n")

# Part 2: real numbers. Position after 1.e4 e5 2.Bc4 Nc6 - White chooses
# between the solid Nf3 and the 'trappy' Qh5 (threatening Qxf7# scholar's mate).
import chess
base = chess.Board()
for san in ["e4", "e5", "Bc4", "Nc6"]:
    base.push_san(san)

def inspect(move_san, elo):
    \"\"\"EV of one move against a maia3 opponent at `elo`, in pawns and expectation.\"\"\"
    board = base.copy()
    move = board.parse_san(move_san)
    info = scorer.analyse(board, CAND_LIMIT, root_moves=[move])
    obj_pawns = info["score"].white().score(mate_score=MATE_SCORE) / 100
    board.push(move)
    dist = [(m, p) for m, p in maia_policy(board, elo) if p >= PROB_THRESHOLD]
    total = sum(p for _, p in dist)
    ev_pawns = ev_exp = 0.0
    rows = []
    for reply, p in dist:
        board.push(reply)
        pawns, exp = sf_eval_white(board, LEAF_LIMIT)
        board.pop()
        ev_pawns += (p / total) * pawns
        ev_exp += (p / total) * exp
        rows.append((reply.uci(), p / total, pawns))
    return obj_pawns, ev_pawns, ev_exp, sorted(rows, key=lambda r: -r[1])[:4]

for elo in (600, 1900):
    print(f"--- opponent rated {elo} ---")
    for san in ("Nf3", "Qh5"):
        obj, evp, eve, top = inspect(san, elo)
        print(f"  {san:4s} objective {obj:+.2f}  ->  EV {evp:+.2f} pawns "
              f"(win-expectation {eve:.3f})")
        for uci, p, pawns in top:
            print(f"        reply {uci}  p={p:.2f}  eval {pawns:+.2f}")
    print()
print("Expected pattern: against the 600-rated model, Qh5's expected score "
      "exceeds Nf3's (the trap is profitable). Against the 1900-rated model "
      "the margin shrinks or reverses - stronger opponents refute it.")
""")

code("c_sanity", """\
# Single-move sanity check: watch the full decision record on one position.
import pandas as pd

sces = SCESEngine(opponent_elo=600)
move, rec = sces.choose_move(base.copy())   # the scholar's-mate position above

print(f"CogniMax (vs 600) plays: {base.san(move)}   decision: {rec['decision']}")
print(f"EV chosen {rec['ev_chosen']}, safe {rec['ev_best_safe']}, "
      f"trap {rec['ev_best_trap']}, opponent blunder prob {rec['opponent_blunder_prob']}")
print(f"{rec['maia_calls']} maia calls, {rec['tt_hits']} cache hits, {rec['time_ms']} ms")
display(pd.DataFrame([{k: c[k] for k in ('san', 'obj', 'obj_pawns', 'ev', 'is_trap', 'blunder_prob')}
                      for c in rec["candidates"]]))
""")

# ===========================================================================
md("s03_opt", """\
## 03 — Performance safeguards

Branching explodes fast: 8 root candidates × ~20 replies × 2 of our responses per ply. Without limits a single move would take minutes. Three safeguards from the proposal, plus three free ones:

1. **Probability threshold** (`PROB_THRESHOLD = 0.02`) — replies maia gives <2% are dropped and the rest renormalized. Cuts ~20 replies down to ~4–8: the unlikely tail costs most of the compute and barely changes the average.
2. **Transposition table** — positions reached by different move orders are computed once. Chess transposes constantly, so caching is free accuracy.
3. **Strict depth limit** (`DEPTH_LIMIT = 3`) — beyond 3 plies, Stockfish's leaf evaluation already assumes good play, so deeper explicit search buys little.
4. Node-capped leaf evals (`nodes=20000`) — predictable ~20 ms per eval on any hardware.
5. Single-reply shortcut — forced opponent moves skip the GPU call entirely.
6. Forced-mate override — won positions skip SCES entirely (section 02).

The benchmark below measures the real speed and projects the total experiment time **before** you commit to the long run.
""")

code("c_benchmark", """\
# Micro-benchmark: seconds per CogniMax move -> projected experiment duration.
import time
import chess

BENCH_FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 2 3",   # italian-ish
    "r2qkb1r/ppp2ppp/2np1n2/4p1B1/2B1P1b1/3P1N2/PPP2PPP/RN1QK2R w KQkq - 4 6",  # tactical
    "8/5pk1/6p1/8/8/4Q1P1/5PK1/3q4 w - - 0 40",                            # endgame
]
for fen in BENCH_FENS:
    assert chess.Board(fen).is_valid(), f"illegal benchmark position: {fen}"

bench = SCESEngine(opponent_elo=600)
times = []
for fen in BENCH_FENS:
    b = chess.Board(fen)
    t0 = time.time()
    mv, rec = bench.choose_move(b)
    dt = time.time() - t0
    times.append(dt)
    print(f"{dt:5.2f}s  {b.san(mv):8s} {rec['decision']:14s} "
          f"({rec['maia_calls']} maia calls, {rec['tt_hits']} tt hits)  {fen[:30]}...")

per_move = sum(times) / len(times)
per_game = per_move * 35 + 0.05 * 80 + 2          # ~35 our moves + opponent + eval logging
n_cm = len(ELO_BANDS) * GAMES_PER_CONDITION
n_base = n_cm
total_h = (n_cm * per_game + n_base * 20) / 3600   # baseline games ~20s
print(f"\\n~{per_move:.2f}s per SCES move -> ~{per_game / 60:.1f} min per CogniMax game")
print(f"Projected total for this configuration ({n_cm + n_base} games): ~{total_h:.1f} hours")
print("To reduce runtime, lower K_PROVOCATIVE or LEAF_NODES, or keep QUICK_MODE = True. "
      "The run loop is resumable, so long runs can span several Colab sessions.")
""")

# ===========================================================================
md("s04_protocol", """\
## 04 — The experiment

Per Elo band, two phases against the **identical** maia3 opponent:

- **Phase 1 (control):** full-strength Stockfish at the **matched depth** (`CONTROL_DEPTH = CANDIDATE_DEPTH`) vs maia3. It sees the position exactly as deeply as CogniMax's candidate generation does and plays the objectively best move — classic perfect-opponent minimax.
- **Phase 2 (treatment):** CogniMax vs maia3 — the same depth-8 candidates, but selection by skill-conditioned expected value.

The two players differ in **selection policy only**; search budget is matched by construction. Both should win nearly every game, so the hypotheses are about *how*:

- **H1 (speed):** CogniMax wins in fewer moves than the control, with the largest margin at low Elo. Test: per-band Mann-Whitney U on moves-to-win + Cliff's delta.
- **H2 (exploitative pressure):** CogniMax's exploitation scales inversely with opponent strength. Primary measure: the mean predicted error probability of its *chosen* moves declines as Elo rises (continuous, every move contributes). Secondary measure: the trap rate per 100 decisions. The two-level definition exists because of the pilot finding from section 02: weak opponents blunder against safe moves too, which shrinks the *formal* trap premium at low Elo — pressure, not just labeled traps, carries the effect.
- **H3 (trap refutation):** when a trap is played, the probability that the opponent plays the **anticipated error** (the specific reply the trap was set for) declines as Elo rises. This *strict* criterion is the hypothesis test; the rate of *any* losing reply is reported separately, since weak opponents also lose ground by accident, which says nothing about the trap itself.
- **Mechanism check (induced errors):** opponents should lose ≥0.10 win-expectation per reply more often against CogniMax than against the control — the compound effect that produces H1 even between formal traps.

> **Deviation from proposal §04, documented:** the proposal specified an *Elo-limited* Stockfish control ("node/depth limits to match the general strength of the targeted Elo"). Pilot `run1` used that design and exposed two flaws: Stockfish's `UCI_Elo` floor is 1320 (no calibrated setting exists for the 600–1000 bands the proposal targets), and engine-pool Elo is not on the same scale as maia3's human-calibrated Elo (Stockfish at `UCI_Elo` 1900 scored 80% against maia3-1900). The matched-depth full-strength control removes both problems and isolates the variable the proposal actually studies — the selection policy. The original condition remains available in the `run1` pilot data.

Fairness rules: colors alternate each game (even index → engine plays White) the same way in both phases; the opponent never changes; draws are claimed automatically (threefold/fifty-move) and games hitting `MAX_PLIES` are adjudicated as draws.

**Resumability:** every finished game is appended to `results.csv` / `moves.csv` / its PGN immediately. Game ids are deterministic, so after a disconnect you just **re-run the loop cell** — it skips everything already saved. With Drive mounted, this also works across fresh runtimes.
""")

code("c_harness", """\
# Match harness: baseline engine factory, one-game runner, incremental saving.
import csv
import datetime
import json
import os
import time

import chess
import chess.engine
import chess.pgn

RESULTS_CSV = os.path.join(RUN_DIR, "results.csv")
MOVES_CSV = os.path.join(RUN_DIR, "moves.csv")

RESULTS_FIELDS = ["game_id", "phase", "opponent_elo", "engine_color", "result",
                  "winner", "num_moves", "num_plies", "termination",
                  "traps_played", "traps_rejected", "engine_restarts",
                  "duration_sec", "started_at", "config_hash",
                  "engine_acpl", "opponent_acpl", "engine_accuracy", "opponent_accuracy",
                  "opening_fen", "opening_idx"]   # paired design fields (None for unpaired runs)
MOVES_FIELDS = ["game_id", "phase", "opponent_elo", "ply", "move_number", "side",
                "player", "move_uci", "move_san", "eval_after_pawns", "mate_in",
                "eval_after_exp", "decision", "ev_chosen", "ev_best_safe",
                "ev_best_trap", "trap_move_uci", "trap_move_san", "trap_plan",
                "opponent_blunder_prob", "chosen_blunder_prob",
                "time_ms", "detail_json"]


def append_csv(path, fields, rows):
    \"\"\"Append rows, writing the header once. Flushes on close -> a finished
    game is on disk before the next one starts.\"\"\"
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def load_completed_ids():
    if not os.path.exists(RESULTS_CSV):
        return set()
    with open(RESULTS_CSV) as f:
        return {row["game_id"] for row in csv.DictReader(f)}


def make_baseline_engine(elo):
    \"\"\"The control: FULL-STRENGTH Stockfish searching to CONTROL_DEPTH - the
    same depth CogniMax's candidate generation uses. The control's strength
    does not depend on the band; only the opponent changes across bands.\"\"\"
    engine = ResilientEngine({"Threads": 1, "Hash": 256}, "control")
    return engine, chess.engine.Limit(depth=CONTROL_DEPTH)


def baseline_move(engine, limit, board, elo, game_token):
    \"\"\"Control player's move: the objectively best move at the matched depth.\"\"\"
    return engine.play(board, limit, game=game_token).move


def play_game(phase, elo, idx, baseline=None, on_ply=None, engine=None,
             start_board=None, opening_idx=None):
    \"\"\"Play one full game; returns (game_row, move_rows, final_board).
    `on_ply(game_id, board, eval_pawns)` is called after every half-move.
    `engine` injects a preconfigured SCESEngine (sweep notebook use).
    `start_board` starts from a non-initial position (paired design); if None,
    starts from the standard starting position.
    `opening_idx` is stored in game_row for pairing baseline and cognimax.\"\"\"
    import math as _math
    game_id = f"{phase}_e{elo}_g{idx:03d}"
    engine_color = chess.WHITE if idx % 2 == 0 else chess.BLACK
    board = start_board.copy() if start_board is not None else chess.Board()
    sces = engine if engine is not None else (
        SCESEngine(elo) if phase != "baseline" else None)
    game_token = object()           # tells python-chess a new game started
    move_rows = []
    traps_played = traps_rejected = 0
    started_at = datetime.datetime.now().isoformat(timespec="seconds")
    t_start = time.time()
    restarts0 = getattr(scorer, "restarts", 0) + (
        getattr(baseline[0], "restarts", 0) if baseline else 0)
    # for accuracy computation: track eval from the mover's perspective
    prev_eval_white = 0.0
    engine_cp_losses = []
    opponent_cp_losses = []

    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        engine_turn = board.turn == engine_color
        current_mover_is_white = (board.turn == chess.WHITE)  # captured before push
        t0 = time.time()
        rec = None
        if engine_turn:
            if sces:
                move, rec = sces.choose_move(board)
            else:
                engine, limit = baseline
                move = baseline_move(engine, limit, board, elo, game_token)
        else:
            move = maia_sample(board, elo)
        san = board.san(move)
        board.push(move)
        eval_pawns, eval_exp, mate_in = sf_eval_white(board)

        # centipawn loss for this move; cap at 1000 cp to avoid mate-jump spikes
        if current_mover_is_white:
            cp_loss = min(1000.0, max(0.0, (prev_eval_white - eval_pawns) * 100))
        else:
            cp_loss = min(1000.0, max(0.0, (eval_pawns - prev_eval_white) * 100))
        if engine_turn:
            engine_cp_losses.append(cp_loss)
        else:
            opponent_cp_losses.append(cp_loss)
        prev_eval_white = eval_pawns

        decision = rec["decision"] if rec else ("baseline" if engine_turn else "opponent")
        traps_played += decision == "trap_played"
        traps_rejected += decision == "trap_rejected"
        move_rows.append({
            "game_id": game_id, "phase": phase, "opponent_elo": elo,
            "ply": board.ply(), "move_number": (board.ply() + 1) // 2,
            "side": "white" if board.turn == chess.BLACK else "black",
            "player": ("cognimax" if sces else "baseline") if engine_turn else "maia",
            "move_uci": move.uci(), "move_san": san,
            "eval_after_pawns": round(eval_pawns, 2),
            "mate_in": mate_in,
            "eval_after_exp": round(eval_exp, 4),
            "decision": decision,
            "ev_chosen": rec["ev_chosen"] if rec else None,
            "ev_best_safe": rec["ev_best_safe"] if rec else None,
            "ev_best_trap": rec["ev_best_trap"] if rec else None,
            "trap_move_uci": rec["trap_move_uci"] if rec else "",
            "trap_move_san": rec["trap_move_san"] if rec else "",
            "trap_plan": rec["trap_plan"] if rec else "",
            "opponent_blunder_prob": rec["opponent_blunder_prob"] if rec else None,
            "chosen_blunder_prob": rec["chosen_blunder_prob"] if rec else None,
            "time_ms": round(1000 * (time.time() - t0)),
            "detail_json": json.dumps(rec["candidates"]) if rec and rec["candidates"] else "",
        })
        if on_ply:
            on_ply(game_id, board, eval_pawns)

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result, winner, termination = "1/2-1/2", "draw", "max_plies"
    else:
        result = outcome.result()
        termination = outcome.termination.name.lower()
        winner = ("draw" if outcome.winner is None
                  else "engine" if outcome.winner == engine_color else "opponent")

    def _acpl_to_acc(acpl):
        \"\"\"chess.com accuracy formula: 100 = perfect play, 0 = very poor.\"\"\"
        return round(max(0.0, min(100.0,
            103.1668 * _math.exp(-0.04354 * acpl) - 3.1669)), 1)

    engine_acpl = (round(sum(engine_cp_losses) / len(engine_cp_losses), 1)
                   if engine_cp_losses else None)
    opponent_acpl = (round(sum(opponent_cp_losses) / len(opponent_cp_losses), 1)
                     if opponent_cp_losses else None)

    start_ply = start_board.ply() if start_board is not None else 0
    game_plies = board.ply() - start_ply
    game_row = {
        "game_id": game_id, "phase": phase, "opponent_elo": elo,
        "engine_color": "white" if engine_color == chess.WHITE else "black",
        "result": result, "winner": winner,
        "num_moves": (game_plies + 1) // 2, "num_plies": game_plies,
        "termination": termination, "traps_played": traps_played,
        "traps_rejected": traps_rejected,
        "engine_restarts": getattr(scorer, "restarts", 0) + (
            getattr(baseline[0], "restarts", 0) if baseline else 0) - restarts0,
        "duration_sec": round(time.time() - t_start, 1),
        "started_at": started_at, "config_hash": CONFIG_HASH,
        "engine_acpl": engine_acpl, "opponent_acpl": opponent_acpl,
        "engine_accuracy": _acpl_to_acc(engine_acpl) if engine_acpl is not None else None,
        "opponent_accuracy": _acpl_to_acc(opponent_acpl) if opponent_acpl is not None else None,
        "opening_fen": start_board.fen() if start_board is not None else None,
        "opening_idx": opening_idx,
    }
    return game_row, move_rows, board


def validate_game_record(game_row, move_rows, board, start_board=None):
    \"\"\"Refuse to persist a corrupt game - bad data must never enter the
    dataset. Raises with a list of everything that is wrong.
    `start_board` is the opening position for paired games (None = initial).\"\"\"
    problems = []
    # Derive start_ply from the final board and move count — do NOT use
    # start_board.ply() because save_game_record reconstructs start_board
    # from a FEN string (no move stack, so .ply() == 0) while the actual
    # game board still carries the full stack.
    game_plies = len(move_rows)
    start_ply = board.ply() - game_plies
    if not move_rows or game_plies == 0:
        problems.append("empty game")
    if game_row["num_plies"] != game_plies:
        problems.append(f"num_plies {game_row['num_plies']} != {game_plies} move rows")
    expected_ply_nums = list(range(start_ply + 1, start_ply + game_plies + 1))
    if [r["ply"] for r in move_rows] != expected_ply_nums:
        problems.append("non-contiguous ply numbers")
    if game_row["result"] not in {"1-0", "0-1", "1/2-1/2"}:
        problems.append(f"bad result {game_row['result']!r}")
    replay = start_board.copy() if start_board is not None else chess.Board()
    try:
        for r in move_rows:
            replay.push_uci(r["move_uci"])
    except ValueError as exc:
        problems.append(f"illegal move in record: {exc}")
    else:
        if replay.board_fen() != board.board_fen():
            problems.append("recorded moves do not reproduce the final position")
    if problems:
        raise ValueError(f"{game_row['game_id']}: refusing to save corrupt "
                         f"game ({'; '.join(problems)})")


def save_game_record(game_row, move_rows, board, start_board=None):
    \"\"\"Validate, then append moves + PGN first and the results.csv row LAST:
    that row is the commit marker the resume logic trusts, so a crash mid-save
    leaves an uncommitted game that simply gets replayed, never a game that is
    marked done but missing its data. (Replays can leave stale uncommitted
    rows behind - the analysis loader deduplicates and drops them.)
    `start_board` is the opening position for paired games (None = initial).
    If not supplied, reconstructed from game_row['opening_fen'] when present.\"\"\"
    if start_board is None and game_row.get("opening_fen"):
        start_board = chess.Board(game_row["opening_fen"])
    validate_game_record(game_row, move_rows, board, start_board=start_board)
    append_csv(MOVES_CSV, MOVES_FIELDS, move_rows)

    engine_name = (f"Stockfish-d{CONTROL_DEPTH}" if game_row["phase"] == "baseline"
                   else "CogniMax-SCES")   # sweep arms are SCES variants too
    opponent_name = f"maia3-{game_row['opponent_elo']}"
    white = engine_name if game_row["engine_color"] == "white" else opponent_name
    black = opponent_name if game_row["engine_color"] == "white" else engine_name

    # For paired games build the PGN from a fresh board at the opening FEN so
    # the mainline contains ONLY the game moves.  Using from_board(board) would
    # include the 8 opening moves in the mainline but set FEN= to the position
    # AFTER those moves, making the PGN visitor replay them from an already-
    # advanced position → illegal-move assertion.
    if start_board is not None:
        pgn_board = chess.Board(start_board.fen())   # fresh from FEN, no stack
        for row in move_rows:
            pgn_board.push(chess.Move.from_uci(row["move_uci"]))
        game = chess.pgn.Game.from_board(pgn_board)
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = start_board.fen()
    else:
        game = chess.pgn.Game.from_board(board)
    game.headers.update({
        "Event": "CogniMax SCES Experiment", "Site": "Google Colab",
        "Date": game_row["started_at"][:10].replace("-", "."),
        "GameId": game_row["game_id"],
        "Round": game_row["game_id"].rsplit("g", 1)[-1],
        "White": white, "Black": black, "Result": game_row["result"],
        "OpponentElo": str(game_row["opponent_elo"]), "Phase": game_row["phase"],
        "Termination": game_row["termination"], "ConfigHash": CONFIG_HASH,
    })
    # Annotate game moves; for paired games the PGN already starts at the
    # opening position so no node-skipping is needed.
    node = game
    for row in move_rows:                 # annotate the mainline (post-opening)
        node = node.next()
        if node is None:
            break
        tag = ""
        if row["decision"] == "trap_played":
            tag = f" trap_played ev={row['ev_chosen']} blunder_p={row['opponent_blunder_prob']}"
            if row.get("trap_plan"):
                tag += f" plan: {row['trap_plan']}"
        elif row["decision"] == "trap_rejected":
            tag = f" trap_rejected({row['trap_move_san']}) ev_trap={row['ev_best_trap']} ev_safe={row['ev_best_safe']}"
        elif row["decision"] == "forced_mate":
            tag = " forced_mate"
        node.comment = f"[%eval {row['eval_after_pawns']}]{tag}"

    pgn_path = os.path.join(GAMES_DIR, f"{game_row['phase']}_elo{game_row['opponent_elo']}.pgn")
    with open(pgn_path, "a") as f:
        print(game, file=f, end="\\n\\n")

    append_csv(RESULTS_CSV, RESULTS_FIELDS, [game_row])   # commit marker, LAST

print("Harness ready.")
""")

# ---------------------------------------------------------------------------
# Paired opening suite (run5 only; reused across baseline and cognimax arms)
# ---------------------------------------------------------------------------

code("c_paired_openings", """\
# Generate or load the paired opening suite used by Run 5.
# Only executed when PAIRED=True; otherwise PAIRED_OPENINGS is left undefined.
import json
import os

import numpy as np

PAIRED_OPENINGS_FILE = os.path.join(RUN_DIR, "openings.json")
PAIRED_OPENING_PLIES = 8     # moves played before the engine takes over
PAIRED_EVAL_CP_LIMIT = 200   # reject positions with |eval| > 2 pawns (≈|WE−0.5|>0.20)


def _neutral_opponent_move(board, rng):
    \"\"\"Sample a random balanced move. Neutral (not Elo-conditioned) so
    openings work for both 600 and 1000 bands.\"\"\"
    legal = sorted(board.legal_moves, key=lambda m: m.uci())
    return legal[int(rng.integers(0, len(legal)))]


def gen_paired_openings():
    if os.path.exists(PAIRED_OPENINGS_FILE):
        raw = json.load(open(PAIRED_OPENINGS_FILE))
        if isinstance(raw, list) and len(raw) >= PAIRED_N_OPENINGS:
            print(f"Loaded {len(raw)} paired openings from {PAIRED_OPENINGS_FILE}")
            return raw
    suite, seen, audit = [], set(), []
    attempt = 0
    while len(suite) < PAIRED_N_OPENINGS:
        rng_local = np.random.default_rng(
            abs(hash((SEED, "paired_open", attempt))) % (2**32))
        board = chess.Board()
        line = []
        for _ in range(PAIRED_OPENING_PLIES):
            mv = _neutral_opponent_move(board, rng_local)
            line.append(mv.uci())
            board.push(mv)
            if board.is_game_over():
                break
        attempt += 1
        key = tuple(line[:4])     # diversity: first 4 moves must be unique
        if len(line) < PAIRED_OPENING_PLIES or key in seen:
            continue
        seen.add(key)
        info = scorer.analyse(board, chess.engine.Limit(depth=12))
        cp = info["score"].pov(chess.WHITE).score(mate_score=10000)
        rejected = cp is None or abs(cp) > PAIRED_EVAL_CP_LIMIT
        audit.append({"line": line, "fen": board.fen(), "eval_cp": cp,
                      "rejected": rejected})
        if rejected:
            continue
        suite.append({"opening_idx": len(suite), "line_uci": line,
                      "fen": board.fen(), "eval_cp": cp})
    with open(PAIRED_OPENINGS_FILE, "w") as f:
        json.dump(suite, f, indent=1)
    audit_path = os.path.join(RUN_DIR, "opening_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=1)
    print(f"Generated {len(suite)} paired openings ({attempt} attempts); "
          f"saved to {PAIRED_OPENINGS_FILE}")
    return suite


if PAIRED:
    PAIRED_OPENINGS = gen_paired_openings()
    print(f"Opening eval range: "
          f"{min(o['eval_cp'] for o in PAIRED_OPENINGS)} – "
          f"{max(o['eval_cp'] for o in PAIRED_OPENINGS)} cp")
else:
    PAIRED_OPENINGS = []
print("Paired openings ready.")
""")

# ---------------------------------------------------------------------------
# Lambda sweep setup (runs before the main run so both can execute together)
# ---------------------------------------------------------------------------

code("c_lambda_config", """\
# RISK_FACTOR sweep — sizing & arms. Runs in the same executor as the main
# experiment so the total wall time is the max of the two, not their sum.
LAMBDA_BANDS = ELO_BANDS
N_OPENINGS_LAMBDA = 3 if QUICK_MODE else 15  # paired openings per band
OPENING_PLIES = 6
OPENING_EVAL_WINDOW = 1.5                    # pawns; reject decided/mate starts
# ARM_CONFIG: full per-arm specification used by play_lambda_game().
# Keys: "lam" (None=control Stockfish), "predictor", "tiebreak", "opponent"
# predictor: "maia" | "uniform" | "stockfish_wdl"
# opponent:  "maia" | "stockfish_skill" | "lc0"
ARM_CONFIG = {
    "control":       {"lam": None,   "predictor": "maia", "tiebreak": True,  "opponent": "maia"},
    "cognimax_l-16": {"lam": -16.0,  "predictor": "maia", "tiebreak": True,  "opponent": "maia"},
    "cognimax_l+0":  {"lam": 0.0,    "predictor": "maia", "tiebreak": True,  "opponent": "maia"},
    "cognimax_l+16": {"lam": 16.0,   "predictor": "maia", "tiebreak": True,  "opponent": "maia"},
}
# Backward-compat alias — referenced by c_lambda_analysis and external scripts
ARM_LAMBDAS = {name: cfg["lam"] for name, cfg in ARM_CONFIG.items()}

LAMBDA_DIR = os.path.join(RUN_DIR, "lambda_sweep")
os.makedirs(LAMBDA_DIR, exist_ok=True)

LAMBDA_RESULTS_FIELDS = ["band", "opening_idx", "engine_color", "arm", "lam",
                         "result", "engine_score", "num_moves", "num_plies",
                         "termination", "eval_slope30", "traps_played",
                         "traps_rejected", "n_decisions", "mean_blunder_prob",
                         "duration_sec", "config_hash"]
LAMBDA_RESULTS_CSV = os.path.join(LAMBDA_DIR, "results.csv")


def load_lambda_done():
    if not os.path.exists(LAMBDA_RESULTS_CSV):
        return set()
    with open(LAMBDA_RESULTS_CSV) as f:
        return {(int(r["band"]), int(r["opening_idx"]), r["engine_color"], r["arm"])
                for r in csv.DictReader(f)}


print(f"Lambda sweep: {len(LAMBDA_BANDS)} bands x {N_OPENINGS_LAMBDA} openings x "
      f"2 colors x {len(ARM_LAMBDAS)} arms = "
      f"{len(LAMBDA_BANDS) * N_OPENINGS_LAMBDA * 2 * len(ARM_LAMBDAS)} games -> {LAMBDA_DIR}")
""")

code("c_lambda_openings", """\
# Shared paired opening suite per band (generate once, reuse across all arms).
import json

import numpy as np


def opponent_move(board, elo, rng):
    \"\"\"Sample maia3's policy with OUR seeded rng (reproducible pairing).\"\"\"
    dist = maia_policy(board, elo)
    moves, probs = zip(*dist)
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return moves[rng.choice(len(moves), p=probs)]


def gen_lambda_openings():
    openings_path = os.path.join(LAMBDA_DIR, "openings.json")
    if os.path.exists(openings_path):
        suites = {int(k): v for k, v in json.load(open(openings_path)).items()}
        if all(b in suites and len(suites[b]) >= N_OPENINGS_LAMBDA for b in LAMBDA_BANDS):
            return suites
    suites = {}
    for band in LAMBDA_BANDS:
        seen, suite, audit = set(), [], []
        attempt = 0
        while len(suite) < N_OPENINGS_LAMBDA:
            rng = np.random.default_rng(
                abs(hash((SEED, "lambda_open", band, attempt))) % (2**32))
            board = chess.Board()
            line = []
            for _ in range(OPENING_PLIES):
                mv = opponent_move(board, band, rng)
                line.append(mv.uci())
                board.push(mv)
                if board.is_game_over():
                    break
            attempt += 1
            key = tuple(line)
            if len(line) != OPENING_PLIES or key in seen:
                continue
            seen.add(key)
            info = scorer.analyse(board, chess.engine.Limit(depth=16))
            cp = info["score"].pov(chess.WHITE).score(mate_score=10000)
            rejected = cp is None or abs(cp) > OPENING_EVAL_WINDOW * 100
            audit.append({"line": line, "eval_cp": cp, "rejected": rejected})
            if rejected:
                continue
            suite.append(line)
        suites[band] = suite
        with open(os.path.join(LAMBDA_DIR, f"opening_audit_{band}.json"), "w") as f:
            json.dump(audit, f, indent=1)
    with open(openings_path, "w") as f:
        json.dump({str(k): v for k, v in suites.items()}, f, indent=1)
    return suites


LAMBDA_OPENINGS = gen_lambda_openings()
for band, suite in LAMBDA_OPENINGS.items():
    print(f"band {band}: {len(suite)} paired openings")
""")

code("c_lambda_run_fn", """\
# Lambda game functions — called from run_all() below.
import threading
import time as _time

_lambda_control_tls = threading.local()


def _tls_lambda_control(band):
    if not hasattr(_lambda_control_tls, "cache"):
        _lambda_control_tls.cache = {}
    if band not in _lambda_control_tls.cache:
        _lambda_control_tls.cache[band] = make_baseline_engine(band)
    return _lambda_control_tls.cache[band]


def play_lambda_game(band, opening_idx, opening_uci, engine_white, arm, control):
    board = chess.Board()
    for u in opening_uci:
        board.push(chess.Move.from_uci(u))
    rng = np.random.default_rng(
        abs(hash((SEED, "lambda", band, opening_idx, engine_white))) % (2**32))
    engine_color = chess.WHITE if engine_white else chess.BLACK
    cfg = ARM_CONFIG[arm]
    lam = cfg["lam"]
    sces = None
    if lam is not None:
        sces = SCESEngine(
            opponent_elo=band, lam=lam,
            predictor=cfg.get("predictor", "maia"),
            tiebreak=cfg.get("tiebreak", True),
        )
        sces.new_game()
    arm_opponent = cfg.get("opponent", "maia")
    game_token = object()
    decisions = []
    evals = [sf_eval_white(board)[1]]
    t0 = _time.time()
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if board.turn == engine_color:
            if sces:
                move, rec = sces.choose_move(board)
                decisions.append({"decision": rec["decision"],
                                  "blunder_prob": rec["chosen_blunder_prob"]})
            else:
                engine, limit = control
                move = baseline_move(engine, limit, board, band, game_token)
        else:
            if arm_opponent == "maia":
                move = opponent_move(board, band, rng)
            elif arm_opponent == "stockfish_skill":
                move = sl_opponent_move(board, band)
            elif arm_opponent == "lc0":
                move = lc0_opponent_move(board, band)
            else:
                raise ValueError(f"Unknown arm opponent: {arm_opponent!r}")
        board.push(move)
        evals.append(sf_eval_white(board)[1])

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result, termination = "1/2-1/2", "max_plies"
    else:
        result, termination = outcome.result(), outcome.termination.name.lower()

    score_white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    engine_score = score_white if engine_white else 1.0 - score_white

    ev = np.asarray(evals)
    ev_engine = ev if engine_white else 1.0 - ev
    horizon = min(len(ev_engine) - 1, 30)
    slope = (ev_engine[horizon] - ev_engine[0]) / max(horizon, 1)
    bps = [d["blunder_prob"] for d in decisions if d["blunder_prob"] is not None]

    return {
        "band": band, "opening_idx": opening_idx,
        "engine_color": "white" if engine_white else "black", "arm": arm,
        "lam": "" if lam is None else lam,
        "result": result, "engine_score": engine_score,
        "num_moves": (board.ply() + 1) // 2, "num_plies": board.ply(),
        "termination": termination, "eval_slope30": float(slope),
        "traps_played": sum(d["decision"] == "trap_played" for d in decisions),
        "traps_rejected": sum(d["decision"] == "trap_rejected" for d in decisions),
        "n_decisions": len(decisions),
        "mean_blunder_prob": float(np.mean(bps)) if bps else None,
        "duration_sec": round(_time.time() - t0, 1), "config_hash": CONFIG_HASH,
    }


def _play_lambda_cell(args):
    band, oi, white, arm = args
    return play_lambda_game(
        band, oi, LAMBDA_OPENINGS[band][oi], white, arm,
        _tls_lambda_control(band))


print("Lambda runner ready.")
""")

code("c_run", """\
# THE RUN — main experiment + RISK_FACTOR sweep in one parallel executor.
# Safe to interrupt and re-run: finished games are always skipped.
# Both experiment sets write to their own CSVs; results are resumable.
import concurrent.futures
import threading
import time

import psutil
from tqdm.auto import tqdm

_SAVE_LOCK = threading.Lock()   # serialises all CSV / PGN writes
# Auto-tune parallelism: maia3 is serialized (GPU), so running more games
# than CPUs is fine — other games do Stockfish work while one waits for maia3.
# Cap at 12 to avoid too many idle Stockfish processes; floor at 4 for speed.
# Also cap by available RAM: each slot can hold up to 3 live Stockfish
# processes (scorer + control + candidate engines, Hash=256MB each) plus
# process overhead, so budget ~1GB/slot and leave 3GB headroom for the rest
# of the desktop.
_CPU_COUNT = os.cpu_count() or 2
_AVAIL_GB = psutil.virtual_memory().available / (1024 ** 3)
_MEM_SLOTS = max(1, int((_AVAIL_GB - 3) // 1))
N_PARALLEL_GAMES = max(4, min(12, _CPU_COUNT, _MEM_SLOTS))
print(f"CPU cores: {_CPU_COUNT}  Available RAM: {_AVAIL_GB:.1f} GiB  "
      f"Parallel games: {N_PARALLEL_GAMES}")

_baseline_tls = threading.local()


def _tls_baseline(band):
    \"\"\"One cached control engine per thread, not one per (thread, band) -
    caching by band alone never released old engines when a thread moved to
    a new band, so a long multi-band run accumulated one Stockfish process
    per band per thread instead of one per thread.\"\"\"
    if getattr(_baseline_tls, "band", None) != band:
        old = getattr(_baseline_tls, "engine", None)
        if old is not None:
            old[0].quit()
        _baseline_tls.engine = make_baseline_engine(band)
        _baseline_tls.band = band
    return _baseline_tls.engine


def _play_main_game(args):
    if len(args) == 3:
        phase, band, i = args
        opening_info = None
    else:
        phase, band, i, opening_info = args
    baseline = _tls_baseline(band) if phase == "baseline" else None
    start_board, opening_idx = None, None
    if opening_info is not None:
        start_board = chess.Board()
        for uci in opening_info["line_uci"]:
            start_board.push(chess.Move.from_uci(uci))
        opening_idx = opening_info["opening_idx"]
    return play_game(phase, band, i, baseline, on_ply=None,
                     start_board=start_board, opening_idx=opening_idx)


def run_match(bands=None, phases=None, games=None):
    \"\"\"Run a subset of main-experiment games only (useful for quick tests).\"\"\"
    bands = ELO_BANDS if bands is None else bands
    phases = PHASES if phases is None else phases
    games = GAMES_PER_CONDITION if games is None else games
    done = load_completed_ids()
    todo = [(ph, b, i) for b in bands for ph in phases for i in range(games)
            if f"{ph}_e{b}_g{i:03d}" not in done]
    print(f"run_match: {len(done)} done, {len(todo)} remaining.")
    pbar = tqdm(total=len(todo), unit="game")
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=N_PARALLEL_GAMES) as ex:
        futs = {ex.submit(_play_main_game, a): a for a in todo}
        for fut in concurrent.futures.as_completed(futs):
            phase, band, i = futs[fut]
            game_id = f"{phase}_e{band}_g{i:03d}"
            try:
                game_row, move_rows, board = fut.result()
                with _SAVE_LOCK:
                    save_game_record(game_row, move_rows, board)
                log.info("game [%s] done: %s in %d plies", game_id,
                         game_row["result"], game_row["num_plies"])
            except Exception as exc:
                failed.append(game_id)
                log.warning("game [%s] failed: %r", game_id, exc)
            pbar.update(1)
            pbar.set_postfix_str(game_id)
    pbar.close()
    if failed:
        log.error("%d game(s) failed (re-run to retry): %s",
                  len(failed), ", ".join(failed))
    print("run_match done. Data in", RUN_DIR)


def run_all():
    \"\"\"Run main experiment + RISK_FACTOR sweep games in one shared executor.
    The two experiment types write to separate CSVs but run concurrently.
    When PAIRED=True, each game_idx maps to a fixed opening (idx//2) so both
    arms play the same opening FEN for fair paired comparison.\"\"\"
    done_main = load_completed_ids()
    done_lambda = load_lambda_done()

    if PAIRED:
        # Paired design: game_idx i → opening PAIRED_OPENINGS[i//2], White if i%2==0
        main_todo = [(phase, band, i, PAIRED_OPENINGS[i // 2])
                     for band in ELO_BANDS
                     for i in range(GAMES_PER_CONDITION)
                     for phase in PHASES
                     if f"{phase}_e{band}_g{i:03d}" not in done_main]
    else:
        main_todo = [(phase, band, i)
                     for band in ELO_BANDS for phase in PHASES for i in range(GAMES_PER_CONDITION)
                     if f"{phase}_e{band}_g{i:03d}" not in done_main]
    lambda_todo = [(band, oi, white, arm)
                   for band in LAMBDA_BANDS
                   for oi in range(N_OPENINGS_LAMBDA)
                   for white in (True, False)
                   for arm in ARM_LAMBDAS
                   if (band, oi, "white" if white else "black", arm) not in done_lambda]

    total_prev = len(done_main) + len(done_lambda)
    total_new = len(main_todo) + len(lambda_todo)
    total_all = (len(ELO_BANDS) * len(PHASES) * GAMES_PER_CONDITION
                 + len(LAMBDA_BANDS) * N_OPENINGS_LAMBDA * 2 * len(ARM_LAMBDAS))
    print(f"Resume check: {total_prev} of {total_all} games done; "
          f"{len(main_todo)} main + {len(lambda_todo)} lambda remaining.")

    pbar = tqdm(total=total_new, unit="game")
    failed = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=N_PARALLEL_GAMES) as ex:
        futs = {}
        for a in main_todo:
            futs[ex.submit(_play_main_game, a)] = ("main", a)
        for a in lambda_todo:
            futs[ex.submit(_play_lambda_cell, a)] = ("lambda", a)

        for fut in concurrent.futures.as_completed(futs):
            kind, args = futs[fut]
            try:
                if kind == "main":
                    phase, band, i = args[0], args[1], args[2]
                    game_id = f"{phase}_e{band}_g{i:03d}"
                    game_row, move_rows, board = fut.result()
                    with _SAVE_LOCK:
                        save_game_record(game_row, move_rows, board)
                    log.info("main [%s]: %s - %s (%s) in %d plies",
                             game_id, game_row["result"], game_row["winner"],
                             game_row["termination"], game_row["num_plies"])
                else:
                    band, oi, white, arm = args
                    row = fut.result()
                    with _SAVE_LOCK:
                        append_csv(LAMBDA_RESULTS_CSV, LAMBDA_RESULTS_FIELDS, [row])
                    log.info("lambda [band=%d oi=%d %s %s]: %s %.3f",
                             band, oi, "white" if white else "black", arm,
                             row["result"], row["eval_slope30"])
            except Exception as exc:
                failed.append((kind, str(args)[:60], str(exc)[:80]))
                log.warning("%s game failed: %r", kind, exc)
            pbar.update(1)
    pbar.close()

    if failed:
        log.error("%d game(s) failed (re-run to retry): %s",
                  len(failed), "; ".join(f"{k}:{a}" for k, a, _ in failed[:5]))
    log.info("run_all finished: %d previously done + %d this session (%d failed)",
             total_prev, total_new - len(failed), len(failed))
    print(f"\\nRun complete. Main data: {RUN_DIR}  Lambda data: {LAMBDA_DIR}")


run_all()
# Tip: run a single condition only -> run_match(bands=[600], games=3)
""")

code("c_status", """\
# Status - run this anytime to see how far the dataset has progressed.
import os
import pandas as pd

if os.path.exists(RESULTS_CSV):
    df = pd.read_csv(RESULTS_CSV).drop_duplicates("game_id", keep="last")
    pivot = df.pivot_table(index="opponent_elo", columns="phase",
                           values="game_id", aggfunc="count").fillna(0).astype(int)
    print(f"Saved games per condition (target {GAMES_PER_CONDITION}):")
    display(pivot)
else:
    print("No games saved yet - run the loop cell above.")
""")

# ===========================================================================
md("s05_analysis", """\
## 05 — Results & dataset

Schema reminder (full details in `plan.md`):
- `results.csv` — game level: who won, how long, traps used. The unit of statistical analysis.
- `moves.csv` — move level: eval after every half-move, decision type, EVs, blunder probabilities, full candidate tables (`detail_json`).
- `games/*.pgn` — replayable, annotated game records.

All analysis goes through `load_clean_dataset()`, which enforces integrity first: `results.csv` rows are the commit markers, so duplicate or orphaned move rows left by an interrupted save are dropped, and any game whose move rows disagree with its committed ply count is excluded and reported. Corrupt records are never analysis input.

Below: win-rate / game-length tables, the **Exploitative Advantage Curve** (the proposal's headline chart — CogniMax's win rate minus the baseline's, per opponent Elo), and a plain-language summary. Error bars are Wilson 95% confidence intervals; with `QUICK_MODE`'s 10 games they are wide — the full 100-game run is what tightens them.
""")

code("c_tables", """\
import json

import numpy as np
import pandas as pd


def wilson95(k, n):
    \"\"\"Wilson score 95% CI for a proportion - the standard interval for
    win rates at small n (plain normal approximation misbehaves near 0/1).\"\"\"
    if n == 0:
        return (np.nan, np.nan)
    z = 1.959964
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    # clamp so the interval always contains p itself: at p=0/1 floating-point
    # can put the bound a hair inside p, which breaks error-bar plotting
    return (max(0.0, min(center - half, p)), min(1.0, max(center + half, p)))


def load_clean_dataset(verbose=True):
    \"\"\"Load results + moves with integrity enforcement. results.csv rows are
    the commit markers, so anything inconsistent with them is an artifact of
    an interrupted save, never analysis input:
    - duplicate game_ids / (game_id, ply) rows: keep the newest (the replay
      that actually committed)
    - move rows whose game never committed: dropped
    - games whose move rows disagree with their committed ply count:
      EXCLUDED and reported loudly - corrupt records are not data\"\"\"
    results = pd.read_csv(RESULTS_CSV).drop_duplicates("game_id", keep="last")
    moves = pd.read_csv(MOVES_CSV).drop_duplicates(["game_id", "ply"], keep="last")
    orphan = ~moves["game_id"].isin(results["game_id"])
    if orphan.any() and verbose:
        print(f"integrity: dropped {orphan.sum()} move rows from uncommitted games")
    moves = moves[~orphan]
    counts = moves.groupby("game_id").size()
    bad_mask = results["num_plies"].values != counts.reindex(results["game_id"]).values
    if bad_mask.any():
        bad_ids = list(results.loc[bad_mask, "game_id"])
        print(f"integrity: EXCLUDED {len(bad_ids)} corrupt game(s): {', '.join(bad_ids)}")
        results = results[~bad_mask]
        moves = moves[~moves["game_id"].isin(bad_ids)]
    if verbose:
        print(f"integrity: {len(results)} games, {len(moves)} move rows clean")
    return results.reset_index(drop=True), moves.reset_index(drop=True)


results_df, moves_df = load_clean_dataset()
df = results_df

def condition_stats(g):
    n = len(g)
    wins = (g["winner"] == "engine").sum()
    draws = (g["winner"] == "draw").sum()
    win_moves = g.loc[g["winner"] == "engine", "num_moves"]
    lo, hi = wilson95(wins, n)
    return pd.Series({
        "games": n,
        "wins": wins, "draws": draws, "losses": n - wins - draws,
        "win_rate": wins / n, "win_lo95": lo, "win_hi95": hi,
        "score": (wins + 0.5 * draws) / n,
        "avg_moves_to_win": win_moves.mean() if len(win_moves) else np.nan,
        "traps_played": g["traps_played"].sum(),
        "traps_rejected": g["traps_rejected"].sum(),
    })

stats = (df.groupby(["phase", "opponent_elo"])
           .apply(condition_stats, include_groups=False)
           .reset_index())
display(stats.round(3))


def compute_trap_stats(moves):
    \"\"\"Per-band trap science from move-level data (CogniMax moves only).
    - rates are per 100 decision points (raw counts mislead: game lengths
      differ across bands, so the DENOMINATOR differs)
    - STRICT success = the opponent played the ANTICIPATED error (the
      highest-probability losing reply, the one in the trap plan)
    - ANY success = the opponent played any reply the engine scored above
      the safe line. Weak opponents err against everything, so 'any' can
      succeed by accident; the hypothesis about traps is about STRICT.
    - pred_blunder_p = how exploitable the engine BELIEVED the opponent was\"\"\"
    import json as _json
    rows = []
    for gid, g in moves.sort_values(["game_id", "ply"]).groupby("game_id"):
        g = g.reset_index(drop=True)
        for i, row in g.iterrows():
            if row["player"] != "cognimax":
                continue
            entry = {"opponent_elo": row["opponent_elo"], "decision": row["decision"],
                     "chosen_bp": row.get("chosen_blunder_prob"),
                     "pred_bp": row.get("opponent_blunder_prob"),
                     "fell_any": None, "hit_anticipated": None}
            if row["decision"] == "trap_played" and i + 1 < len(g) and isinstance(row["detail_json"], str):
                cands = _json.loads(row["detail_json"])
                chosen = next((c for c in cands if c["move"] == row["move_uci"]), None)
                if chosen:
                    safe_obj = max(c["obj"] for c in cands)
                    blunders = [x for x in chosen["replies"] if x["value"] > safe_obj]
                    hook = max(blunders, key=lambda x: x["p"])["move"] if blunders else None
                    actual = g.iloc[i + 1]["move_uci"]
                    reply = next((x for x in chosen["replies"] if x["move"] == actual), None)
                    entry["fell_any"] = bool(reply and reply["value"] > safe_obj)
                    entry["hit_anticipated"] = bool(hook and actual == hook)
            rows.append(entry)
    d = pd.DataFrame(rows)
    out = []
    for elo, g in d.groupby("opponent_elo"):
        n = len(g)
        played = (g.decision == "trap_played").sum()
        rejected = (g.decision == "trap_rejected").sum()
        f = g[g.fell_any.notna()]
        out.append({
            "opponent_elo": elo, "decisions": n,
            "traps_played": played, "traps_rejected": rejected,
            "played_per100": 100 * played / n if n else np.nan,
            "considered_per100": 100 * (played + rejected) / n if n else np.nan,
            "success_strict_rate": f.hit_anticipated.mean() if len(f) else np.nan,
            "success_any_rate": f.fell_any.mean() if len(f) else np.nan,
            "pred_blunder_p_played": g.loc[g.decision == "trap_played", "pred_bp"].mean(),
            "chosen_blunder_p_all": g["chosen_bp"].mean(),
        })
    return pd.DataFrame(out)


def compute_pressure_stats(results, moves):
    \"\"\"The compound effect: how often does the opponent lose >= 0.10
    win-expectation in a single reply, per 100 of their moves? CogniMax's
    speed advantage is mediated by this induced error rate even on moves
    that never qualify as formal traps.\"\"\"
    info = results.set_index("game_id")
    rows = []
    for gid, g in moves.sort_values(["game_id", "ply"]).groupby("game_id"):
        if gid not in info.index:
            continue
        meta = info.loc[gid]
        eng_white = meta["engine_color"] == "white"
        prev, opp_moves, errors = 0.5, 0, 0
        for row in g.itertuples():
            exp_eng = row.eval_after_exp if eng_white else 1 - row.eval_after_exp
            if row.player == "maia":
                opp_moves += 1
                if exp_eng - prev >= 0.10:
                    errors += 1
            prev = exp_eng
        rows.append({"phase": meta["phase"], "opponent_elo": meta["opponent_elo"],
                     "opp_moves": opp_moves, "errors": errors})
    d = pd.DataFrame(rows).groupby(["phase", "opponent_elo"]).sum().reset_index()
    d["errors_per100"] = 100 * d["errors"] / d["opp_moves"]
    return d


trap_stats = compute_trap_stats(moves_df[moves_df.player == "cognimax"])
print("\\nTrap science per band (rates, not raw counts - see docstring):")
display(trap_stats.round(3))

pressure_stats = compute_pressure_stats(results_df, moves_df)
print("\\nInduced pressure: opponent errors (>=0.10 expectation loss) per 100 "
      "of their moves.\\nThis is the mechanism behind faster wins even when "
      "no formal trap is on the board:")
display(pressure_stats.pivot(index="opponent_elo", columns="phase",
                             values="errors_per100").round(1))


# ---- hypothesis tests -------------------------------------------------------
from scipy import stats as _st


def cliffs_delta(a, b):
    \"\"\"Cliff's delta effect size: P(a < b) - P(a > b), in [-1, 1].
    Negative = group a tends to be smaller (here: CogniMax wins in fewer
    moves than the control). |0.147| small, |0.33| medium, |0.474| large.\"\"\"
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return np.nan
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (lt - gt) / (len(a) * len(b))


def compute_speed_tests(results):
    \"\"\"H1 per band: are CogniMax's wins shorter than the control's?
    Mann-Whitney U (one-sided, nonparametric - move counts are not normal)
    plus Cliff's delta. Won games only; a band needs wins on both sides.\"\"\"
    rows = []
    for elo in sorted(results["opponent_elo"].unique()):
        cm = results[(results.phase == "cognimax") & (results.opponent_elo == elo)
                     & (results.winner == "engine")]["num_moves"]
        ct = results[(results.phase == "baseline") & (results.opponent_elo == elo)
                     & (results.winner == "engine")]["num_moves"]
        row = {"opponent_elo": elo, "n_cognimax_wins": len(cm), "n_control_wins": len(ct),
               "cognimax_median": cm.median() if len(cm) else np.nan,
               "control_median": ct.median() if len(ct) else np.nan,
               "U": np.nan, "p_value": np.nan, "cliffs_delta": np.nan}
        if len(cm) >= 2 and len(ct) >= 2:
            u, p = _st.mannwhitneyu(cm, ct, alternative="less")
            row.update(U=u, p_value=p, cliffs_delta=cliffs_delta(cm, ct))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_trend_tests(cm_moves):
    \"\"\"H2/H3 trends across the rating axis, on individual events rather
    than band aggregates (8 aggregate points would be underpowered).
    Spearman rank correlation; expected sign is negative for all three.\"\"\"
    import json as _json
    out = {}
    d = cm_moves[cm_moves.decision.isin(
        ["trap_played", "trap_rejected", "safe", "forced_mate"])]
    if len(d) >= 10:
        rho, p = _st.spearmanr(d["opponent_elo"], (d["decision"] == "trap_played"))
        if np.isfinite(rho):
            out["h2_trap_rate_vs_elo"] = {"spearman_rho": float(rho),
                                          "p_value": float(p), "n": int(len(d))}
    events = []
    for gid, g in cm_moves.sort_values(["game_id", "ply"]).groupby("game_id"):
        g = g.reset_index(drop=True)
        for i, row in g.iterrows():
            if row["decision"] != "trap_played" or i + 1 >= len(g):
                continue
            if not isinstance(row["detail_json"], str) or not row["detail_json"]:
                continue
            cands = _json.loads(row["detail_json"])
            chosen = next((c for c in cands if c["move"] == row["move_uci"]), None)
            if not chosen:
                continue
            safe_obj = max(c["obj"] for c in cands)
            blunders = [x for x in chosen["replies"] if x["value"] > safe_obj]
            hook = max(blunders, key=lambda x: x["p"])["move"] if blunders else None
            actual = g.iloc[i + 1]["move_uci"]
            reply = next((x for x in chosen["replies"] if x["move"] == actual), None)
            events.append({"elo": row["opponent_elo"],
                           "hit": bool(hook and actual == hook),
                           "fell": bool(reply and reply["value"] > safe_obj),
                           "pred": row.get("opponent_blunder_prob")})
    ev = pd.DataFrame(events)
    if len(ev) >= 8:
        for col, name in [("hit", "h3_anticipated_error_vs_elo"),
                          ("fell", "h3_any_error_vs_elo")]:
            rho, p = _st.spearmanr(ev["elo"], ev[col])
            if np.isfinite(rho):
                out[name] = {"spearman_rho": float(rho), "p_value": float(p),
                             "n": int(len(ev))}
        pe = ev.dropna(subset=["pred"])
        if len(pe) >= 8:
            rho, p = _st.spearmanr(pe["elo"], pe["pred"])
            if np.isfinite(rho):
                out["h3_predicted_error_vs_elo"] = {"spearman_rho": float(rho),
                                                    "p_value": float(p),
                                                    "n": int(len(pe))}
    return out


speed_tests = compute_speed_tests(results_df)
trend_tests = compute_trend_tests(moves_df[moves_df.player == "cognimax"])
print("\\nH1 - moves to win, CogniMax vs matched control (Mann-Whitney U, one-sided):")
display(speed_tests.round(4))
print("Trend tests (Spearman, individual events):", json.dumps(
    {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}
     for k, v in trend_tests.items()}, indent=2))
""")

code("c_curve", """\
# The headline figure: 4 panels, one per hypothesis facet.
import os
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
(ax1, ax2), (ax3, ax4) = axes
colors = {"baseline": "#8a7d66", "cognimax": "#b6442c"}
labels = {"baseline": "Stockfish (matched depth)", "cognimax": "CogniMax SCES"}

# (1) win rate with Wilson 95% CI
for phase in PHASES:
    s = stats[stats["phase"] == phase].sort_values("opponent_elo")
    err = 100 * np.clip(np.vstack([s["win_rate"] - s["win_lo95"],
                                   s["win_hi95"] - s["win_rate"]]), 0, None)
    ax1.errorbar(s["opponent_elo"], 100 * s["win_rate"], yerr=err, marker="o",
                 capsize=3, label=labels[phase], color=colors[phase])
ax1.set_xlabel("Opponent Elo (maia3)"); ax1.set_ylabel("Win rate (%)")
ax1.set_title("Win rate (95% CI) - expected to saturate for both")
ax1.set_ylim(-4, 104); ax1.legend(); ax1.grid(alpha=0.3)

# (2) moves to win: EVERY won game as a dot + the mean line (H1: speed)
for phase in PHASES:
    won = df[(df.phase == phase) & (df.winner == "engine")]
    jitter = rng.uniform(-28, 28, len(won))
    ax2.scatter(won["opponent_elo"] + jitter, won["num_moves"], s=18, alpha=0.55,
                color=colors[phase], label=f"{labels[phase]} (per game)")
    s = stats[stats["phase"] == phase].sort_values("opponent_elo")
    ax2.plot(s["opponent_elo"], s["avg_moves_to_win"], marker="s", lw=2,
             color=colors[phase])
ax2.set_xlabel("Opponent Elo (maia3)"); ax2.set_ylabel("Moves to win")
ax2.set_title("H1 - speed of victory, every game shown (lower = faster)")
ax2.legend(); ax2.grid(alpha=0.3)

# (3) trap usage RATE per 100 decisions (H2) - rates, not raw counts
ts = trap_stats.sort_values("opponent_elo")
w = 55
ax3.bar(ts["opponent_elo"] - w / 2, ts["played_per100"], width=w,
        color="#b6442c", label="played / 100 decisions")
ax3.bar(ts["opponent_elo"] + w / 2, ts["considered_per100"], width=w,
        color="#8a6d9e", label="considered / 100 decisions")
ax3.set_xlabel("Opponent Elo (maia3)"); ax3.set_ylabel("Rate per 100 decisions")
ax3.set_title("H2 - trap usage rate (CogniMax)")
ax3.legend(); ax3.grid(alpha=0.3, axis="y")

# (4) trap success: measured (strict and any) vs predicted (H3)
ax4.plot(ts["opponent_elo"], 100 * ts["success_strict_rate"], marker="o",
         color="#b6442c", label="anticipated error played (strict, %)")
ax4.plot(ts["opponent_elo"], 100 * ts["success_any_rate"], marker="D",
         ls="-.", color="#8a6d9e", label="any losing reply (%)")
ax4.plot(ts["opponent_elo"], 100 * ts["pred_blunder_p_played"], marker="s",
         ls="--", color="#1f5673", label="predicted error probability, played traps (%)")
ax4.plot(ts["opponent_elo"], 100 * ts["chosen_blunder_p_all"], marker="^",
         ls=":", color="#4a7c59", label="mean error probability, all chosen moves (%)")
ax4.set_xlabel("Opponent Elo (maia3)"); ax4.set_ylabel("%")
ax4.set_title("H3 - trap effectiveness declines with opponent rating")
ax4.set_ylim(-4, 104); ax4.legend(); ax4.grid(alpha=0.3)

fig.suptitle(f"CogniMax SCES vs matched-depth Stockfish - run '{RUN_ID}'",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(RUN_DIR, "advantage_curve.png"), dpi=150)
plt.show()
print("Saved", os.path.join(RUN_DIR, "advantage_curve.png"))
""")

code("c_summary", """\
# Plain-language summary + summary.json for the record.
import json
import os
import platform

import chess as _chess

try:
    import torch as _torch
    _torch_version = _torch.__version__
except ImportError:
    _torch_version = "unavailable"


def _clean_row(series):
    return {k: (None if v != v else round(float(v), 4)) for k, v in series.items()}


summary = {
    "run_id": RUN_ID, "config_hash": CONFIG_HASH,
    "versions": {   # reproducibility metadata
        "python": platform.python_version(),
        "python_chess": _chess.__version__,
        "torch": _torch_version,
        "stockfish": os.path.basename(STOCKFISH_PATH),
        "maia_model": MAIA_MODEL,
        "seed": SEED,
    },
    "conditions": [],
    "trap_stats": json.loads(trap_stats.to_json(orient="records")),
    "pressure_stats": json.loads(pressure_stats.to_json(orient="records")),
    "speed_tests": json.loads(speed_tests.to_json(orient="records")),
    "trend_tests": trend_tests,
}
print(f"=== CogniMax run '{RUN_ID}' - summary ===\\n")
for band in sorted(stats["opponent_elo"].unique()):
    row_b = stats[(stats.phase == "baseline") & (stats.opponent_elo == band)]
    row_c = stats[(stats.phase == "cognimax") & (stats.opponent_elo == band)]
    if row_b.empty or row_c.empty:
        continue
    b, c = row_b.iloc[0], row_c.iloc[0]
    line = (f"vs {band} Elo: CogniMax won {c.win_rate:.0%} "
            f"(95% CI {c.win_lo95:.0%}-{c.win_hi95:.0%}, n={int(c.games)}); "
            f"matched Stockfish won {b.win_rate:.0%}. ")
    if c.avg_moves_to_win == c.avg_moves_to_win and b.avg_moves_to_win == b.avg_moves_to_win:
        diff = b.avg_moves_to_win - c.avg_moves_to_win
        line += (f"H1 speed: wins in {c.avg_moves_to_win:.0f} moves versus the "
                 f"control's {b.avg_moves_to_win:.0f} "
                 f"({'faster by ' + format(diff, '.0f') if diff > 0 else 'not faster'}")
        st_row = speed_tests[speed_tests.opponent_elo == band]
        if len(st_row) and st_row.iloc[0].p_value == st_row.iloc[0].p_value:
            line += (f"; p = {st_row.iloc[0].p_value:.4f}, "
                     f"Cliff's delta = {st_row.iloc[0].cliffs_delta:.2f}")
        line += "). "
    t = trap_stats[trap_stats.opponent_elo == band]
    if len(t):
        t = t.iloc[0]
        line += f"Traps: {t.played_per100:.1f} played per 100 decisions"
        if t.success_strict_rate == t.success_strict_rate:
            line += (f"; anticipated error played {t.success_strict_rate:.0%}, "
                     f"any losing reply {t.success_any_rate:.0%}.")
        else:
            line += "."
    p = pressure_stats[pressure_stats.opponent_elo == band]
    if len(p) == 2:
        pc = p[p.phase == "cognimax"].iloc[0].errors_per100
        pb = p[p.phase == "baseline"].iloc[0].errors_per100
        line += (f" Induced errors: {pc:.1f} per 100 opponent moves "
                 f"(control {pb:.1f}).")
    print(line)
    summary["conditions"].append({
        "opponent_elo": int(band),
        "baseline": _clean_row(b.drop("phase")),
        "cognimax": _clean_row(c.drop("phase")),
    })

if trend_tests:
    print("\\nTrend tests (Spearman rank correlation; the hypotheses predict "
          "negative coefficients):")
    for name, t in trend_tests.items():
        print(f"  {name}: rho = {t['spearman_rho']:+.3f}, "
              f"p = {t['p_value']:.4f}, n = {t['n']}")

with open(os.path.join(RUN_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\\nsummary.json written. Hypothesis checks: H1 - CogniMax wins in fewer "
      "moves, most clearly at low Elo; H2 - trap usage rate declines as opponent "
      "Elo rises; H3 - trap success and predicted error probability decline as "
      "opponent Elo rises.")
""")

# ===========================================================================
md("s07_lambda", """\
## 06 — RISK_FACTOR sweep results

The RISK_FACTOR sweep ran concurrently with the main experiment (see section 04). Below are the analysis results: win rate / eval-slope30 by band and arm, paired Wilcoxon tests against the control, the Exploitative Advantage Curve trend (Kendall's tau over all 8 bands), and the summary figure.
""")

code("c_lambda_analysis", """\
# Lambda sweep analysis: win rate, moves-to-win, trap usage, and the paired
# floor-effect-free Exploitative Advantage Curve (eval-slope30 vs control).
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as _st

lam_df = pd.read_csv(LAMBDA_RESULTS_CSV)
ARMS_CM = ["cognimax_l-16", "cognimax_l+0", "cognimax_l+16"]

print("=== Win rate / score by band x arm ===")
display(lam_df.groupby(["band", "arm"]).engine_score.agg(["count", "mean"]).round(3))

print("\\n=== Moves-to-win (won games only) ===")
won = lam_df[lam_df.engine_score == 1.0]
display(won.groupby(["band", "arm"]).num_moves.agg(["count", "mean", "median"]).round(2))

print("\\n=== Eval-slope30 - win-expectation gained per ply, first 30 plies "
      "(floor-effect-free) ===")
display(lam_df.groupby(["band", "arm"]).eval_slope30.agg(["mean", "std"]).round(4))

print("\\n=== Trap usage per 100 decisions (CogniMax arms only) ===")
trap = (lam_df[lam_df.arm.isin(ARMS_CM)]
        .groupby(["band", "arm"])
        .apply(lambda g: pd.Series({
            "played_per100": 100 * g.traps_played.sum() / g.n_decisions.sum(),
            "rejected_per100": 100 * g.traps_rejected.sum() / g.n_decisions.sum()}),
               include_groups=False))
display(trap.round(2))

# ---- paired comparison vs control, per band x arm --------------------------
print("\\n=== Paired delta vs control (eval-slope30; Wilcoxon signed-rank, "
      "Holm-corrected across all band x arm tests) ===")
paired_rows = []
for band in LAMBDA_BANDS:
    ctrl = (lam_df[(lam_df.band == band) & (lam_df.arm == "control")]
            .set_index(["opening_idx", "engine_color"]))
    for arm in ARMS_CM:
        cm = (lam_df[(lam_df.band == band) & (lam_df.arm == arm)]
              .set_index(["opening_idx", "engine_color"]))
        idx = ctrl.index.intersection(cm.index)
        delta = cm.loc[idx, "eval_slope30"] - ctrl.loc[idx, "eval_slope30"]
        n, sd = len(delta), delta.std()
        p = _st.wilcoxon(delta)[1] if n >= 5 and sd > 0 else np.nan
        # paired effect size: mean delta in units of its own SD (Cohen's d
        # for matched pairs) - lets small-vs-large effects be compared across
        # bands even where the significance test is underpowered
        effect = delta.mean() / sd if n >= 2 and sd > 0 else np.nan
        paired_rows.append({"band": band, "arm": arm, "n_pairs": n,
                            "mean_delta_slope": delta.mean(),
                            "effect_size": effect, "wilcoxon_p": p})
paired_df = pd.DataFrame(paired_rows)

# Holm-Bonferroni correction across all band x arm comparisons (24 tests at
# full size) - controls the family-wise error rate for the whole sweep.
mask = paired_df["wilcoxon_p"].notna()
ps = paired_df.loc[mask, "wilcoxon_p"].sort_values()
adj, m, running = {}, len(ps), 0.0
for rank, (idx, p) in enumerate(ps.items()):
    running = max(running, min(1.0, (m - rank) * p))
    adj[idx] = running
paired_df["p_holm"] = paired_df.index.map(adj.get)
display(paired_df.round(4))

# ---- Exploitative Advantage Curve trend across bands ------------------------
print("\\n=== Advantage curve trend (Kendall tau of paired delta-slope vs Elo "
      "band) ===")
trend_rows = []
for arm in ARMS_CM:
    sub = paired_df[paired_df.arm == arm].sort_values("band")
    if len(sub) >= 3:
        tau, p = _st.kendalltau(sub["band"], sub["mean_delta_slope"])
        trend_rows.append({"arm": arm, "kendall_tau": tau, "p_value": p})
trend_df = pd.DataFrame(trend_rows)
display(trend_df.round(4))

# ---- figure ------------------------------------------------------------------
lam_style = {"cognimax_l-16": ("#1f5673", "o", "lambda=-16 (cautious)"),
              "cognimax_l+0": ("#4a7c59", "s", "lambda=0 (default)"),
              "cognimax_l+16": ("#b6442c", "^", "lambda=+16 (aggressive)")}

fig, (axL, axM, axR) = plt.subplots(1, 3, figsize=(18, 4.5))

ctrl_means = lam_df[lam_df.arm == "control"].groupby("band").num_moves.mean()
axL.plot(LAMBDA_BANDS, [ctrl_means[b] for b in LAMBDA_BANDS], marker="x",
         color="#8a7d66", ls="--", label="Stockfish control (matched depth)")
for arm, (color, marker, label) in lam_style.items():
    means = lam_df[lam_df.arm == arm].groupby("band").num_moves.mean()
    axL.plot(LAMBDA_BANDS, [means.get(b, np.nan) for b in LAMBDA_BANDS],
             marker=marker, color=color, label=label)
axL.set_xlabel("Opponent Elo (maia3)"); axL.set_ylabel("Moves to win")
axL.set_title("Moves-to-win vs Elo, by RISK_FACTOR lambda")
axL.set_xticks(LAMBDA_BANDS); axL.legend(fontsize=8); axL.grid(alpha=0.3)

for arm, (color, marker, label) in lam_style.items():
    sub = lam_df[lam_df.arm == arm]
    t = sub.groupby("band").apply(
        lambda g: 100 * g.traps_played.sum() / g.n_decisions.sum(),
        include_groups=False)
    axM.plot(LAMBDA_BANDS, [t.get(b, np.nan) for b in LAMBDA_BANDS],
             marker=marker, color=color, label=label)
axM.set_xlabel("Opponent Elo (maia3)"); axM.set_ylabel("Traps played per 100 decisions")
axM.set_title("Trap usage vs Elo, by RISK_FACTOR lambda")
axM.set_xticks(LAMBDA_BANDS); axM.legend(fontsize=8); axM.grid(alpha=0.3)

for arm, (color, marker, label) in lam_style.items():
    sub = paired_df[paired_df.arm == arm].sort_values("band")
    axR.plot(sub["band"], sub["mean_delta_slope"], marker=marker, color=color, label=label)
axR.axhline(0, color="gray", lw=1)
axR.set_xlabel("Opponent Elo (maia3)"); axR.set_ylabel("Delta eval-slope30 (engine - control)")
axR.set_title("Exploitative Advantage Curve (paired, floor-free)")
axR.set_xticks(LAMBDA_BANDS); axR.legend(fontsize=8); axR.grid(alpha=0.3)

fig.tight_layout()
lambda_fig_path = os.path.join(LAMBDA_DIR, "lambda_sweep_shape.png")
fig.savefig(lambda_fig_path, dpi=150)
plt.show()
print("Saved", lambda_fig_path)

# ---- summary ------------------------------------------------------------------
lambda_summary = {
    "config_hash": CONFIG_HASH, "bands": LAMBDA_BANDS,
    "n_openings": N_OPENINGS_LAMBDA, "arms": list(ARM_LAMBDAS),
    "win_rate": json.loads(
        lam_df.groupby(["band", "arm"]).engine_score.mean().reset_index().to_json(orient="records")),
    "eval_slope30": json.loads(
        lam_df.groupby(["band", "arm"]).eval_slope30.mean().reset_index().to_json(orient="records")),
    "paired_vs_control": json.loads(paired_df.to_json(orient="records")),
    "advantage_curve_trend": json.loads(trend_df.to_json(orient="records")),
}
with open(os.path.join(LAMBDA_DIR, "lambda_sweep_summary.json"), "w") as f:
    json.dump(lambda_summary, f, indent=2)
print("\\nlambda_sweep_summary.json written.")
""")

# ===========================================================================
md("s06_dash", """\
## 07 — Dashboard & export

The cell below builds **`dashboard.html`** — a single self-contained file with the whole run embedded (no server, opens in any browser):

- **Overview** — win-rate table, advantage curve, trap counts, terminations (interactive Plotly).
- **Game Replay** — **two boards side by side**, each with phase/Elo/game filters, move-by-move stepping (arrow keys work), a live eval graph, and badges on the move list: `TRAP` = trap played, `REJ` = trap rejected, `MATE` = forced-mate mode (the decision types from section 02; the info panel shows the rejected move and its probabilities).
- **Trap Explorer** — every trap decision in the run; click one to jump straight to that position on the board.
- **RISK_FACTOR Sweep** — section 06's win-rate and eval-slope30 tables by band and arm, the Holm-corrected paired comparison against the control, the advantage-curve trend, and the sweep's summary figure (tab hidden until section 06 has produced `lambda_sweep_summary.json`).

Boards render from precomputed FEN strings, so the file needs no chess engine in the browser — only Plotly from a CDN.

Then everything is zipped for download. **The zip is the deliverable dataset.**
""")

code("c_dashboard", """\
# Build dashboard.html with the run's data embedded.
import base64
import gzip
import json
import os

import chess
import pandas as pd

DASHBOARD_TEMPLATE = r\"\"\"__DASHBOARD_TEMPLATE__\"\"\"


def _clean(value):
    return None if pd.isna(value) else (round(float(value), 4) if isinstance(value, float) else value)


def build_dashboard():
    # same integrity-enforced view of the data the analysis cells use
    results, clean_moves = load_clean_dataset(verbose=False)
    # For paired games the move rows start from the opening FEN, not the
    # initial position. Build a lookup so each game's board can start correctly.
    _fen_col = results["opening_fen"] if "opening_fen" in results.columns else None
    _opening_fen_map = (
        dict(zip(results["game_id"], _fen_col))
        if _fen_col is not None else {}
    )
    moves, fens = {}, {}
    for game_id, group in clean_moves.groupby("game_id", sort=False):
        group = group.sort_values("ply").reset_index(drop=True)
        _fen = _opening_fen_map.get(game_id)
        board = chess.Board(_fen) if _fen else chess.Board()
        fen_list = [board.fen()]
        move_list = []
        for row in group.itertuples():
            board.push(chess.Move.from_uci(row.move_uci))
            fen_list.append(board.fen())
            mate_in_val = None
            if hasattr(row, "mate_in") and row.mate_in is not None:
                try:
                    mate_in_val = int(row.mate_in)
                except (TypeError, ValueError):
                    pass
            move_list.append({
                "ply": int(row.ply), "san": row.move_san, "uci": row.move_uci,
                "player": row.player, "dec": row.decision,
                "eval_p": _clean(row.eval_after_pawns) or 0.0,
                "mate_in": mate_in_val,
                "ev": _clean(row.ev_chosen), "evs": _clean(row.ev_best_safe),
                "evt": _clean(row.ev_best_trap),
                "trap": "" if pd.isna(row.trap_move_uci) else row.trap_move_uci,
                "trap_san": "" if pd.isna(row.trap_move_san) else row.trap_move_san,
                "plan": "" if pd.isna(row.trap_plan) else row.trap_plan,
                "bp": _clean(row.opponent_blunder_prob),
                "cb": _clean(row.chosen_blunder_prob),
            })
        # measured reaction to each played trap: anticipated error (strict),
        # any losing reply, or refutation
        for i, row in enumerate(group.itertuples()):
            if (row.decision == "trap_played" and i + 1 < len(group)
                    and isinstance(row.detail_json, str) and row.detail_json):
                cands = json.loads(row.detail_json)
                chosen = next((c for c in cands if c["move"] == row.move_uci), None)
                if chosen:
                    safe_obj = max(c["obj"] for c in cands)
                    blunders = [x for x in chosen["replies"] if x["value"] > safe_obj]
                    hook = max(blunders, key=lambda x: x["p"])["move"] if blunders else None
                    nxt = group.iloc[i + 1]
                    reply = next((x for x in chosen["replies"]
                                  if x["move"] == nxt["move_uci"]), None)
                    move_list[i]["react"] = {
                        "fell": bool(reply and reply["value"] > safe_obj),
                        "hit": bool(hook and nxt["move_uci"] == hook),
                        "san": nxt["move_san"],
                        "p": _clean(reply["p"]) if reply else None}
        moves[game_id] = move_list
        fens[game_id] = fen_list

    lambda_data = None
    lambda_summary_path = os.path.join(LAMBDA_DIR, "lambda_sweep_summary.json")
    if os.path.exists(lambda_summary_path):
        with open(lambda_summary_path) as f:
            lambda_data = json.load(f)
        shape_png_path = os.path.join(LAMBDA_DIR, "lambda_sweep_shape.png")
        if os.path.exists(shape_png_path):
            with open(shape_png_path, "rb") as f:
                lambda_data["shape_png_b64"] = base64.b64encode(f.read()).decode()

    # include accuracy fields in results (present in new runs; NaN→null for old)
    results_out = results.copy()
    for col in ("engine_acpl", "opponent_acpl", "engine_accuracy", "opponent_accuracy"):
        if col not in results_out.columns:
            results_out[col] = None
    data = {
        "config": CONFIG,
        "results": json.loads(results_out.to_json(orient="records")),
        "moves": moves,
        "fens": fens,
        "lambda_sweep": lambda_data,
    }
    payload = json.dumps(data)
    html = DASHBOARD_TEMPLATE.replace("__RUN_ID__", RUN_ID)
    if len(payload) < 25_000_000:        # embed as a plain JS object literal
        html = html.replace("/*__DATA_JSON__*/ null", payload.replace("</", "<\\\\/"))
    else:                                # large run: gzip + base64 (pako decodes)
        b64 = base64.b64encode(gzip.compress(payload.encode())).decode()
        html = html.replace('/*__DATA_B64__*/ ""', '"' + b64 + '"')

    path = os.path.join(RUN_DIR, "dashboard.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Dashboard written: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


dashboard_path = build_dashboard()
""")

code("c_zip", """\
# Zip the whole run for download. This zip IS the dataset deliverable.
import os
import shutil

zip_path = shutil.make_archive(
    os.path.join(OUTPUT_BASE, f"cognimax_results_{RUN_ID}"), "zip", RUN_DIR)
print("Dataset zip:", zip_path, f"({os.path.getsize(zip_path) / 1e6:.1f} MB)")

try:
    from google.colab import files
    files.download(zip_path)             # triggers the browser download
except Exception:
    print("(Not on Colab - find the zip at the path above.)")
""")

code("c_cleanup", """\
# Shut the engines down cleanly (frees the Stockfish process and GPU memory).
try:
    scorer.quit()
except Exception:
    pass
print("Engines shut down. To resume later, run all cells again: the game loop "
      "skips completed games automatically, and a finished dataset simply "
      "rebuilds its analysis and dashboard.")
""")

# --------------------------------------------------------------------------
# Notebook assembly
# --------------------------------------------------------------------------

def to_source_lines(text):
    lines = text.splitlines(keepends=True)
    return lines if lines else [""]


def build():
    cells = []
    for kind, name, src in CELLS:
        if name == "c_dashboard":
            src = src.replace("__DASHBOARD_TEMPLATE__", DASHBOARD_TEMPLATE)
        cell = {
            "cell_type": kind,
            "id": name,
            "metadata": {"id": name},
            "source": to_source_lines(src),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "CogniMax_Experiment.ipynb", "provenance": [],
                      "gpuType": "T4"},
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    out = os.path.join(HERE, "CogniMax_Experiment.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    n_code = sum(1 for k, _, _ in CELLS if k == "code")
    print(f"Wrote {out}: {len(CELLS)} cells ({n_code} code, {len(CELLS) - n_code} markdown)")


if __name__ == "__main__":
    build()
