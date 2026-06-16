#!/usr/bin/env python3
"""Builds CogniMax_Sweep.ipynb - the parameter sensitivity study.

Design: one-factor-at-a-time (OFAT) around the main experiment's default
configuration. Three kinds of arms, all playing real games against the same
maia3 opponent at a single anchor Elo:

  - "baseline"  : matched-depth Stockfish control   (shared by every comparison)
  - "cognimax"  : SCES with the default configuration (the OFAT center point)
  - "cm_<P>_<v>": SCES with exactly one parameter P set to alternative value v

The control and default arms are played once, not once per parameter - the
opponent and their configurations never change, so re-running them would only
add noise. Engine cells are reused verbatim from build_notebook.py: the sweep
runs the same code the experiment runs.
"""
import json
import os

import build_notebook

HERE = os.path.dirname(os.path.abspath(__file__))

CELLS = []


def md(name, src):
    CELLS.append(("markdown", name, src))


def code(name, src):
    CELLS.append(("code", name, src))


def reuse(*names):
    src_by_name = {n: (k, s) for k, n, s in build_notebook.CELLS}
    for n in names:
        kind, s = src_by_name[n]
        CELLS.append((kind, n, s))


# ===========================================================================
md("sw00_intro", """\
# CogniMax — Parameter Optimization, Stage 2

**Run in Google Colab with a T4 GPU runtime, then `Runtime → Run all`.** Safe to re-run after a disconnect: finished games are never replayed. Expect ~10 hours total across sessions.

## What stage 1 (sweep1) found, and what this notebook does

Stage 1 screened every play-affecting parameter one-factor-at-a-time at maia3-800. Findings: the default configuration was *slower* than the matched Stockfish control (median 24 vs 21 moves to win). The promising directions — a stricter reply threshold (`PROB_THRESHOLD = 0.05`), a leaner candidate set, lighter leaf evaluations (`LEAF_NODES = 10000`), and a wider tie-break (`EV_TIEBREAK_MAX = 0.06`) — were all also *cheaper* per move. `K_ROOT` was ambiguous (4 beat 10 beat 6) because it conflated two different things. No result reached significance at n = 10.

Stage 2 therefore:

1. **Splits the candidate knob** into `K_TOP` (objectively best moves) and `K_PROVOCATIVE` (trap-zone moves) and sweeps each independently — this resolves the `K_ROOT` ambiguity and directly measures whether the provocative pool earns its cost.
2. **Re-tests the stage-1 leads with more games** (15–20 per arm) and probes one step beyond each lead (`PROB_THRESHOLD 0.08`, `EV_TIEBREAK_MAX 0.08`).
3. **Adds a composite "candidate" arm** combining the stage-1 leads — OFAT cannot see interactions. This arm must **beat the Stockfish control**: that is the primary endpoint of the study.
4. **Adds `DEPTH_LIMIT` 4 and 5** (few games — they cost ~6–10× per move).
5. **Adds an Elo-shape check**: the candidate configuration and the control also play at 600 and 1800, verifying the two properties the final experiment must show — *traps and speed advantage largest at low Elo, convergence with Stockfish at high Elo* — before the full run is committed.

Metrics per arm: moves to win, win rate, **traps played per 100 decisions**, induced opponent errors per 100 moves, and seconds per move. Statistics: Mann-Whitney U + Cliff's delta, Holm-corrected. `K_INNER` is dropped (both alternatives lost in stage 1); `TRAP_MARGIN` is excluded by design (labeling only — it never changes which move is played). `CANDIDATE_DEPTH` and `TEMPERATURE` are deliberately not tunable: the first would change the control too (it anchors fairness), the second is a property of the opponent, not the engine.

All engine cells are reused verbatim from the main experiment notebook — the sweep runs exactly the code the experiment runs, with real Stockfish and real maia3 games throughout.
""")

reuse("c_gpu", "c_install", "c_stockfish", "c_output")

# ===========================================================================
code("c_sweep_config", """\
# Sweep configuration. Engine constants are pinned to the MAIN experiment's
# defaults (the center point); ARMS defines every condition explicitly.
import hashlib
import json
import os

import chess
import chess.engine

ANCHOR_ELO = 800         # primary anchor opponent
SHAPE_ELOS = [600, 1800] # the Elo-shape check anchors

# ---- engine constants: identical to the main notebook's defaults -----------
PROB_THRESHOLD = 0.02
DEPTH_LIMIT = 3
TRAP_MARGIN = 0.05
K_TOP = 4
K_PROVOCATIVE = 4
ROOT_MULTIPV = 12
MAX_SACRIFICE = 0.15
EV_TIEBREAK_MAX = 0.04
EV_TIEBREAK_MIN = 0.01
K_INNER = 2
MAIA_MULTIPV = 20
LEAF_NODES = 20_000
CANDIDATE_DEPTH = 8
QUICK_EVAL_NODES = 10_000
MAX_PLIES = 300
MAIA_MODEL = "maia3-5m"
TEMPERATURE = 1.0
SEED = 42
CONTROL_DEPTH = CANDIDATE_DEPTH
_ELO_LO, _ELO_HI = 600, 2000


def ev_tiebreak(elo):
    \"\"\"Skill-conditioned indifference band (same formula as the main run).\"\"\"
    frac = min(1.0, max(0.0, (elo - _ELO_LO) / (_ELO_HI - _ELO_LO)))
    return EV_TIEBREAK_MAX + frac * (EV_TIEBREAK_MIN - EV_TIEBREAK_MAX)


# The stage-1 leads, combined. This configuration is the study's primary
# endpoint: it must beat the Stockfish control on moves-to-win at the anchor.
CANDIDATE_CONFIG = {"PROB_THRESHOLD": 0.05, "LEAF_NODES": 10_000,
                    "EV_TIEBREAK_MAX": 0.06}

# ---- arms: {"arm", "overrides", "elo", "games"} -----------------------------
# Single-override arms answer "which value of this parameter"; the candidate
# arm answers "do the leads combine well"; the shape arms verify the Elo
# gradient before the full experiment is committed.
ARMS = [
    {"arm": "baseline",  "overrides": None, "elo": ANCHOR_ELO, "games": 20},
    {"arm": "cognimax",  "overrides": {},   "elo": ANCHOR_ELO, "games": 20},
    {"arm": "candidate", "overrides": CANDIDATE_CONFIG, "elo": ANCHOR_ELO, "games": 20},
]
_SINGLES = {
    "PROB_THRESHOLD":  ([0.05, 0.08], 15),
    "LEAF_NODES":      ([10_000, 6_000], 15),   # 6000 = one step beyond the lead
    "EV_TIEBREAK_MAX": ([0.06, 0.08], 15),
    "K_TOP":           ([3, 6], 10),
    "K_PROVOCATIVE":   ([0, 2, 6], 10),
    "DEPTH_LIMIT":     ([4], 10),
}
for _p, (_vs, _n) in _SINGLES.items():
    for _v in _vs:
        ARMS.append({"arm": f"cm_{_p}_{_v}", "overrides": {_p: _v},
                     "elo": ANCHOR_ELO, "games": _n})
ARMS.append({"arm": "cm_DEPTH_LIMIT_5", "overrides": {"DEPTH_LIMIT": 5},
             "elo": ANCHOR_ELO, "games": 5})   # ~15 min per game
for _elo in SHAPE_ELOS:                        # Elo-shape check
    ARMS.append({"arm": "baseline",  "overrides": None, "elo": _elo, "games": 10})
    ARMS.append({"arm": "candidate", "overrides": CANDIDATE_CONFIG, "elo": _elo, "games": 10})

SWEPT_PARAMS = list(_SINGLES) + ["DEPTH_LIMIT"]
DEFAULTS = {p: globals()[p] for p in
            ["PROB_THRESHOLD", "LEAF_NODES", "EV_TIEBREAK_MAX", "K_TOP",
             "K_PROVOCATIVE", "DEPTH_LIMIT"]}

CONFIG = {
    "anchor_elo": ANCHOR_ELO, "shape_elos": SHAPE_ELOS,
    "candidate_config": CANDIDATE_CONFIG,
    "arms": [{**a, "overrides": a["overrides"] if a["overrides"] is not None else "control"}
             for a in ARMS],
    "defaults": {k: float(v) for k, v in DEFAULTS.items()},
    "trap_margin": TRAP_MARGIN, "max_sacrifice": MAX_SACRIFICE,
    "ev_tiebreak_min": EV_TIEBREAK_MIN, "k_inner": K_INNER,
    "root_multipv": ROOT_MULTIPV, "candidate_depth": CANDIDATE_DEPTH,
    "maia_model": MAIA_MODEL, "temperature": TEMPERATURE, "seed": SEED,
}
CONFIG_HASH = hashlib.md5(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:10]

RUN_ID = "sweep2"
RUN_DIR = os.path.join(OUTPUT_BASE, RUN_ID)
GAMES_DIR = os.path.join(RUN_DIR, "games")
os.makedirs(GAMES_DIR, exist_ok=True)

# refuse to mix settings within one sweep dataset (same guard as the main run)
ALLOW_CONFIG_CHANGE = False
_cfg_path = os.path.join(RUN_DIR, "config.json")
if os.path.exists(_cfg_path) and os.path.exists(os.path.join(RUN_DIR, "results.csv")):
    with open(_cfg_path) as f:
        _old = json.load(f)
    if _old.get("config_hash") != CONFIG_HASH and not ALLOW_CONFIG_CHANGE:
        log.error("sweep config guard: '%s' already has data with a different "
                  "configuration", RUN_ID)
        raise RuntimeError(
            f"Sweep '{RUN_ID}' already contains games played with different "
            "settings. Choose a new RUN_ID, revert the settings, or set "
            "ALLOW_CONFIG_CHANGE = True.")
with open(_cfg_path, "w") as f:
    json.dump({**CONFIG, "config_hash": CONFIG_HASH}, f, indent=2)

_total_games = sum(a["games"] for a in ARMS)
log.info("sweep=%s config_hash=%s arms=%d games=%d", RUN_ID, CONFIG_HASH,
         len(ARMS), _total_games)
print(f"Sweep '{RUN_ID}' -> {RUN_DIR}   config hash {CONFIG_HASH}")
print(f"{len(ARMS)} arm/Elo conditions, {_total_games} games total")
print("Rough runtime: ~2.5 min per SCES game, DEPTH_LIMIT=4 ~8 min, "
      "DEPTH_LIMIT=5 ~15 min, control games under 1 min - roughly 10 h "
      "total, resumable across sessions.")
""")

reuse("c_engines", "c_smoke", "c_evalhelpers", "c_sces", "c_harness")

# ===========================================================================
md("sw01_run", """\
## The sweep

One game loop over every `(arm, game)` pair, in arm order. Every finished game is committed to `results.csv` / `moves.csv` / PGN immediately (the main experiment's crash-safe ordering), so a disconnect costs at most the game in progress — re-run this cell and it resumes.

Parameter overrides are applied per arm and **restored after every game**: constructor parameters (`DEPTH_LIMIT`, `K_TOP`, `K_PROVOCATIVE`, `K_INNER`, `PROB_THRESHOLD`) go through `SCESEngine`'s arguments; module-level constants (`MAX_SACRIFICE`, `EV_TIEBREAK_MAX`, `ROOT_MULTIPV`, `LEAF_NODES`) are patched and unpatched around the game. The candidate arm applies several overrides at once. One control engine is kept per opponent Elo.
""")

code("c_sweep_run", """\
# THE SWEEP. Safe to interrupt and re-run; finished games are skipped.
import time

from tqdm.auto import tqdm

HEARTBEAT_SEC = 60
_CTOR_PARAMS = {"DEPTH_LIMIT": "depth_limit", "K_TOP": "k_top",
                "K_PROVOCATIVE": "k_provocative", "K_INNER": "k_inner",
                "PROB_THRESHOLD": "prob_threshold"}


def build_arm_engine(overrides, elo):
    \"\"\"(engine, patches): engine for this arm plus the module-level
    constants that must be patched while its games run. Supports any
    number of simultaneous overrides (the candidate arm uses several).\"\"\"
    kwargs, patches = {}, {}
    for param, value in (overrides or {}).items():
        if param in _CTOR_PARAMS:
            kwargs[_CTOR_PARAMS[param]] = value
        else:
            patches[param] = value
    return SCESEngine(elo, **kwargs), patches


def apply_patches(patches):
    saved = {}
    for name, value in patches.items():
        saved[name] = globals()[name]
        globals()[name] = value
    if "LEAF_NODES" in patches:
        # sf_eval bound its default Limit at definition time - rebind it
        saved["__sf_eval_defaults__"] = sf_eval.__defaults__
        sf_eval.__defaults__ = (Limit(nodes=patches["LEAF_NODES"]),)
    return saved


def restore_patches(saved):
    defaults = saved.pop("__sf_eval_defaults__", None)
    for name, value in saved.items():
        globals()[name] = value
    if defaults is not None:
        sf_eval.__defaults__ = defaults


def run_sweep():
    done = load_completed_ids()
    jobs = [(a, i) for a in ARMS for i in range(a["games"])
            if f"{a['arm']}_e{a['elo']}_g{i:03d}" not in done]
    total = sum(a["games"] for a in ARMS)
    print(f"Resume check: {total - len(jobs)} of {total} games already saved; "
          f"{len(jobs)} remaining.")

    pbar = tqdm(jobs, unit="game")
    last_beat = [time.time()]
    current = {"label": ""}

    def on_ply(game_id, board, eval_pawns):
        pbar.set_postfix_str(f"{current['label']} - ply {board.ply()}, "
                             f"eval {eval_pawns:+.1f}")
        if time.time() - last_beat[0] >= HEARTBEAT_SEC:
            last_beat[0] = time.time()
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] {current['label']} - "
                       f"ply {board.ply()}, eval {eval_pawns:+.1f}")

    controls = {}     # one control engine per opponent Elo
    failed = []
    consecutive = 0
    n_done_before = total - len(jobs)
    try:
        for n, (a, i) in enumerate(pbar, 1):
            arm, elo = a["arm"], a["elo"]
            game_id = f"{arm}_e{elo}_g{i:03d}"
            desc = ("Stockfish control" if arm == "baseline"
                    else "SCES defaults" if arm == "cognimax"
                    else "SCES candidate config" if arm == "candidate"
                    else "SCES with " + ", ".join(f"{k}={v}" for k, v in a["overrides"].items()))
            color = "white" if i % 2 == 0 else "black"
            current["label"] = (f"game {n_done_before + n}/{total}: {desc} "
                                f"as {color} vs maia3-{elo} "
                                f"(game {i + 1}/{a['games']} in this arm)")
            try:
                if arm == "baseline":
                    if elo not in controls:
                        controls[elo] = make_baseline_engine(elo)
                    game_row, move_rows, board = play_game(
                        "baseline", elo, i, controls[elo], on_ply=on_ply)
                else:
                    engine, patches = build_arm_engine(a["overrides"], elo)
                    saved = apply_patches(patches)
                    try:
                        game_row, move_rows, board = play_game(
                            arm, elo, i, None, on_ply=on_ply, engine=engine)
                    finally:
                        restore_patches(saved)
                save_game_record(game_row, move_rows, board)
                log.info("sweep game %d/%d [%s]: %s as %s vs maia3-%d - %s "
                         "(%s) in %d plies, %.1fs, traps=%d",
                         n_done_before + n, total, game_id, desc, color, elo,
                         game_row["result"], game_row["winner"],
                         game_row["num_plies"], game_row["duration_sec"],
                         game_row["traps_played"])
                consecutive = 0
            except Exception as exc:
                failed.append(game_id)
                consecutive += 1
                log.warning("sweep game %d/%d [%s] failed: %r - skipped; it "
                            "will be retried on the next run",
                            n_done_before + n, total, game_id, exc)
                if consecutive >= 3:
                    log.error("aborting after 3 consecutive game failures")
                    raise RuntimeError(
                        "Three consecutive games failed, which indicates a "
                        "systemic problem (engine binary, GPU, or storage). "
                        "Resolve the cause and re-run this cell; completed "
                        "games are preserved.") from exc
    finally:
        for engine, _ in controls.values():
            try:
                engine.quit()
            except Exception:
                pass
    if failed:
        log.error("%d sweep game(s) failed and are NOT in the dataset: %s",
                  len(failed), ", ".join(failed))
    log.info("sweep loop finished: %d attempted this session, %d failed",
             len(jobs), len(failed))
    print("Sweep complete. Data in", RUN_DIR)


run_sweep()
""")

# ===========================================================================
md("sw02_analysis", """\
## Results

Per-arm summary with significance tests against the default configuration. Read the verdict cell's output literally: a parameter value is recommended **only** when it beats the default with a Holm-corrected p < 0.05; everything else means "no evidence to move off the default at this sample size" — not "the default is proven best".
""")

code("c_sweep_analysis", """\
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as _st

df = pd.read_csv(RESULTS_CSV).drop_duplicates("game_id", keep="last")
df["arm"] = df["phase"]
moves_df = pd.read_csv(MOVES_CSV).drop_duplicates(["game_id", "ply"], keep="last")
moves_df = moves_df[moves_df.game_id.isin(df.game_id)]
cm_moves = moves_df[moves_df.player == "cognimax"]


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return np.nan
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (lt - gt) / (len(a) * len(b))


def induced_errors(games):
    \"\"\"Opponent replies losing >= 0.10 win-expectation, per 100 replies.\"\"\"
    info = games.set_index("game_id")
    opp = err = 0
    for gid, g in moves_df[moves_df.game_id.isin(games.game_id)].groupby("game_id"):
        eng_white = info.loc[gid, "engine_color"] == "white"
        prev = 0.5
        for row in g.sort_values("ply").itertuples():
            e = row.eval_after_exp if eng_white else 1 - row.eval_after_exp
            if row.player == "maia":
                opp += 1
                if e - prev >= 0.10:
                    err += 1
            prev = e
    return 100 * err / opp if opp else np.nan


def wins_of(arm, elo):
    g = df[(df.arm == arm) & (df.opponent_elo == elo) & (df.winner == "engine")]
    return g["num_moves"]


base_wins = wins_of("cognimax", ANCHOR_ELO)
ctrl_wins = wins_of("baseline", ANCHOR_ELO)
cand_wins = wins_of("candidate", ANCHOR_ELO)

rows = []
for a in ARMS:
    arm, elo = a["arm"], a["elo"]
    g = df[(df.arm == arm) & (df.opponent_elo == elo)]
    if not len(g):
        continue
    wins = g[g.winner == "engine"]["num_moves"]
    dec = cm_moves[cm_moves.game_id.isin(g.game_id)].shape[0]
    traps = g.traps_played.sum()
    over = a["overrides"]
    row = {"arm": arm, "elo": elo,
           "overrides": "control" if over is None else (json.dumps(over) if over else "defaults"),
           "games": len(g), "win_rate": (g.winner == "engine").mean(),
           "moves_to_win_median": wins.median(), "moves_to_win_mean": wins.mean(),
           "sec_per_move": (g.duration_sec / g.num_moves.clip(lower=1)).mean(),
           "traps_played": traps,
           "traps_per100": 100 * traps / dec if dec else np.nan,
           "induced_err_per100": induced_errors(g),
           "p_vs_default": np.nan, "cliffs_delta_vs_default": np.nan}
    if (elo == ANCHOR_ELO and arm not in ("baseline", "cognimax")
            and len(wins) >= 2 and len(base_wins) >= 2):
        _, p = _st.mannwhitneyu(wins, base_wins, alternative="less")
        row["p_vs_default"] = p
        row["cliffs_delta_vs_default"] = cliffs_delta(wins, base_wins)
    rows.append(row)
summary = pd.DataFrame(rows)

# Holm correction across the variant-arm comparisons
mask = summary["p_vs_default"].notna()
ps = summary.loc[mask, "p_vs_default"].sort_values()
adj = {}
m = len(ps)
running = 0.0
for rank, (idx, p) in enumerate(ps.items()):
    running = max(running, min(1.0, (m - rank) * p))
    adj[idx] = running
summary["p_holm"] = summary.index.map(adj.get)

summary = summary.sort_values(["elo", "moves_to_win_median"])
display(summary.round(3))
summary.to_csv(os.path.join(RUN_DIR, "sweep_summary.csv"), index=False)

# ---- figure 1: parameter panels at the anchor ------------------------------
single_arms = [a for a in ARMS if a["overrides"] and len(a["overrides"]) == 1
               and a["elo"] == ANCHOR_ELO]
params = sorted({list(a["overrides"])[0] for a in single_arms})
ncols = 3
nrows = (len(params) + ncols) // ncols   # +1 panel for the trap-rate bars
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.2 * nrows))
axes = np.ravel(axes)
for ax, p in zip(axes, params):
    xs, ys = [], []
    for a in single_arms:
        if list(a["overrides"]) != [p]:
            continue
        val = a["overrides"][p]
        wins = wins_of(a["arm"], ANCHOR_ELO)
        xs.append(val); ys.append(wins.mean())
        ax.scatter([val] * len(wins), wins, s=14, alpha=0.4, color="#b6442c")
    xs.append(DEFAULTS[p]); ys.append(base_wins.mean())
    ax.scatter([DEFAULTS[p]] * len(base_wins), base_wins, s=14, alpha=0.4, color="#1f5673")
    order = np.argsort(xs)
    ax.plot(np.array(xs)[order], np.array(ys)[order], marker="o", color="#2b2722")
    ax.axhline(base_wins.mean(), color="#1f5673", ls="--", lw=1, label="defaults (mean)")
    ax.axhline(ctrl_wins.mean(), color="#8a7d66", ls=":", lw=1.5, label="control (mean)")
    if len(cand_wins):
        ax.axhline(cand_wins.mean(), color="#4a7c59", ls="-.", lw=1.5, label="candidate (mean)")
    ax.set_title(p); ax.set_xlabel("value"); ax.set_ylabel("moves to win")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
# trap usage per arm (anchor only) in the spare panel
ax = axes[len(params)]
anchor = summary[(summary.elo == ANCHOR_ELO) & summary.traps_per100.notna()]
ax.barh(anchor.arm, anchor.traps_per100, color="#8a6d9e")
ax.set_xlabel("traps played per 100 decisions"); ax.set_title("Trap usage by arm")
ax.grid(alpha=0.3, axis="x")
for ax in axes[len(params) + 1:]:
    ax.axis("off")
fig.suptitle(f"Parameter sensitivity vs maia3-{ANCHOR_ELO} (lower = faster wins)",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(RUN_DIR, "sweep_results.png"), dpi=150)
plt.show()

# ---- figure 2: the Elo shape (candidate vs control) ------------------------
shape_elos = sorted({a["elo"] for a in ARMS})
fig2, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.5))
for arm, color, lbl in [("baseline", "#8a7d66", "Stockfish control"),
                        ("candidate", "#4a7c59", "candidate config")]:
    ys = [wins_of(arm, e).mean() for e in shape_elos]
    axL.plot(shape_elos, ys, marker="o", color=color, label=lbl)
    for e in shape_elos:
        w = wins_of(arm, e)
        axL.scatter([e] * len(w), w, s=14, alpha=0.4, color=color)
axL.set_xlabel("Opponent Elo (maia3)"); axL.set_ylabel("Moves to win")
axL.set_title("Speed: advantage at low Elo, convergence at high Elo")
axL.legend(); axL.grid(alpha=0.3)
tr = summary[(summary.arm == "candidate")].sort_values("elo")
axR.plot(tr.elo, tr.traps_per100, marker="o", color="#b6442c",
         label="traps per 100 decisions")
axR.plot(tr.elo, tr.induced_err_per100, marker="s", ls="--", color="#1f5673",
         label="induced errors per 100 opponent moves")
ctl = summary[(summary.arm == "baseline")].sort_values("elo")
axR.plot(ctl.elo, ctl.induced_err_per100, marker="s", ls=":", color="#8a7d66",
         label="induced errors, control")
axR.set_xlabel("Opponent Elo (maia3)"); axR.set_ylabel("Rate per 100")
axR.set_title("Exploitation: traps and induced errors by rating")
axR.legend(fontsize=9); axR.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig(os.path.join(RUN_DIR, "sweep_shape.png"), dpi=150)
plt.show()

# ---- verdict ----------------------------------------------------------------
print("=== Primary endpoint: candidate config vs Stockfish control "
      f"(maia3-{ANCHOR_ELO}) ===")
if len(cand_wins) >= 2 and len(ctrl_wins) >= 2:
    _, p_cand = _st.mannwhitneyu(cand_wins, ctrl_wins, alternative="less")
    d = cliffs_delta(cand_wins, ctrl_wins)
    print(f"candidate median {cand_wins.median():.0f} vs control "
          f"{ctrl_wins.median():.0f} moves to win; "
          f"p = {p_cand:.4f}, Cliff's delta = {d:.2f}")
    print("VERDICT:", "candidate beats the control - adopt it for the main run."
          if p_cand < 0.05 else
          "not significant at this sample size - inspect the medians and "
          "consider a focused follow-up before adopting.")
print(f"(defaults median {base_wins.median():.0f}; "
      f"control median {ctrl_wins.median():.0f})\\n")

print("=== Per-parameter verdicts (vs defaults, Holm-corrected) ===")
for p in SWEPT_PARAMS:
    is_single = (summary.overrides.str.contains(f'\"{p}\"', regex=False)
                 & (summary.overrides.str.count(":") == 1))
    cand = summary[(summary.elo == ANCHOR_ELO) & summary.p_holm.notna() & is_single]
    sig = cand[cand.p_holm < 0.05]
    if len(sig):
        best = sig.sort_values("moves_to_win_median").iloc[0]
        print(f"{p}: {best.overrides} wins faster than the default "
              f"(median {best.moves_to_win_median:.0f} vs {base_wins.median():.0f}, "
              f"Holm p = {best.p_holm:.4f}) - consider adopting it.")
    else:
        print(f"{p}: no value beat the default at this sample size - keep "
              f"{DEFAULTS[p]}.")
print("\\nsweep_summary.csv, sweep_results.png and sweep_shape.png written to",
      RUN_DIR)
""")

md("sw03_stage3", """\
## Stage 3 plan — decided **before** seeing stage-2 data

To avoid post-hoc cherry-picking, the next step is pre-registered here as a decision tree. Read the verdict cell above, find the matching case, and follow it.

**Case 1 — the candidate config beats the control (primary endpoint p < 0.05).**
Stage 3 is a *confirmation run*: fold any Holm-significant single-parameter winners (`K_TOP` / `K_PROVOCATIVE` / `DEPTH_LIMIT` / the deeper `PROB_THRESHOLD` / `LEAF_NODES` probes) into the candidate to form the **final config**, then run final config vs control, 30 games each, at 800 *plus* the shape anchors (600, 1800). If it confirms, lock the final config into the main experiment notebook and launch the full run. No further tuning.

**Case 2 — the candidate is directionally better but not significant.**
Do not iterate blindly: with these effect sizes the bottleneck is sample size, not parameters. Stage 3 = the same candidate vs control at **n = 40** (one comparison, no multiplicity penalty). If still flat, accept that the speed advantage at 800 is small and let the main experiment (which spans 600–2000) carry the hypothesis — the advantage is expected to be largest at 600, not 800.

**Case 3 — the composite is *worse* than its best ingredient.**
That is an interaction. Stage 3 = a 2×2 factorial on the two strongest single parameters (all four combinations, 15 games each) — the standard design for isolating an interaction OFAT cannot see.

**Case 4 — `DEPTH_LIMIT = 4` is significantly fastest.**
Re-cost before adopting: depth 4 multiplies the main experiment's runtime by roughly 3×. Stage 3 = depth-4 composite vs depth-3 composite at n = 20; adopt only if the speed gain survives *and* the full-run budget tolerates it.

**Case 5 — the shape check fails** (no convergence at 1800, or traps not elevated at 600).
Parameter tuning at 800 cannot fix a shape problem. Investigate `EV_TIEBREAK_MIN` (the only knob that acts mainly at high Elo) with a small sweep at 1800, and re-examine the candidate's trap economics at 600 before any full run.

**How to run stage 3 with this notebook:** change `RUN_ID` to `"sweep3"` and replace the `ARMS` list in the configuration cell with the arms the matching case prescribes. Everything else — resume, logging, integrity, analysis, verdicts — works unchanged.

Parameters intentionally *not* revisited: `K_INNER` (both alternatives lost in stage 1), `MAX_SACRIFICE` (raises trap counts but not speed at 800; it stays at 0.15 as the trap-zone definition unless the 600-anchor shape data argues otherwise), `TRAP_MARGIN` / `CANDIDATE_DEPTH` / `TEMPERATURE` (excluded by design, see the introduction).
""")

reuse("c_zip", "c_cleanup")

# ---------------------------------------------------------------------------


def build():
    cells = []
    for kind, name, src in CELLS:
        cell = {
            "cell_type": kind,
            "id": name,
            "metadata": {"id": name},
            "source": build_notebook.to_source_lines(src),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "CogniMax_Sweep.ipynb", "provenance": [],
                      "gpuType": "T4"},
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    out = os.path.join(HERE, "CogniMax_Sweep.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    n_code = sum(1 for k, _, _ in CELLS if k == "code")
    print(f"Wrote {out}: {len(CELLS)} cells ({n_code} code, {len(CELLS) - n_code} markdown)")


if __name__ == "__main__":
    build()
