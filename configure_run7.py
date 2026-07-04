"""
Apply Run 7 configuration to build_notebook.py.
Run this after Run 6 completes, then run run_experiment.py again.

Changes:
  RUN_ID        "run6"  → "run7"
  ELO_BANDS     [600..2000]  → [2200, 2400, 2600]
  ROOT_MULTIPV  12  → 16
  LAMBDA        0.0 (derived)  → 12.0 (hard override)
  LAMBDA_SCHEDULE  {600:-16,...}  → {} (empty, use global LAMBDA=12)
  Comment block updated to Run 7 description
"""
import re
import sys

TARGET = "build_notebook.py"

with open(TARGET, encoding="utf-8") as f:
    src = f.read()

orig = src

# 1. RUN_ID
src = src.replace(
    'RUN_ID = "run6"            # new RUN_ID = fresh dataset folder\n'
    '                           # run1 = pilot, strength-limited baseline protocol\n'
    '                           # run2 = pilot, matched control but top-4-only\n'
    '                           #        candidates (insufficient trap coverage)\n'
    '                           # run3 = QUICK_MODE validation pass\n'
    '                           # run4 = full 100 games/condition, 8 bands, LAMBDA=0\n'
    '                           # run5 = paired top-up at Elo 600 and 1000, LAMBDA=0\n'
    '                           # run6 = adaptive lambda schedule, all 8 bands, 100 paired/band',
    'RUN_ID = "run7"            # new RUN_ID = fresh dataset folder\n'
    '                           # run1 = pilot, strength-limited baseline protocol\n'
    '                           # run2 = pilot, matched control but top-4-only\n'
    '                           #        candidates (insufficient trap coverage)\n'
    '                           # run3 = QUICK_MODE validation pass\n'
    '                           # run4 = full 100 games/condition, 8 bands, LAMBDA=0\n'
    '                           # run5 = paired top-up at Elo 600 and 1000, LAMBDA=0\n'
    '                           # run6 = adaptive lambda schedule, all 8 bands, 100 paired/band\n'
    '                           # run7 = Elo extension to 2200/2400/2600, lambda=+12, ROOT_MULTIPV=16',
)

# 2. ELO_BANDS + design comment block
src = src.replace(
    '# ---- adaptive lambda design (Run 6) ----------------------------------------\n'
    '# 50 openings × 2 sides = 100 games/band across all 8 bands (800 total).\n'
    '# Primary question: does an Elo-scheduled lambda flatten the advantage curve?\n'
    '# Paired protocol retained so per-opening variance is eliminated (same benefit\n'
    '# as Run 5 but now across all 8 bands, giving n=100 paired at each).\n'
    'PAIRED = True                # True: play same openings for both arms\n'
    'PAIRED_N_OPENINGS = 5 if QUICK_MODE else 50\n'
    'GAMES_PER_CONDITION = PAIRED_N_OPENINGS * 2   # 10 quick / 100 full\n'
    'ELO_BANDS = [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]   # all 8 bands',
    '# ---- Elo extension design (Run 7) ------------------------------------------\n'
    '# 50 openings × 2 sides = 100 games/band at Elo 2200/2400/2600. Tests whether\n'
    '# the advantage curve keeps rising above 2000 or saturates. Uses lambda=+12\n'
    '# (best single-arm result from Sweep 3 + A1 analysis) and ROOT_MULTIPV=16\n'
    '# (+1.9pp deep-best retention per pool ablation, Study R3).\n'
    'PAIRED = True                # True: play same openings for both arms\n'
    'PAIRED_N_OPENINGS = 5 if QUICK_MODE else 50\n'
    'GAMES_PER_CONDITION = PAIRED_N_OPENINGS * 2   # 10 quick / 100 full\n'
    'ELO_BANDS = [2200, 2400, 2600]                 # new high-Elo bands',
)

# 3. ROOT_MULTIPV
src = src.replace(
    'ROOT_MULTIPV = 12       # size of the Stockfish list candidates are drawn from',
    'ROOT_MULTIPV = 16       # size of the Stockfish list candidates are drawn from',
)

# 4. LAMBDA + LAMBDA_SCHEDULE
src = src.replace(
    'RISK_FACTOR = 0.5\n'
    'LAMBDA_MAX = 16.0\n'
    'LAMBDA = LAMBDA_MAX * (2 * RISK_FACTOR - 1)   # = 0.0 at the default\n'
    'LAMBDA_SCHEDULE = {    # per-band Elo-scheduled lambda (Run 6 primary hypothesis)\n'
    '    600: -16, 800: -4, 1000: 0, 1200: 4, 1400: 8, 1600: 10, 1800: 12, 2000: 12,\n'
    '}   # λ<0 = risk-averse (cautious against freely-blundering opponents at low Elo)\n'
    '    # λ>0 = risk-seeking (exploit patterned mistakes at high Elo)\n'
    '    # Evidence: Run 4 lambda_sweep showed λ=−16 most significant at 600; all arms beat ctrl',
    'RISK_FACTOR = 0.5\n'
    'LAMBDA_MAX = 16.0\n'
    'LAMBDA = LAMBDA_MAX * (2 * RISK_FACTOR - 1)   # = 0.0 at the default\n'
    'LAMBDA = 12.0              # Run 7 override: λ=+12 at all 3 new bands\n'
    '                           # (best single-arm hint from Sweep 3 + A1; matches\n'
    '                           # the 1800/2000 schedule value from Run 6)\n'
    'LAMBDA_SCHEDULE = {}       # empty → use global LAMBDA=+12 uniformly',
)

if src == orig:
    print("ERROR: no substitutions made — build_notebook.py may have changed.")
    print("Check the strings in this script match the current file exactly.")
    sys.exit(1)

with open(TARGET, "w", encoding="utf-8") as f:
    f.write(src)

print("build_notebook.py updated for Run 7:")
print("  RUN_ID        = run7")
print("  ELO_BANDS     = [2200, 2400, 2600]")
print("  ROOT_MULTIPV  = 16")
print("  LAMBDA        = 12.0")
print("  LAMBDA_SCHEDULE = {} (uniform lambda at all 3 bands)")
print()
print("Now run: local_analysis/.venv-maia/bin/python run_experiment.py")
