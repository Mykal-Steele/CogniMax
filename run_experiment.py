"""
Run the full CogniMax experiment locally.
Skips Colab-specific cells (c_gpu, c_install, c_stockfish) and sets STOCKFISH_PATH
directly from the local binary. Uses the build_notebook.py cell sources.
Run with: local_analysis/.venv-maia/bin/python run_experiment.py
"""
import logging
import os
import sys

os.chdir("/home/oakar/Projects/CogniMax")
sys.path.insert(0, "/home/oakar/Projects/CogniMax")

# CPU optimisation: limit PyTorch threads before importing torch so maia3 doesn't
# over-subscribe when multiple games run in parallel. ThreadPoolExecutor in c_run
# already caps workers; each worker should use ≤2 intra-op BLAS threads.
import torch
_N_WORKERS = max(1, (os.cpu_count() or 2) // 2 - 1)
torch.set_num_threads(max(1, 4 // _N_WORKERS))   # total ≤ 4 BLAS threads system-wide
torch.set_num_interop_threads(1)

# Suppress maia3 verbose output (it logs every position at INFO level).
logging.getLogger("maia3").setLevel(logging.WARNING)
logging.getLogger("maia").setLevel(logging.WARNING)

import build_notebook

SRC = {name: src for kind, name, src in build_notebook.CELLS if kind == "code"}

ns = {}
exec("import os, sys; sys.path.insert(0, '.')", ns)

# Stub out Jupyter-only builtins used in analysis cells
ns["display"] = lambda *args, **kwargs: [print(a) for a in args]

# Pre-set STOCKFISH_PATH so c_output can log it without needing c_stockfish.
_sf_path = os.path.abspath("local_analysis/stockfish/stockfish-ubuntu-x86-64-avx2")
assert os.path.exists(_sf_path), f"Stockfish not found: {_sf_path}"
ns["STOCKFISH_PATH"] = _sf_path

CELLS_TO_RUN = [
    "c_output",           # session logging + global path setup
    "c_config",           # CONFIG dict, RUN_ID, hash guard
    "c_engines",          # scorer (Stockfish eval), baseline engine, make_baseline_engine
    "c_evalhelpers",      # sf_eval_white, _acpl_to_acc
    "c_sces",             # SCESEngine
    "c_harness",          # play_game, save_game_record, load_completed_ids
    "c_paired_openings",  # generate/load paired opening suite (run5)
    "c_lambda_config",    # lambda sweep constants, load_lambda_done
    "c_lambda_openings",  # gen_lambda_openings, LAMBDA_OPENINGS
    "c_lambda_run_fn",    # play_lambda_game, _play_lambda_cell
    "c_run",              # run_all() — the actual run
    "c_tables",
    "c_curve",
    "c_summary",
    "c_lambda_analysis",
    "c_dashboard",
    "c_zip",
]

for name in CELLS_TO_RUN:
    if name not in SRC:
        print(f"WARNING: cell {name} not found, skipping", flush=True)
        continue
    print(f"--- exec {name}", flush=True)
    src = SRC[name]
    if name == "c_dashboard":
        src = src.replace("__DASHBOARD_TEMPLATE__", build_notebook.DASHBOARD_TEMPLATE)
    exec(compile(src, f"<cell:{name}>", "exec"), ns)

print("=== Experiment complete ===", flush=True)
