# CogniMax — Project Plan & Documentation

This is the canonical documentation for the CogniMax research project. Read this file first.
`docs/INSTRUCTIONS.md` and the PDF proposal are the original brief — **some of their technical claims are wrong** (see "Deviations" below). This file records what is actually true, what was built, and why.

## 1. What this project is

**CogniMax** is a chess engine experiment. Normal engines (minimax) assume the opponent always plays the best move, so they never set traps. CogniMax uses **Skill-Conditioned Exploitative Search (SCES)**: it asks a human-behavior model (maia3) "what will a player at Elo X actually play here?", asks Stockfish "how good is each outcome?", and picks the move with the **highest expected value against that specific skill level** — even if that move is objectively worse. The experiment measures how much faster CogniMax beats simulated humans compared to a standard strength-limited Stockfish.

- **Hypothesis:** CogniMax wins in fewer moves than baseline Stockfish at low Elo, and the advantage decays as opponent Elo rises (the "Exploitative Advantage Curve").
- **Opponents:** maia3 sampled at temperature 1.0, at Elo bands `[600, 800, 1000, 1200, 1400, 1600, 1800, 2000]` (`ELO_BANDS`).
- **Phases per band:** Phase 1 = baseline Stockfish vs maia3. Phase 2 = CogniMax vs maia3. `GAMES_PER_CONDITION` = 10 games each in quick mode, 100 in the full run.

## 2. Files in this repo

| File | Role |
|---|---|
| `docs/plan.md` | This file. Canonical docs. |
| `notebooks/CogniMax_Experiment.ipynb` | **The deliverable.** Upload to Google Colab (GPU runtime), run top-to-bottom. Generated — do not hand-edit (see below). |
| `build_notebook.py` | **Canonical source of the notebook.** All cells live here as strings. To change the notebook: edit this, run `python build_notebook.py`, which regenerates the ipynb. |
| `dashboard_template.html` | **Canonical source of the dashboard.** The notebook embeds this template (injected at build time) and fills in run data to produce `dashboard.html`. |
| `test_local.py` | Stub tests: runs the notebook's pure-logic cells (SCES search, trap classification, game loop, dashboard build) with fake engines, no GPU/network needed. Run `python test_local.py` after any change. |
| `local_analysis/` | Local verification campaign; see `local_analysis/out/FINDINGS.md`. |
| `docs/INSTRUCTIONS.md`, `docs/CogniMax — Research Proposal final.pdf` | Original brief. Historical reference only. |

## 3. What running the notebook produces (the dataset)

Everything is written to `OUTPUT_DIR/<RUN_ID>/` (Google Drive if mounted, else `/content/`):

| Artifact | Contents |
|---|---|
| `results.csv` | One row per game: `game_id, phase, opponent_elo, engine_color, result, winner, num_moves, num_plies, termination, traps_played, traps_rejected, duration_sec, started_at, config_hash` |
| `moves.csv` | One row per ply of every game: move, SAN, **current eval after the move** (pawns + win-expectation, White's POV), the **decision type** (`trap_played / trap_rejected / safe / forced_mate / only_move / opponent / baseline`), chosen EV, best-safe EV, best-trap EV, the rejected trap move, opponent blunder probability, think time, and `detail_json` (full per-candidate table with maia reply distributions, CogniMax moves only) |
| `games/{phase}_elo{band}.pgn` | All games, annotated: CogniMax moves carry comments like `{trap_played ev=0.81 obj=0.44}` |
| `config.json` | Exact configuration of the run + hash (every CSV row carries the hash, so data is always traceable to its settings) |
| `summary.json`, `advantage_curve.png` | Aggregated results + the headline chart |
| `dashboard.html` | Self-contained interactive dashboard (open in any browser, no server). Overview charts · **side-by-side game replay** with eval graphs and trap badges · trap explorer table |
| `cognimax_results_<RUN_ID>.zip` | Everything above, zipped for download |

## 4. Deviations from inst.md / the PDF (verified June 2026 — do not trust the originals on these)

1. **The maia3 binary download in inst.md does not exist.** `github.com/CSSLab/maia3` is real (the Chessformer model, ICLR 2026) but has **zero GitHub releases** — `releases/download/v1.0/maia3-linux-amd64` returns 404. Correct install: `pip install git+https://github.com/CSSLab/maia3.git`. Model weights auto-download from HuggingFace on first use (`maia3-5m` ≈ 21 MB default; `maia3-23m`, `maia3-79m` available).
2. **inst.md's `predictor.configure({"Elo": elo})` UCI approach cannot power SCES.** maia3's UCI output never prints move probabilities (only value-head WDL). The policy distribution is only reachable through maia3's Python internals: `maia3.uci.Maia3UCIEngine.score_moves()` returns `(sampled_move, top_moves)` where `top_moves = [{"move", "policy", "wdl"}]` (up to 20 moves). The notebook uses one in-process model for both roles: SCES predictor (the policy list) and simulated human opponent (the sampled move).
3. **maia3 genuinely supports 600 Elo opponents.** Its Elo conditioning is continuous (clamped 0–5000) and it was trained on Lichess bins 600–2600 — so the proposal's lowest band is valid on the opponent/predictor side.
4. **Stockfish download URL in inst.md is stale.** Current release is Stockfish 18 and the asset is a `.tar`, not `.tar.gz`: `https://github.com/official-stockfish/Stockfish/releases/latest/download/stockfish-ubuntu-x86-64-avx2.tar` → extracts to `stockfish/stockfish-ubuntu-x86-64-avx2`.
5. **Stockfish cannot be Elo-limited to 600** — see next section.
6. The PDF's expected-value examples are in pawn units. The engine internally optimizes **win-expectation in [0,1]** (averaging is only meaningful in a bounded space; mate scores map cleanly to ~1.0/0.0). Pawn values are still computed and logged everywhere for readability, and the notebook's worked-example cell reproduces the PDF's `+1.1` / `+7.0` arithmetic verbatim.

## 5. The control: matched-budget Stockfish (design decision, resolved)

**The control is full-strength Stockfish searching at the same depth CogniMax uses for candidate generation (`CONTROL_DEPTH = CANDIDATE_DEPTH = 8`) — at every Elo band.** Both players see the position equally deeply; the only difference is the selection policy (perfect-play minimax vs skill-conditioned exploitation). That isolates exactly the variable the research studies, and it is the fair comparison: CogniMax must beat the *same* low-skill maia3 opponents faster than an equally-resourced Stockfish does.

A strength-*limited* Stockfish control (the proposal's original idea) was tried in pilot run1 and abandoned for two measured reasons: Stockfish's `UCI_Elo` has a hard floor of 1320 (no calibrated setting exists for the 600–1000 bands), and engine-pool Elo is not on the same scale as maia3's human-calibrated Elo (Stockfish at `UCI_Elo` 1900 scored ~80% against maia3-1900). run1's data is not used for analysis. The weakened-baseline machinery (`Skill Level`, blend mode) is historical and not part of the experiment design.

## 6. How SCES works (as implemented)

Recursive expectimax, depth counted in plies, `DEPTH_LIMIT = 3` (proposal constant kept):

```
our move (MAX over up to 8 root candidates: from a Stockfish multipv
   ROOT_MULTIPV=12 list, keep moves sacrificing ≤ MAX_SACRIFICE=0.15
   win-expectation vs the best move, then take the K_TOP=4 objectively
   best + the K_PROVOCATIVE=4 most provocative of the rest — the trap zone)
  → opponent reply (CHANCE node: maia3 policy at target Elo,
     pruned at PROB_THRESHOLD = 0.05, renormalized (Run 2 and Sweep 1
     used 0.02; raised from Run 3 onward after Sweep 1 found the more
     aggressive pruning cut compute by about 39% with no measurable
     cost to outcomes);
     if pruning empties the list, keep the single top move)
    → our best response (MAX over top-K_INNER=2)
      → Stockfish leaf evaluation (win-expectation, CogniMax's POV)
```

- **Candidates come only from Stockfish multipv, risk-bounded by `MAX_SACRIFICE`** — this is both the speedup and a blunder guard (CogniMax can only pick among objectively sound-ish moves, re-ranked by exploitability; provocative candidates may give up some eval but never lose outright).
- **Forced-mate override:** if root Stockfish reports mate for us, play Stockfish's PV move directly (prevents EV-dithering in won positions). This mirrors the antimaia project.
- **Special cases:** terminal nodes → 1.0/0.5/0.0; single legal opponent reply → skip the maia call; draw claims via `is_game_over(claim_draw=True)`; hard cap `MAX_PLIES = 300` → adjudicated draw.
- **Transposition table** keyed `(zobrist_hash(board), depth)`, cleared per game, hit-rate logged.

### Trap classification (per CogniMax move, logged in moves.csv)

Each root candidate gets two numbers: `objective` (Stockfish eval = result vs perfect play) and `ev` (SCES expectation = result vs *this* opponent).

- **Trap candidate** = a move that knowingly sacrifices objective eval (`objective < best_objective − TRAP_MARGIN`) but has real upside if the opponent errs (best opponent-mistake outcome beats the safe line).
- **`trap_played`** — a trap candidate had the highest EV and was played.
- **`trap_rejected`** — a trap candidate existed, but its EV came out *below* the safe move's EV → the model judged this opponent skilled enough to refute it; the safe move was played. The rejected move, its EV, and the opponent's refutation probability are all logged.
- **`safe`** — best objective move and best EV move coincide.
- **`forced_mate` / `only_move`** — overrides.

This is exactly the per-move insight requested: you can see in `moves.csv` (and in the dashboard, as badges on the move list) when a trap was set, and when one was considered but rejected because the opponent rating is too high.

## 7. Experiment protocol details

- Colors alternate per game (even game index → engine plays White), identically in both phases, recorded in the CSV.
- The SCES **scorer** is a separate full-strength Stockfish process (`Threads=1, Hash=256`; leaf evals `nodes=20000`, candidate generation `depth=8`) — never shared with the strength-limited baseline engine (one fresh process per band, quit after).
- After **every** game, results/moves/PGN are appended and flushed. Game ids are deterministic (`cognimax_e600_g007`), so **re-running the run cell resumes exactly where it stopped** — Colab disconnects lose nothing (mount Drive to also survive runtime recycling).
- `QUICK_MODE = True` default → 10 games/condition ≈ 1–1.5 h on a T4. Full run (100/condition) ≈ 9–12 h → run it across multiple sessions via resume, or on Colab Pro.

## 8. Notes for future AI / maintainers

- **Edit `build_notebook.py` (and `dashboard_template.html`), never the ipynb directly.** Regenerate with `python build_notebook.py`; sanity-check with `python test_local.py`.
- All tunables live in the notebook's single CONFIG cell; `config.json` + `config_hash` make every dataset row traceable to its settings. Adding Elo bands, more games, or deeper search is config-only; resume logic means extending a finished run just plays the missing game ids.
- **The fragile dependency is maia3**: `Maia3UCIEngine` / `score_moves()` are undocumented internals (and AGPL-3.0). The notebook's smoke-test cell asserts the exact contract and fails fast with a clear message if upstream changes. Drop-in fallback predictor: **maia2** (`pip install maia2`, MIT, documented `inference.inference_each(model, prepared, fen, elo_self, elo_oppo)` → move-probability dict) — but its Elo resolution is effectively 1100–2000, so the 600 band saturates.
- The dashboard is dependency-light on purpose: boards render from precomputed FEN lists (no chess logic in JS); only Plotly (and pako for large runs) come from CDN.
- Citations behind the approach: Maia (McIlroy-Young et al., KDD 2020), Chessformer/maia3 (ICLR 2026, arXiv:2605.19091), Safe Opponent Exploitation (Ganzfried & Sandholm, TEAC 2015), antimaia (L. Salamone, 2024 — expected-value-vs-Maia idea, beat Maia-1900 ~2× faster than plain Stockfish).
