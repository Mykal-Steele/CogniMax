# CogniMax Speed Optimization Plan

*Written 2026-07-02. Audience: the next person/AI session who runs the speed
experiment. This document is research, not an implemented change — nothing in
`build_notebook.py` has been modified as a result of writing it.*

## 0. The ask this document answers

CogniMax (the `cognimax` phase) takes ~15,000–25,000 ms per move; the
Stockfish control (`baseline` phase) takes ~20–40 ms per move (measured from
`cognimax_run/run5/moves.csv` and `cognimax_run/run6/moves.csv`, engine-only
rows). That's a 500–1000x gap. The user wants this reduced **without
sacrificing the research's purpose** — i.e., without changing which move
CogniMax plays, or if a change *could* change move selection, without
degrading the metrics the research is actually about (moves-to-win, induced
opponent errors, trap behavior — see `RESEARCH.md` §10). GPU acquisition is
explicitly out of scope (user: "gpu should not be a problem" — read as: don't
spend effort there, hardware isn't the lever to pull).

This document:
1. Explains mechanistically *why* it's slow, with exact call counts.
2. Inventories every prior finding in this repo (`RESEARCH.md`, sweep1,
   sweep2, `local_analysis/`) that already bears on speed, so the next
   session doesn't re-derive what's already known.
3. Catalogs every candidate speedup, tagged by evidence status and quality
   risk, so they can be run as a proper powered experiment.
4. Proposes a concrete experimental design for that run, following this
   project's existing methodology (paired openings, config-hash guard, Holm
   correction, preregistered predictions — see `RESEARCH.md` §5, §8).

**Read `RESEARCH.md` and `docs/continuation_plan.md` before touching any
knob below.** This project has a strong norm of validating every parameter
change against moves-to-win (the primary quality endpoint) before adopting
it, not just eyeballing wall-clock time. Follow that norm here.

---

## 1. Why it's slow: exact call count per move

Traced from `SCESEngine.choose_move` (`build_notebook.py:1137-1252`).
Current defaults: `K_TOP=4`, `K_PROVOCATIVE=4` (8 root candidates),
`DEPTH_LIMIT=3`, `K_INNER=2`, `LEAF_NODES=10000`, `CANDIDATE_DEPTH=8`,
`PROB_THRESHOLD=0.05`, `MAIA_MULTIPV=20`.

For **one** move decision:

| Step | Calls | Cost driver |
|---|---|---|
| Root candidate generation | 1x Stockfish `multipv=12`, **depth=8** | `sf_candidates(board, ROOT_MULTIPV)`, `build_notebook.py:1163` |
| Per root candidate (up to 8x) | 1x Maia forward pass | `opponent_dist` → `maia_policy`, `build_notebook.py:1032-1045` |
| Per surviving opponent reply (R per candidate, typically ~4-8 after `PROB_THRESHOLD` pruning) | 1x Stockfish `multipv=2`, **depth=8** | `_max_node` → `sf_candidates(board, k_inner)`, `build_notebook.py:1067` |
| Per `k_inner` branch (2 per reply) | 1x Stockfish node-capped leaf eval | `sf_eval`, `LEAF_LIMIT=Limit(nodes=10000)`, `build_notebook.py:896` |

Total per move ≈ **1 + 8×R** depth-8 Stockfish searches, **~16×R**
node-capped leaf evals, and **8** Maia forward passes. At R≈5-6 that's ~45
depth-8 multipv searches, ~90 leaf evals, 8 NN passes, for a single ply.

Two structural amplifiers on top of the raw count:

- **`CAND_LIMIT` is depth-based, not node-based** (`build_notebook.py:881`,
  `Limit(depth=CANDIDATE_DEPTH)`), and it's reused for both the 1x root call
  (fine, called once) and the O(candidates×replies) inner `k_inner` call
  (not fine — depth-8 iterative deepening is slower and far less predictable
  than a node cap, and it's the thing called ~45x per move). This exact
  change — node-capping the inner search — has **never been tested** in any
  prior sweep (see §2.4).
- **Maia runs on CPU behind one global lock shared by all parallel games.**
  `_MAIA_LOCK = threading.Lock()` (`build_notebook.py:668`) serializes every
  Maia call across all `N_PARALLEL_GAMES` (up to 12, `build_notebook.py:1995`)
  threads, while Stockfish gets a thread-local engine per worker
  (`_ThreadLocalResilientEngine`, `build_notebook.py:576`) and doesn't have
  this problem. This is very likely why run6's p99.9 move time is 23 minutes
  (`time_ms=1,393,500`) against a 17s median — lock contention tail, not
  actual per-move compute (see §2.5 for the measured distribution).
- **Games run in `ThreadPoolExecutor`, not `ProcessPoolExecutor`**
  (`build_notebook.py:2044,2103`). All 12 parallel games share the Python
  GIL. Stockfish calls release the GIL while blocked on subprocess I/O and
  PyTorch CPU ops mostly release it during tensor math, so this isn't as bad
  as pure-Python CPU-bound work, but the substantial pure-Python glue per
  move (building 8×R candidate/reply structures, `board.push`/`pop`,
  `board.san()` lookups) does hold the GIL and adds contention on top of the
  Maia lock.

---

## 2. What prior runs already tell us

### 2.1 Sweep 1 — per-parameter speed savings (`RESEARCH.md:171-179`, n=10 games/arm, Elo 800, unpowered)

Default was 7.46 s/move at the time (`k_root=8`, `leaf_nodes=20000` —
pre-dates the current `k_top`/`k_provocative` split and the 10000-node
default):

| Knob change | New s/move | Saving | Moves-to-win effect |
|---|---|---|---|
| K_ROOT 8→4 | 4.38 | −41.3% | improved (median 18.0 vs 24.0, best arm in the sweep) |
| PROB_THRESHOLD 0.02→0.05 | 4.58 | −38.6% | **adopted for Run 3+**, confirmed safe (§2.2) |
| K_INNER 2→1 | 4.72 | −36.7% | **worse** (median 27.0 vs 24.0) |
| LEAF_NODES 20000→10000 | 5.34 | −28.4% | **adopted for Run 3+**, confirmed safe (§2.2) |
| DEPTH_LIMIT 3→5 | 48.79 | **+554%** | not measured for quality; cost alone rules it out |

### 2.2 Sweep 2 — candidate validation (`RESEARCH.md:310-360`, n=10-20 games/arm, Elo 800, unpowered but directionally useful)

Post-split defaults (`K_TOP=4, K_PROVOCATIVE=4`), default arm = 7.07 s/move,
control = 0.35 s/move:

| Arm | Sec/move | Saving vs default | Median MTW | vs default MTW (21.5) |
|---|---|---|---|---|
| cm_K_PROVOCATIVE_0 | 3.99 | −44% | 24.5 | worse |
| **cm_PROB_THRESHOLD_0.08** | 3.71 | **−48%** | 20.0 | **better** |
| cm_LEAF_NODES_6000 | 3.78 | −47% | 25.0 | worse (rejected — see below) |
| cm_K_TOP_3 | 5.48 | −22% | 24.5 | worse |
| **cm_K_PROVOCATIVE_2** | 5.56 | **−21%** | 20.0 | **better** |
| cm_PROB_THRESHOLD_0.05 | 5.11 | −28% | 22.0 | ~same |
| cm_K_INNER (n/a, not re-tested this sweep) | — | — | — | — |
| candidate bundle (0.05/10000/0.06) | 4.52 | −36% | 21.5 | = default, **adopted** |
| cm_LEAF_NODES_10000 | 5.20 | −26% | 23.0 | ~same, adopted as part of bundle |

Key adopted facts (already in production config, `build_notebook.py:322-330`):
`PROB_THRESHOLD=0.05` and `LEAF_NODES=10000` are the current defaults —
these speedups are **already banked**. `LEAF_NODES=6000` was tested and
explicitly **rejected**: "LEAF_NODES 6000 was slower than LEAF_NODES 10000 in
moves-to-win (median 25.0 vs 23.0)" (`RESEARCH.md:359`). **Do not re-propose
lowering LEAF_NODES below 10000 without treating it as a fresh hypothesis at
higher n** — one n=15 sample said no, and that sample is likely noise-limited
(Sweep 2 found *no* arm survived Holm correction, `RESEARCH.md:356`), but the
point estimate went the wrong direction so it needs real power, not
assumption.

**The two most promising untouched-since leads, both showing simultaneous
speedup AND equal-or-better moves-to-win in unpowered data:**

- **`PROB_THRESHOLD` 0.05→0.08**: −27% s/move (recomputed directly from
  Sweep 2's raw moves.csv: 0.05 arm mean 4786ms vs 0.08 arm mean 3485ms;
  the 48% figure sometimes quoted elsewhere is the reduction from the
  older 0.02 default to 0.08, not from the current 0.05 default), median
  MTW 20.0 vs default's
  21.5 (better, not worse). This was in Sweep 2's grid but was *not* folded
  into the Run 3 candidate bundle — the bundle was frozen from Sweep 1
  results before Sweep 2 data existed. It has never been tested at power.
  Sweep2's own prediction scoring on this was only "half right" (P2:
  `RESEARCH.md:344`) — inconclusive at 600, neutral at 800 — so it's
  promising but genuinely unresolved, not a confirmed free win.
- **`K_PROVOCATIVE` 4→2**: −21% s/move, median MTW 20.0 vs default 21.5
  (better). This directly reduces the O(8×R) branching factor at its root
  (fewer of the 8 root candidates get the full R-reply subtree), so the
  speedup compounds with anything done to the inner search. Also unresolved
  at power — `cm_K_PROVOCATIVE_0` (all the way to zero) made MTW *worse*
  (24.5), so this isn't monotonic; 2 looks like it could be a sweet spot but
  that's one unpowered data point.

Everything else tested (`K_TOP` variants, `K_INNER=1`, `EV_TIEBREAK_MAX`
variants, `DEPTH_LIMIT` 4/5) either wasn't a real speed lever (EV_TIEBREAK
only changes selection, not search volume) or traded speed for measurably
worse moves-to-win.

### 2.3 Why `DEPTH_LIMIT` is untouchable

`DEPTH_LIMIT` 3→5 cost +554% (`RESEARCH.md:179`) — this is the branching
factor exploding (each added ply multiplies cost by roughly `k_inner ×
avg_replies`). `DEPTH_LIMIT=3` is already the minimum needed to represent
"our move → their reply → our best follow-up" (the whole point of the
expected-value model per `RESEARCH.md:853`), so `DEPTH_LIMIT=2` isn't
proposed here — it would remove the "our best follow-up" ply the EV
calculation depends on and is a research-design change, not a speed
optimization. Out of scope for this document.

### 2.4 What has *never* been tested (genuinely new territory)

1. **Node-capping the inner `k_inner` Stockfish call** instead of using
   `CANDIDATE_DEPTH=8` depth-based search (`build_notebook.py:1067,881`).
   No sweep has varied the *type* of limit, only counts/depths within the
   existing depth-based scheme. This is the single largest untested lever
   given the call-count math in §1 — the inner search runs ~45x per move
   vs. the root's 1x.
2. **Thread-local Maia instances** to remove `_MAIA_LOCK` contention
   (§1, §2.5). Pure infrastructure — should be bit-for-bit identical output,
   just faster under parallelism. No sweep has measured this because no
   sweep has instrumented per-move wall time against thread count.
3. **Parallelizing the 8 root-candidate branches within a single move**
   (currently sequential inside `choose_move`). Embarrassingly parallel:
   each candidate branch is independent given its own board copy. Not a
   parameter sweep item — it's an implementation change.
4. **`ProcessPoolExecutor` instead of `ThreadPoolExecutor`** for game-level
   parallelism (§1). No data exists on how much GIL contention actually
   costs here versus the Maia lock; both are live during parallel play, and
   they may be conflated in the run5/run6 vs. sweep1/2 discrepancy below.
5. **`MAIA_MULTIPV` below 20** — never swept. `PROB_THRESHOLD` already
   drops everything under 5%, so requesting fewer than 20 candidates from
   Maia may cost little in coverage while shrinking the forward pass
   slightly. Lowest-confidence item in this doc; likely small effect.

### 2.5 An unexplained 2-3x regression between Sweep 2 and Run 5/6 — investigate this FIRST

Sweep 1/2 measured the default engine at **7-8 s/move** (`RESEARCH.md:152,316`,
n=10-20 games, presumably run with less parallel contention). Run 5 and Run 6
measured it at **15-25 s/move median** (this session's analysis of
`cognimax_run/run5/moves.csv` and `run6/moves.csv`, n=80-100 games/arm, full
`N_PARALLEL_GAMES=12` parallelism). Candidate explanations, none yet confirmed:

- **Maia lock contention scales with parallelism.** Sweep runs may have used
  fewer concurrent games (smaller `games_per_arm` gives the thread pool less
  to chew on at once) — if so, this alone could be the whole gap, and fixing
  §2.4 item 1 (thread-local Maia) would recover it directly.
- **`LAMBDA_SCHEDULE`** was added between Run 5 and Run 6
  (`RESEARCH.md:928`, `build_notebook.py:1103-1107` `logsumexp` risk-weighted
  branch) — but Run 5 (no lambda schedule, `lambda=0.0`) *also* shows the
  slowdown (18.7s mean) versus sweep2's 7.07s default, so this alone doesn't
  explain it.
- **Hardware/host differences** between whatever ran the sweeps and whatever
  ran run5/run6 (run6's `run.log` shows "CPU cores: 20", not confirmed for
  the sweep runs).
- Also worth checking: `run.log` timestamps per game to separately measure
  early-run (low queue depth) vs. late-run (steady-state 12-way parallel)
  per-move times within run6 itself — if median time_ms rises over the
  course of the run as more games queue up concurrently, that's strong
  direct evidence for lock/GIL contention over a fixed per-move compute cost.

**This is worth resolving before running a parameter sweep** — if it's a
contention artifact, fixing it is free (no quality tradeoff at all) and might
be a bigger win than every parameter change in §2.2 combined. If it's not
resolved first, any new sweep's "s/move" numbers won't be comparable to the
Sweep 1/2 baselines above.

### 2.6 Tail latency is a separate, smaller problem

In run6, 99% of `cognimax` moves finish under 29s, but 0.11% (10 moves) took
over 600,000 ms (up to 1,393,500 ms ≈ 23 min). This tail almost certainly
maps to whatever caused the OOM crash partway through run6 (per project
memory: stalled at ~39%). It inflates the *mean* badly (15.2s) relative to
the *median* (16.9s in run6 — note mean is actually lower than median here
because the earlier bands hadn't hit the tail yet; check the full
distribution before/after the crash point specifically). Fixing §1's
architecture issues (lock contention, thread pool sizing) should also fix
this tail, since 12-way lock contention under memory pressure is a plausible
mechanism for a single call stalling for tens of minutes.

---

## 3. Candidate levers, ranked

Legend: **Risk** = chance this changes which move gets played (i.e., could
affect the research's actual findings, not just wall-clock).

| # | Lever | Category | Expected speedup | Quality risk | Evidence status |
|---|---|---|---|---|---|
| 1 | Thread-local Maia instances (remove `_MAIA_LOCK`) | infra | large, scales with parallelism; possibly recovers the 2-3x §2.5 regression entirely | **none** — same model, same inputs, deterministic given seed | untested, high confidence (pure engineering fix, mirrors existing `_ThreadLocalResilientEngine` pattern) |
| 2 | Investigate/confirm §2.5 regression cause before anything else | infra/diagnosis | unknown until measured — could be the single biggest win | none (diagnosis only) | not yet done |
| 3 | Node-cap the `k_inner` Stockfish call (`CAND_LIMIT` → node-based for `_max_node`) | algorithmic | large — this call fires ~45x/move, the most repeated expensive step | **low-medium** — changes which "best follow-up" move Stockfish reports at depth 8 vs. node-capped; needs its own fidelity study analogous to Study C (`RESEARCH.md:709-724`) before trusting it | untested |
| 4 | Parallelize the 8 root-candidate branches within one move | infra | up to ~8x on top of #1, bounded by available cores | none if implemented as pure concurrency (same values, computed concurrently) — but requires re-tuning `N_PARALLEL_GAMES` down to avoid oversubscription (12 games × 8 candidates = 96 concurrent CPU-bound branches on `_CPU_COUNT` cores, `build_notebook.py:1992-1995`) | untested, higher implementation effort/risk of subtle bugs (shared board state must stay per-branch) |
| 5 | `ProcessPoolExecutor` instead of `ThreadPoolExecutor` for game-level parallelism | infra | moderate — removes GIL contention on the per-move Python glue | none for move selection, but changes memory footprint (each process loads its own Maia model + torch runtime — could worsen the OOM risk that already crashed run6 unless paired with a `N_PARALLEL_GAMES` cut) | untested |
| 6 | `PROB_THRESHOLD` 0.05→0.08 | parameter | −48% s/move (Sweep 2, unpowered) | medium — changes the opponent-reply pool, i.e., actually changes the EV computation, not just implementation. Sweep 2's own prediction scoring calls this only half-confirmed | tested once, unpowered (`RESEARCH.md:315,344`) |
| 7 | `K_PROVOCATIVE` 4→2 | parameter | −21% s/move (Sweep 2, unpowered) | medium — shrinks the root candidate pool, directly changes trap-move availability (secondary research endpoint) | tested once, unpowered (`RESEARCH.md:314,322`) |
| 8 | `MAIA_MULTIPV` 20→lower (e.g. 10-12) | parameter | small-moderate, unconfirmed | low-medium — shrinks the opponent model's visible reply set before pruning even applies | never tested |
| 9 | Reduce `LEAF_NODES` below 10000 | parameter | moderate | **rejected by existing data** (`RESEARCH.md:359`) unless retested at higher n — don't re-adopt casually | tested once at n=15, went the wrong direction |
| 10 | `DEPTH_LIMIT` reduction | parameter | large | **out of scope** — removes a ply the EV model is defined around (§2.3), changes the research question itself, not a speed optimization | n/a |

Items 1-2 are pure infrastructure/diagnosis: implement and confirm those
first, independent of any experiment, because they carry no quality risk and
form the correct baseline for measuring everything else. Items 3-8 are what
should go into the actual scientific experiment the user asked for.

---

## 4. Proposed experiment design (for the next session to execute)

Follow this project's established methodology exactly — see `RESEARCH.md`
§3 (Sweep 1), §5 (Sweep 2), and the paired-opening protocol in §8 (Run 5) as
templates.

### Phase 0 — infra fixes + regression diagnosis (do first, no experiment needed)

1. Implement thread-local Maia (lever #1). Verify bit-for-bit identical
   `chosen_move` output vs. the current single-instance engine on a fixed
   seeded replay (same approach as the decision-replay studies, `RESEARCH.md`
   §9 "Study R1/R7a").
2. Re-measure s/move on a small run (n=10-20/arm, matching Sweep 2's scale)
   under the *same* parallelism as Run 5/6 (`N_PARALLEL_GAMES=12`) to see how
   much of the §2.5 regression this alone recovers. This gives a clean new
   baseline s/move number to compare all further changes against — the old
   7-8 s/move sweep1/2 numbers are not valid comparators until this is done.

### Phase 1 — powered parameter sweep

Structure as a Sweep-3-style OFAT grid (like `cognimax_run/sweep1`), but
sized for actual statistical power this time — Sweep 1 and 2 explicitly
never survived Holm correction at n=10-20 (`RESEARCH.md:183,356`). Use Study
B's power numbers (`RESEARCH.md:693-707`) or the paired-opening protocol from
Run 5 (`RESEARCH.md:605-668`, 80 pairs got 80% power for the deltas of
interest) as the sizing reference.

Arms, anchored at one mid Elo band (800 or 1000, matching precedent) plus a
shape check at 600 and 1800 (as Sweep 2 did):

- `baseline` (control, for the win-rate/MTW floor)
- `cognimax` (current default — the reference)
- `cm_PROB_THRESHOLD_0.08` (lever #6)
- `cm_K_PROVOCATIVE_2` (lever #7)
- `cm_MAIA_MULTIPV_12` or similar (lever #8, if judged worth the arm)
- `cm_kinner_nodecap` (lever #3 — requires implementing node-based
  `CAND_LIMIT` for `_max_node` first, see below)
- optionally a composite arm combining whichever of the above look
  independently safe, mirroring how Sweep 2's `candidate` arm combined
  Sweep 1's winners

**Primary endpoint: moves-to-win**, paired Wilcoxon signed-rank against
control, same as Run 5. **Secondary endpoints, all must be reported, not
just speed**: trap rate, induced-opponent-error rate, chosen blunder
probability — these are the actual research metrics (`RESEARCH.md` §10) and
a parameter change that saves time but silently degrades e.g. induced-error
rate has *not* preserved "the purpose of the research" even if MTW looks
fine. **Tertiary endpoint: s/move**, measured post-Phase-0 so it's comparable.

Preregister predictions before running (this project's convention, see
Sweep 2 `RESEARCH.md:339-352`) — e.g. "PROB_THRESHOLD 0.08 will not
significantly change trap rate vs default" — so results can be scored
honestly afterward instead of rationalized post hoc.

### Phase 2 — implementing lever #3 (node-capped inner search)

This one needs its own fidelity study before it enters Phase 1's gameplay
sweep, analogous to Study C (`RESEARCH.md:709-724`, which validated
`LEAF_NODES` this same way): pick a node budget for the inner `_max_node`
call, compare the move it picks against the current depth-8 version on a
sample of real positions (reuse Study C's or Study D's position sample,
`RESEARCH.md:726-738`), and check **decision regret** (does the node-capped
version pick a worse `k_inner` move than depth-8 would have, per a deep
reference search) before ever letting it play a game. Only promote to Phase
1 if regret stays below the existing decision margins
(`TRAP_MARGIN=0.05`, tiebreak 0.01-0.08 — Study C's own bar,
`RESEARCH.md:722`).

### Phase 3 — implementing levers #4/#5 (parallelism restructuring)

Higher-effort, do last. Validate with the same bit-for-bit replay check as
Phase 0's Maia fix — these are pure implementation changes and any output
difference is a bug, not a research finding. Re-tune `N_PARALLEL_GAMES`
(`build_notebook.py:1995`) downward if candidate-level parallelism (#4) or
process-level isolation (#5) increases memory pressure — watch for a repeat
of the run6 crash.

---

## 5. Relative-speed framing: why this differs from how Stockfish is fast

Classical engines (Stockfish itself) get their speed from **alpha-beta
pruning**: a single search tree where a branch gets cut the moment it's
proven it can't affect the root decision, plus move ordering that makes
those cuts happen early, plus a transposition table shared across the whole
search. SCES (`build_notebook.py:994-1252`) doesn't do this — it's a full
expectimax enumeration: every one of the 8 root candidates gets fully
expanded through every surviving opponent reply to a leaf, with no bound-based
early exit. The only pruning is *upfront* (candidate pool filtering via
`MAX_SACRIFICE`/`K_TOP`/`K_PROVOCATIVE`, reply filtering via
`PROB_THRESHOLD`) — nothing prunes *during* the search based on partial
results.

This is why `DEPTH_LIMIT` 3→5 cost +554% (§2.3) instead of the much gentler
scaling a well-pruned alpha-beta search would show for one more ply — SCES's
cost is closer to the raw branching factor than a real engine's is.
Genuine alpha-beta-style pruning is theoretically the biggest lever of all
(cut candidates whose best-case EV, given remaining unexplored reply mass, can't
beat the current best candidate) but it's also the highest-implementation-risk
item in this document — it changes the search algorithm's internals, not just
a parameter or infrastructure detail, and would need the most rigorous replay
validation of anything proposed here (a true bound-based prune must be proven
to never change the chosen move, or it's silently a different, weaker
research question). Not included in the Phase 1-3 plan above because it's a
substantially larger project; flagged here for awareness if the levers above
turn out insufficient.

---

## 6. Summary for whoever picks this up

- Do §Phase 0 first — it's free (no research-validity risk) and might
  explain most of the problem on its own.
- Don't re-adopt `LEAF_NODES=6000` — already tried, already rejected on
  moves-to-win (`RESEARCH.md:359`).
- Don't touch `DEPTH_LIMIT` — it's a research-design parameter, not a speed
  knob (§2.3).
- The two most promising *parameter* changes (`PROB_THRESHOLD=0.08`,
  `K_PROVOCATIVE=2`) both showed simultaneous speedup and better-not-worse
  moves-to-win in Sweep 2 — but at n=10-20, unpowered. They need a real
  experiment, not adoption on the strength of one small sample.
- The most promising *untested* lever is node-capping the `k_inner` inner
  search (§2.4.1) — it targets the single most-repeated expensive call in
  the whole tree, but needs a Study-C-style fidelity check before it's
  allowed anywhere near a real game.
- Report all of moves-to-win, trap rate, and induced-error rate for every
  candidate change, not just s/move — "faster" only counts as a win here if
  the research's actual endpoints hold up under Holm-corrected, adequately
  powered testing, per this project's existing standard.
