# Verification pass — independent audit of the run2 local-analysis campaign

*2026-06-12. Auditor re-derived every headline number from raw run2 data with
fresh code (`local_analysis/verify_pass.py`); originals untouched. Engine
source of truth: `build_notebook.py` (lines 300–380, 700–1000).*

**Bottom line: NO sign errors, NO POV bugs, NO conclusion-changing defects
found. All 15 re-derived numbers MATCH the reports. Five minor issues (doc /
labeling / one borderline statistical claim) listed below; none flips a
FINDINGS.md conclusion, but item B2 means the Study F "nothing significant"
phrasing should be softened, not quoted as evidence of absence.**

---

## (i) Code review findings

### Verified correct (the things most likely to silently poison run3)

| Check | Verdict |
|---|---|
| POV conversion in `induced_errors.py` / `bootstrap_ab.py`: `exp_engine = eval_after_exp` if engine is white else `1 − eval_after_exp`; error = opponent reply raises engine win-exp ≥ 0.10 | **Correct.** eval_after_exp confirmed White-POV (`sf_eval_white`, build_notebook.py:728–738); sign and direction right. |
| `quickeval_fidelity.py` white_engine inference from PGN headers (`"CogniMax" in White or "Stockfish" in White`) | **Correct.** Actual headers read from `games/*.pgn`: White is exactly one of `Stockfish-d8`, `CogniMax-SCES`, `maia3-NNNN` — verified for both phases and both colors. `sign = +1/−1` delta logic matches Study F's definition. |
| `predictor_calibration.py` next-row join: shift(−1) after sort by (game_id, ply) with `next_game == game_id` and `next_player == 'maia'` guards | **Correct and necessary.** 80 of 160 games end on an engine move; without the guard those rows would leak the next game's first row. Guard present (line 44). |
| `realized_blunder = val_actual > safe_obj` (strict `>`) vs engine `blunder_prob` (build_notebook.py:963, strict `>`) | **Consistent.** Note: 1,456/1,925 decisions have some reply value exactly == safe_obj (mostly 1.0-vs-1.0 in won positions), so `>` vs `>=` would matter a lot — but both sides use strict `>`, so the calibration comparison is apples-to-apples. |
| `decision_replay.py` selection rule vs build_notebook.py:956–974 | **Exact match**: safe = max obj candidate; blunder_prob = Σp over replies with value > safe_obj; contenders = ev ≥ best_ev − ev_tiebreak(elo); key = (blunder_prob, ev). `ev_tiebreak` interpolation identical. Trap definition (obj < safe−m AND upside > safe+m, upside default = ev) identical. |
| `decision_replay.py` re-prune renormalized-p caveat | **Handled correctly.** Logged p's are renormalized (per-candidate mass 0.9997–1.0003, min p = 0.0201), so the 0.0-threshold baseline ≡ the engine's 0.02 pruning (renormalized p ≥ raw p ≥ 0.02), and the caveat text about rank-preserving monotone rescaling is accurate. Fallback (keep top reply if all pruned) matches `opponent_dist`. |
| `stockfish_studies.py` / `pool_ablation.py` POV: `info["score"].pov(mover)` on child positions after pushing the move | **Correct.** `PovScore.pov(color)` returns the score from that color's view regardless of side-to-move (verified live in the venv, python-chess 1.11.2: `PovScore(Cp(50), WHITE).pov(BLACK) == −50`). `ply=board.ply()` convention matches the engine's `sf_eval`. |
| Terminal-position sign for black mover (`stockfish_studies.py:99–105`) | **Correct**: 1-0 → 1.0 White-POV, flipped to 0.0 when mover is Black. |
| `pool_ablation.py` `cands[:mpv]` prefix | **Correct.** python-chess returns multipv infos in rank order (best first); retention monotonically increasing in mpv in the output confirms it. wdl conversion is monotone in cp at fixed ply, so expectation order = engine order. |
| `power_analysis.py` ARE direction (`n_MW = n_t / 0.864` → MW needs MORE games) and Wilson half-width formula | **Correct direction; standard Wilson formula.** See B4 for the attribution nit. |
| `bootstrap_ab.py` cluster resample | **Correct method**: games resampled with replacement, all decisions of a picked game kept together; per-band frames cluster within band. (But see B5b: it apparently never wrote its output.) |

### Bugs / issues found (none conclusion-changing)

- **B1 (low, documentation): Study A `pred_mass` is meaningless.** It sums the
  *logged* reply p's, which are already renormalized after pruning — so it is
  identically 1.0 (verified: per-candidate mass min 0.9997, max 1.0003), yet
  `predictor_calibration.md` describes it as "total probability mass the pruned
  set retains." No conclusion rests on it (coverage carries that finding), but
  the column should be dropped or computed from raw policy mass (needs maia3).

- **B2 (medium, statistics): Study F's "nothing significant at n=10" is
  method-dependent at Elo 600.** `induced_errors.py` uses chi2 *with Yates
  correction* and ignores game clustering: p = 0.190 (no-correction chi2:
  p = 0.139). My independent game-cluster bootstrap of the 600-band rate
  difference (+4.1 pp) gives 95% CI ≈ [0.006, 0.084], stable across 4 seeds —
  it *excludes zero*. With 8 bands tested and a percentile bootstrap on 10
  games/arm this is borderline, not a discovery; but FINDINGS §2 "all p>0.15"
  should not be cited as evidence of absence. FINDINGS' own framing
  ("direction consistent with H2, power not there") survives; the headline
  sentence is just slightly too strong in the null direction.

- **B3 (trivial, labeling): `power_analysis.py` "pooled_sd" is the arithmetic
  mean of the two arm SDs**, not the pooled SD (√mean-variance). At 600:
  8.55 vs 8.59 → detectable delta 3.645 vs 3.662. Negligible everywhere.

- **B4 (trivial, attribution): the ARE comment is wrong but conservative.**
  0.864 is the *worst-case lower bound* of Wilcoxon-MW efficiency; under
  normality (what the comment claims) it is 3/π ≈ 0.955. Effect: required-n
  figures are ~10% inflated and detectable deltas ~5% inflated relative to the
  normality assumption (3.65 → 3.47 at 600/n=100). Conservative direction —
  strengthens, not weakens, the under-powering conclusion (#5).

- **B5 (trivial, overstatement): FINDINGS §3b.1 claims retention is "identical
  to 4 decimals across MAX_SACRIFICE 0.08–0.30 within each level" and that the
  filter "never removes the deep-best move."** Recomputation from
  `pool_ablation.csv`: true at multipv 8/12/16, but at multipv 20 exactly one
  position of 375 has the filter remove the deep-best move (retention 0.9867
  at ms ≤ 0.20 vs 0.9893 at 0.30). Conclusion (MAX_SACRIFICE nearly inert,
  especially at the default multipv 12) stands.

- **B5b (process): `bootstrap_ab.py` produced no output** — there is no
  `bootstrap_ab.md` in `out/`. Consistent with FINDINGS labeling A/F CIs as
  "pending R2a", but the script's existence should not be mistaken for a
  completed study. When run, expect the 600-band F CI to exclude zero (B2).

- **Cosmetic:** `induced_errors.py:24` defines an unused `sign` variable.
  Study A's `blunder_real` is judged against the engine's *own* logged reply
  values (depth-2 leaf evals), i.e. the "realized" label shares the engine's
  eval noise — R4 (quickeval, 98.2% label agreement) bounds that channel but a
  fully independent check would need fresh deep evals.

## (ii) Independent re-derivation table (verify_pass.py, fresh code)

| # | Quantity | Mine | Reported | Verdict |
|---|---|---|---|---|
| 1 | Study A coverage @600 | 0.8757 | 0.8757 | MATCH |
| 1 | Study A coverage @2000 | 0.9718 | 0.9718 | MATCH |
| 1 | Study A blunder pred/real @600 | 0.2766 / 0.2581 | 0.2766 / 0.2581 | MATCH |
| 1 | Study A blunder pred/real @2000 | 0.2936 / 0.2826 | 0.2936 / 0.2826 | MATCH |
| 2 | Study F err rate @600 cognimax | 0.1117 (n=206) | 0.1117 | MATCH |
| 2 | Study F err rate @600 baseline | 0.0708 (n=226) | 0.0708 | MATCH |
| 3 | R1 logged move = max-EV candidate (200 sampled) | 200/200 (and 1925/1925 on ALL decisions) | 200/200 | MATCH |
| 3 | R1 0.05 re-prune move-change rate, overall | 0.0213 (41/1925) | ~0.021 | MATCH |
| 4 | 800-band MTW median baseline/cognimax | 26.5 / 25.5 | 26.5 / 25.5 | MATCH |
| 4 | 800-band MTW mean baseline/cognimax | 25.80 / 24.80 | 25.8 / 24.8 | MATCH |
| 5 | Detectable delta @n=100, Elo 600 (first principles: mean-of-SDs 8.55 × (z.975+z.80) × √(2/(100·0.864))) | 3.645 | 3.65 | MATCH |

Additional cross-checks from saved CSVs (aggregation re-verified, engines not
re-run): Study C MAE 0.0045/0.0051/0.0059/0.0078 at 20k/10k/6k/2k — matches md;
Study D 0.9748/0.9706/0.7773/0.4412 (n=238) — matches md; R4 quickeval
agreement 0.9817 (fp 0.0050, fn 0.0133, n=600) — matches md; R3 retention table
matches md (with the B5 single-position exception correctly present in the md
table itself — the overstatement is only in FINDINGS prose).

## (iii) Residual risks (not verifiable locally)

1. **Engine-loop numbers (Studies C, D, R3, R4) verified only down to the
   saved CSVs.** I re-derived all summary statistics from the CSVs but did not
   re-run the Stockfish searches; a systematic bug *upstream of the CSVs*
   (e.g. in position sampling) would not be caught. Code review found none.
2. **Anything requiring maia3** (raw-policy mass below threshold, the
   truncation-vs-pruning decomposition R7b, blend calibration R6, maia
   model-size adequacy) remains unverified — `.venv-maia` has no maia3.
3. **R5's sweep1 premise** (default median 24 vs control 21 at 800) rests on a
   number quoted from `build_sweep_notebook.py`; the stage-1 raw data lives
   only in Colab/Drive. The Monte-Carlo logic itself is sound and the
   engine-version confound (run2 = pure argmax, no EV_TIEBREAK — independently
   confirmed by my 1925/1925 argmax check) makes the comparison moot anyway.
4. **run2's eval trajectory is 10k-node quick evals.** R4 bounds the label
   noise (fn 1.3%, fp 0.5%), but per-band R4 cells have n≈40–80, so per-band
   agreement numbers are themselves noisy.
5. **Study A/F CIs**: bootstrap_ab.py was reviewed (method correct) but its
   results don't exist yet; FINDINGS' [provisional] tags on A and F are
   appropriate and should stay until it runs.

## Verdict

High confidence in the campaign's numbers: every independently re-derived
value matched, all POV/sign conventions check out against build_notebook.py
and against live python-chess semantics, and the decision-replay faithfully
reimplements the engine's selection rule. The defects found are documentation
and labeling issues plus one borderline statistical phrasing (B2) — none
changes a run3-gating conclusion. Recommended edits for FINDINGS v2: soften
"all p>0.15" in §1.6/§2-F per B2, drop or fix `pred_mass` (B1), correct the
multipv-20 absolute claim in §3b.1 (B5), and run bootstrap_ab.py to clear the
[provisional] tags.
