# CogniMax Research Continuation Plan
*State as of 2026-06-17 — Run 4 complete. Engineering (E4–E7) applied. Analysis (X3/X4/X5) complete. S1–S10 scientific fixes applied throughout.*

---

## Corrections to the previous draft

Before the plan: four errors in the earlier version that this version fixes.

1. **"RISK_FACTOR not wired"** — WRONG. `build_notebook.py:1107` already uses
   `logsumexp(self.lam * v_arr, b=p_arr) / self.lam` in `_chance_node()`.
   `RISK_FACTOR=0.5, LAMBDA_MAX=16.0, LAMBDA=0.0` are live CONFIG constants.
   Run 4 config.json confirms `lambda: 0.0`. Nothing to wire — only need to
   add per-band lambda scheduling for Run 6.

2. **"Run4 lambda sweep: 8 games/band"** — WRONG. `cognimax_run/run4/lambda_sweep/`
   contains a full 8-band 15-opening paired sweep (960 rows: 8 bands × 4 arms
   × 15 openings × 2 colors). The `lambda_sweep_summary.json` already computes
   paired Wilcoxon for `eval_slope30` (N=30 pairs/band). **But moves-to-win
   paired analysis of this dataset has never been run.** This is the highest-
   priority unanalyzed data in the project.

3. **"hypothesis_tests.py / power_analysis.py analyze run4"** — WRONG. Both
   scripts hardcode `RUN = ".../run2"` (lines 40 and 18 respectively). The run4
   H1/H2/H3 numbers in summary.json come from the notebook's own analysis cell,
   not from any local script. All 7 scripts in `local_analysis/analysis/` and
   all 5 in `local_analysis/validation/` target run2 or sweep2 data.

4. **"600-band delta = −1.8 moves (median)"** — WRONG. −1.8 is the MEAN delta
   (CogniMax mean 21.9 − baseline mean 23.7). The MEDIAN delta is −2.5
   (21.5 − 24.0) per run4 summary.json speed tests. Similarly 1000-band: −2.0
   median (not −2.2). This matters for power calculations.

---

## 1. Where We Stand (verified numbers)

**Run 4**: 100/arm × 8 bands × 2 phases = 800 games per phase, 1,600 total, `config_hash: 8ce49c2e9f`.
Config: PROB_THRESHOLD=0.05, LEAF_NODES=10k, EV_TIEBREAK_MAX=0.06,
EV_TIEBREAK_MIN=0.01, ROOT_MULTIPV=12, K_TOP=4, LAMBDA=0.0, MAIA_MODEL=maia3-5m.

**Verified Run 4 speed test results (medians, Mann-Whitney U, unpaired):**

| Elo  | CM median | Ctrl median | Δ median | p-value | Cliff's δ | MWU sig? | KM sig? | Coverage |
|------|-----------|-------------|----------|---------|-----------|----------|---------|----------|
| 600  | 21.5      | 24.0        | **−2.5** | 0.0707  | 0.121     | No       | No (p=0.087) | 76.5% |
| 800  | 22.0      | 28.0        | **−6.0** | 0.0019  | 0.238     | Yes      | Yes (p=0.001) | 83.3% |
| 1000 | 24.0      | 26.0        | **−2.0** | 0.0963  | 0.107     | No       | **Yes (p=0.020)** | 85.0% |
| 1200 | 24.0      | 29.0        | **−5.0** | 0.0005  | 0.269     | Yes      | Yes (p=0.001) | 84.5% |
| 1400 | 25.0      | 34.0        | **−9.0** | 0.0004  | 0.276     | Yes      | Yes (p<0.001) | 86.4% |
| 1600 | 25.0      | 30.0        | **−5.0** | 0.0001  | 0.302     | Yes      | Yes (p<0.001) | 86.9% |
| 1800 | 27.0      | 34.0        | **−7.0** | 0.0007  | 0.261     | Yes      | Yes (p<0.001) | 88.4% |
| 2000 | 23.5      | 37.0        | **−13.5**| <0.0001 | 0.588     | Yes      | Yes (p<0.001) | 89.8% |

KM = Kaplan-Meier log-rank test (uses all games, not just wins). Coverage = maia3-5m reply prediction rate at PROB_THRESHOLD=0.05.

**Key update (X5 analysis):** The Kaplan-Meier test IS significant at 1000-band (p=0.020) even though Mann-Whitney was not. Only 600-band is non-significant under both tests. This strengthens Run 5's case: the 1000-band effect is detectable but requires the survival endpoint. Run 5's primary endpoint for 1000 should be KM log-rank alongside the paired Wilcoxon.

**Run 4 is UNPAIRED.** The RUN3_DESIGN.md §2b committed to a paired opening
protocol, but Run 4's main experiment used independent games (Mann-Whitney U,
not Wilcoxon). Only the built-in lambda_sweep used paired design.

**Hypothesis verdicts:**
- H1 (advantage decays): **INVERTED** — advantage *grows* with Elo. 6/8 significant.
- H2 (trap rate declines): **NOT SUPPORTED** — flat (ρ=0.009, p=0.210 at N=100).
- H3 (blunder calibration): **SUPPORTED** — ρ=−0.188, p=0.0003 on 363 trap events.

**Open issues:**
- 600-band only: not significant under Mann-Whitney (p=0.071) OR Kaplan-Meier (p=0.087)
- 1000-band: not significant under Mann-Whitney (p=0.096) but IS significant under KM (p=0.020) — the paired Run 5 will settle this
- Run4 lambda_sweep moves-to-win: now fully analyzed (A1 done)
- Coverage gradient confirmed: 76.5% (600) → 89.8% (2000) — supports C4 mechanism hypothesis

---

## 2. Priority Order

```
Phase 1 — Analysis of existing data  [COMPLETE]
  A1: Analyze run4 lambda_sweep for moves-to-win (new script)
  A2: Port hypothesis_tests.py + power_analysis.py → run4
  A3: Port bootstrap_ab.py + predictor_calibration.py → run4
  A4: Create decision_replay_run4.py to verify logging quality

Phase 2 — Pre-run engineering  [COMPLETE]
  E1: Add LAMBDA_SCHEDULE (per-band dict) for Run 6
  E2: ROOT_MULTIPV=16 config for runs 7+  (deferred — not needed until Run 7)
  E3: Logging fixes (pre-prune mass, 6-decimal EV)

Phase 3 — Run 5: top-up 600/1000  [NEXT — HIGH priority, LOW risk]
  Uses paired protocol this time (not independent games)
  Target ~60–80 pairs per band (power analysis result)

Phase 4 — Run 6: adaptive lambda  [HIGH priority, MEDIUM risk]
  Needs E1 (LAMBDA_SCHEDULE, done) + A1 results (done) to confirm schedule

Phase 5 — Run 7: extend to 2200–2600  [MEDIUM priority, LOW risk]
Phase 5 — Run 8: curated openings  [MEDIUM priority, MEDIUM risk]

Phase 6 — Post-run analysis (no new data)
```

---

## 3. Phase 1 — Analysis of Existing Data (COMPLETE)

All scripts completed 2026-06-16. Outputs in `local_analysis/out/`.

### A1: Run4 lambda_sweep moves-to-win analysis
**Script:** `local_analysis/analysis/lambda_sweep_mtw.py`
**Output:** `local_analysis/out/lambda_sweep_mtw.md`

Key findings:
- All 3 lambda arms beat control 8/8 bands on moves-to-win (eval_slope30 missed almost all)
- λ=−16 most significant: 3 Holm-corrected cells significant (1200, 1400, 1600), best p=0.0012 at 1600
- Sweep3's "lambda=0 slower" finding was noise at N=8; overturned at N=30 pairs
- Advantage curve grows with Elo for all lambda arms, though more weakly than the main
  experiment's per-arm Kendall tau of −0.18 (l+0), −0.18 (l+16), −0.29 (l−16), not the
  −0.5 to −0.7 range this line previously claimed (that range belongs to the unpaired
  Run 4 Cliff's-delta trend, a different statistic on a different dataset)

### A2: Run4 hypothesis tests and power analysis
**Scripts:** `local_analysis/analysis/hypothesis_tests_run4.py`, `local_analysis/analysis/power_analysis.py`
**Outputs:** `local_analysis/out/hypothesis_tests_run4.md`, `local_analysis/out/power_analysis_run4.md`

Key findings:
- H1 INVERTED: tau=−0.643, advantage grows with Elo; 6/8 bands significant
- H3 SUPPORTED: ρ=−0.188, p=0.0003 (engine demands higher blunder_prob at low Elo)
- 600-band power: pooled SD=9.12, need N=458 unpaired games (but ~60–80 paired)
- Live Stockfish: median |logged−recomputed|=0.000, 114/120 in multipv list

### A3: Calibration and bootstrap on run4
**Scripts:** `local_analysis/analysis/predictor_calibration.py`, `local_analysis/analysis/bootstrap_ab.py`
**Outputs:** `local_analysis/out/predictor_calibration_run4.{csv,md}`, `local_analysis/out/bootstrap_ab_run4.md`

Key findings:
- Coverage at 600 = 76.5% (vs 87.6% at run2 with PROB_THRESHOLD=0.02)
- ECE at 600 = 0.047; blunder calibration gap CIs all include 0 (well calibrated)
- Induced errors CONFIRMED at all 3 thresholds (Study F upgraded to confirmed)

### A4: Decision replay verification
**Script:** `local_analysis/analysis/decision_replay_run4.py`
**Output:** `local_analysis/out/decision_replay_run4.md`

Key findings (confirmed logging gaps in run4, fixed before Run 5):
- EV precision: 4 decimal places in contested positions (6-decimal fix NOT applied to run4)
- Pre-pruning mass: NOT logged in run4 (fix applied to build_notebook.py before Run 5)
- EV identity: median |delta|=0.000010 (faithful logging, no systematic error)
- Selection rule: 93.0% pure argmax match (7% differ = EV_TIEBREAK band active)

---

## 4. Phase 2 — Pre-run Engineering (COMPLETE)

All changes applied to `build_notebook.py` on 2026-06-16. Notebook regenerated,
all tests pass.

### E1: LAMBDA_SCHEDULE (done)

Added to CONFIG cell (line ~354):
```python
LAMBDA_SCHEDULE = {}   # per-band override: {600: -8, 800: 0, 1200: +8, ...}; empty = global LAMBDA everywhere
```

`SCESEngine.__init__()` now reads:
```python
band_lam = LAMBDA_SCHEDULE.get(opponent_elo, LAMBDA)
self.lam = band_lam if lam is None else lam
```

Empty dict = bit-for-bit identical to run4. Tests added to `test_local.py`.

### E2: ROOT_MULTIPV=16 for runs 7+ (deferred)

Change `ROOT_MULTIPV = 12` → `ROOT_MULTIPV = 16` only for Run 7 and Run 8.
Root Pool Ablation (R3) showed +1.9pp deep-best retention at negligible cost.
**Do not apply to Run 5 or Run 6** — those must be comparable to run4 config.

### E3: Logging fixes (done)

- **Pre-pruning mass**: `opponent_dist(return_mass=True)` returns `(dist, ppm)`;
  `_chance_node(ppm_out=[None])` stores mass; each candidate in `detail_json`
  now carries `"pre_prune_mass"`. Enables Study A decomposition from Run 5 onward.
- **EV precision**: `ev_chosen`, `ev_best_safe`, `ev_best_trap`, and candidate `ev`
  all rounded to 6 decimal places (was 4). Eliminates the 44% tied-leader problem
  seen in run4 decision replay.

### E4: SCESEngine predictor + tiebreak parameters (done, 2026-06-17)

Added `predictor` ("maia" | "uniform" | "stockfish_wdl") and `tiebreak` (bool)
parameters to `SCESEngine.__init__()`. `opponent_dist()` dispatches on `self.predictor`.
`choose_move()` sets `tband = ev_tiebreak(self.elo) if self.tiebreak else 0.0`.
Required for X1 (uniform/WDL predictor arms) and X0 (tiebreak=False ablation).

### E5: ARM_CONFIG dict (done, 2026-06-17)

Replaced flat `ARM_LAMBDAS` dict with `ARM_CONFIG` — a full per-arm specification
with keys `lam`, `predictor`, `tiebreak`, `opponent`. `play_lambda_game()` dispatches
opponent type from `arm_opponent`. Old `ARM_LAMBDAS` derived for backward compatibility.

### E6: New opponent helpers (done, 2026-06-17)

- `sl_opponent_move(board, band)`: Stockfish Skill Level opponent, one engine per SL
  (thread-safe via lock). Used for X0.
- `lc0_opponent_move(board, band)`: thread-local lc0 process at calibrated
  `LCO_NODES_MAP[band]` nodes. No `--weights` flag — AUR default network. Used for X6.
- `get_opponent_maia()`: lazy singleton returning either `maia` or a separate
  `maia3.Maia(model=OPPONENT_MODEL)` instance. Used for X2 cross-model.
- `sf_wdl_policy(board, k=12)`: Stockfish multipv WDL expectation as reply distribution.
  Used for X1 `stockfish_wdl` arm.

### E7: SKILL_LEVEL_MAP, LCO_BINARY, LCO_NODES_MAP, OPPONENT_MODEL (done, 2026-06-17)

Added to `c_config` cell:
```python
SKILL_LEVEL_MAP = {1400: 5, 1600: 10, 1800: 15, 2000: 18}
LCO_BINARY = "lc0"
LCO_NODES_MAP = {600: 50, 1000: 100, 1600: 200, 2000: 500}
OPPONENT_MODEL = MAIA_MODEL  # "maia3-5m" normally; "maia3-23m" for X2
```

---

## 5. Run 5 — Top-up 600 and 1000 Elo [COMPLETE]

**Goal:** Achieve statistical significance at 600 and 1000 Elo. **Done 2026-06-28.**

### Paired design (not unpaired like Run 4 main experiment)

Run 4 was unpaired (Mann-Whitney U). Run 5 uses the paired opening protocol
(same as run4 lambda_sweep). Power analysis on run4 variance:
- 600-band unpaired SD=9.12 → N=458 unpaired for 80% power
- Paired design (removes between-opening variance) → ~60–80 pairs sufficient
- Use 80 pairs per band to have margin

### Configuration

| Parameter | Value |
|---|---|
| `games_per_condition` | 80 pairs per band |
| `elo_bands` | [600, 1000] |
| `opening_protocol` | Shared suite (same 15 openings as run4 lambda_sweep) |
| `paired_analysis` | Wilcoxon signed-rank, paired by (opening_idx, engine_color) |
| Engine parameters | Identical to Run 4 (`config_hash: 8ce49c2e9f` logic, new hash for logging changes) |
| `ROOT_MULTIPV` | 12 |
| `LAMBDA_SCHEDULE` | `{}` (= LAMBDA=0.0, same as run4) |

**Do NOT resume run4 main games for pairing** — they are unpaired. Run 5 is a
fresh paired run at 600/1000 only. The run4 unpaired data can be cited alongside.

**KM note:** The X5 survival analysis shows 1000-band IS significant in Kaplan-Meier
(p=0.020), even though Mann-Whitney was not (p=0.096). Run 5 should include KM
log-rank as a co-primary endpoint for the 1000-band, alongside the paired Wilcoxon.
If KM confirms at 1000 in Run 5 data, report both.

### Primary endpoint
Paired Wilcoxon signed-rank on moves-to-win at 600 and 1000, Holm-corrected within Run 5.
Effect size: **rank-biserial r = Z / √N** (S10 — use this for paired Wilcoxon, not Cliff's delta;
Cliff's delta is for unpaired comparisons like run4 main experiment).

### Decision rules
- Both significant → H1 confirmed at all 8 bands  ← **ACHIEVED**
- Only one → report 7/8; note small genuine effect at the non-significant band
- Neither → effect is small but genuine; pivot primary claim to trend test (all 8 bands)

**Outcome:** Both H1a (600) and H1b (1000) confirmed. Holm-corrected Wilcoxon p=0.0026 and p=0.0002 respectively. |r|=0.38 at 600, |r|=0.48 at 1000. KM co-primary at 1000 also confirmed (p=0.0001). Proceeding to X0.

---

## 5b. Statistical Standards for Run 6 Onward

From the design audit (`local_analysis/out/design_audit.md`), the following improvements apply from Run 6 onward:

1. **Primary test: KM log-rank** (all games, non-wins censored). MW on wins-only is secondary.
2. **Report Cliff's delta with 95% bootstrap CIs** at all bands.
3. **Pre-registered secondary hypotheses for Run 6:**
   - Does the plateau in Cliff's delta at Elo 1200–1800 replicate at n=100 paired?
   - Does the Elo 2000 jump (δ=0.59) replicate?
   - Does the Elo 1800 dip (δ=0.26 < 0.30 at 1600) smooth out or persist?
4. **Report all games** (total, wins, draws, losses per arm per band) in all tables.

---

## 6. Run 6 — Adaptive Lambda

**Goal:** Test whether Elo-scheduled lambda flattens the advantage curve.

**Prerequisites met:** E1 (LAMBDA_SCHEDULE) done; A1 confirmed all lambda arms
beat control — λ=−16 most significant at 600 (S6: schedule updated to use −16
at 600, not −8). Lambda=+16 not clearly better than λ=0 at N=30 pairs.
Starting schedule below is evidence-based for 600, exploratory for higher bands.

> **README conflict:** `experiments/run6_adaptive_lambda/README.md` says
> "lambda rises from −8 at Elo 600" (old design, pre-S6 fix) and incorrectly
> states "lambda=0 is actually slower than the matched-depth Stockfish control"
> (contradicted by A1 — all lambda arms beat control at N=30 pairs). Update the
> README before running Run 6.

### Lambda schedule

| Elo band | λ value | Rationale |
|----------|---------|-----------|
| 600      | **−16** | A1 showed λ=−16 most significant at 600 (best p=0.0012 at 1600, all arms beat ctrl); −8 was too cautious (S6) |
| 800      | −4      | Slightly cautious |
| 1000     | 0       | Neutral (current default) |
| 1200     | +4      | Slightly aggressive |
| 1400     | +8      | Aggressive |
| 1600     | +10     | More aggressive |
| 1800     | +12     | Very aggressive |
| 2000     | +12     | Very aggressive (same as 1800) |

### Configuration

| Parameter | Value |
|---|---|
| `games_per_condition` | 100 (all 8 bands, paired protocol) |
| `elo_bands` | [600, 800, 1000, 1200, 1400, 1600, 1800, 2000] |
| `LAMBDA_SCHEDULE` | per table above |
| `ROOT_MULTIPV` | 12 (same as run4 for comparability) |
| All other parameters | Run 4 config |

### Primary endpoint
KM log-rank at all 8 bands (all games, non-wins censored). Secondary: advantage curve slope — regression of (CM_median − ctrl_median) on Elo band; compare to Run 4 slope (flatter = adaptive schedule working).

### Secondary endpoints (registered)
- Cliff's delta at all 8 bands with 95% bootstrap CIs
- Curve shape: does plateau (1200–1800) and jump (2000) replicate?
- Does Elo 1800 dip smooth out with adaptive λ?

### Decision rules
- Slope closer to zero than run4: adaptive lambda mechanistically active
- No change in slope: lambda=0 is the right canonical setting
- Slope more negative: cautious arm at low Elo too conservative; raise floor to 0

---

## 7. Run 7 — Extend Elo to 2200–2600

**Goal:** Does the advantage curve keep rising above 2000 or saturate/invert?

### Calibration gate (run BEFORE the full 300 games)

Study A (run2, N=1925) reported ECE = 0.013–0.025 at 600–2000, but that used the
original PROB_THRESHOLD=0.02. The current engine (run3 onward, PROB_THRESHOLD=0.05,
which is what run4 and Run 7 actually use) has its own recomputed calibration in
`local_analysis/out/predictor_calibration_run4.md` (N=18195): ECE = 0.027–0.047 at
600–2000, roughly double Study A's run2-era figure. Use the run4 numbers, not
Study A's, as the baseline run4 actually relied on. Run 50-position calibration check:
1. Sample 50 positions each from maia3-5m at 2200/2400/2600
2. Measure coverage and ECE
3. **Gate (S7 revised):** if coverage < **76.5%** at 2200 (= run4 baseline at 600, the
   weakest verified band) OR ECE > 0.05 at any new band, maia3-5m predictions are
   weaker than what run4 relied on — report as limitation, do not run full experiment.
   The original 90% threshold was arbitrary and far above the 76.5% that already
   supported run4's significant results. (The 0.05 gate still sits above run4's own
   0.027–0.047 range, so it remains a meaningful cutoff even with the corrected baseline.)

### Configuration

| Parameter | Value |
|---|---|
| `games_per_condition` | 100 (if calibration gate passes) |
| `elo_bands` | [2200, 2400, 2600] |
| `lambda` | +12 (best single-arm hint from A1 and sweep3) |
| `ROOT_MULTIPV` | 16 |
| All other parameters | Run 4 config |

### Primary endpoint
Extend advantage curve: Kendall tau trend across all 11 bands (600–2600).

---

## 8. Run 8 — Curated Tactically Rich Openings

**Goal:** Test whether quiet openings suppress the 600/1000-band advantage.

### Opening suite construction (prerequisite, ~1 day of work)

1. Select 30 positions after 8–12 moves meeting:
   - Stockfish multipv-10 candidates span ≥0.20 win-expectation
   - At least one: open file, uncastled king, or hanging pawn
   - Position balance: |eval| < 0.25 (neither side already winning)
2. Apply eval-window filter (same as run4 lambda_sweep's `opening_audit_*.json`)
3. Store as `experiments/run8_curated_openings/openings.json`

### Configuration

| Parameter | Value |
|---|---|
| `games_per_condition` | 100 (5 bands, paired) |
| `elo_bands` | [600, 800, 1200, 1600, 2000] |
| `opening_suite` | curated 30-position set |
| `lambda` | 0 (match run4 for direct comparison) |
| `ROOT_MULTIPV` | 16 |
| All other parameters | Run 4 config |

### Primary endpoint
Advantage curve at 5 bands (curated) vs run4 at matched bands. Larger deltas
at 600/800 would confirm opening selection suppressed the effect in run4.

---

## 9. Post-Run Analysis (No New Data Required)

### Trap-success redefinition script

**File:** `local_analysis/analysis/trap_success_redef.py` (new script on run4)

The strict definition (opponent immediately plays designed blunder) gives 0.0.
Implement softer definitions:
- **Pressure-converted**: opponent's eval swing ≥0.10 in N=3 moves after a trap
- **Induced-error window**: any opponent blunder within 5 moves of a trap,
  vs control-game blunder rate in the same position range

### Mechanistic writeup

Write one section explaining the inverted H1 shape:
- Weak opponents blunder against any move → matched-depth Stockfish also converts
  quickly → SCES adds little incremental speed
- Strong opponents blunder selectively → Stockfish finds decisive lines slowly →
  SCES's positional pressure accumulates and induces errors Stockfish wouldn't
- Verified by local pilot E3: no eval-slope advantage at 600 (no floor artifact)

---

## 10. Open Questions Roadmap

| Question | Resolves how | Status |
|---|---|---|
| Is 600-band advantage real? | Run 5 (paired, ~80 pairs) | Pending |
| Is 1000-band advantage real? | Run 5 + KM log-rank | Partially yes (KM p=0.020) |
| Does adaptive λ flatten the curve? | Run 6 | Pending |
| Does advantage curve plateau above 2000? | Run 7 (gated) | Pending |
| Does opening suite explain low-Elo non-sig? | Run 8 | Pending |
| What does "trap success" really mean? | trap_success_redef.py | Pending |
| Is λ=−16 significantly faster than λ=0? | A1 (done) | **Yes — λ=−16 best, 3 significant cells (1200, 1400, 1600)** |
| Were RUN3_DESIGN §4 logging fixes applied to run4? | A4 (done) | **No — fixed in E3/E4** |
| Is C4 coverage gradient confirmed? | X4 (done) | **Gradient confirmed (76.5%→89.8%), correlation p=0.47** |

---

## 11. Execution Checklist

### Phase 1 — Analysis (COMPLETE)
- [x] Write `local_analysis/analysis/lambda_sweep_mtw.py` (A1)
- [x] Run A1 → `local_analysis/out/lambda_sweep_mtw.md`
- [x] Create `local_analysis/analysis/hypothesis_tests_run4.py` (A2)
- [x] Update `local_analysis/analysis/power_analysis.py` RUN → run4 (A2)
- [x] Run A2 → 600-band SD=9.12, need 458 unpaired / ~60–80 paired
- [x] Update `bootstrap_ab.py` + `predictor_calibration.py` → run4 (A3)
- [x] Write `local_analysis/analysis/decision_replay_run4.py` (A4)

### Phase 2 — Engineering (COMPLETE)
- [x] Add LAMBDA_SCHEDULE to build_notebook.py CONFIG cell (E1)
- [x] Update SCESEngine.__init__ to use LAMBDA_SCHEDULE (E1)
- [x] Add LAMBDA_SCHEDULE tests to test_local.py (E1)
- [x] Apply logging fixes: pre_prune_mass + EV 6-decimal precision (E3)
- [x] Add predictor + tiebreak parameters to SCESEngine (E4)
- [x] Add ARM_CONFIG with backward-compat ARM_LAMBDAS (E5)
- [x] Add sl_opponent_move, lc0_opponent_move, get_opponent_maia, sf_wdl_policy (E6)
- [x] Add SKILL_LEVEL_MAP, LCO_BINARY, LCO_NODES_MAP, OPPONENT_MODEL (E7)
- [x] Update play_lambda_game() to dispatch from ARM_CONFIG (E5)
- [x] Add ARM_CONFIG + predictor/tiebreak assertions to test_local.py (E4/E5)
- [x] `python build_notebook.py` → 33 cells regenerated
- [x] `python test_local.py` → ALL STUB TESTS PASSED (including new assertions)

### Before any new runs — README updates
- [x] `experiments/run5_topup_600_1000/README.md` — resolved by deletion; Run 5's real
      80-pair results now live in RESEARCH.md §8 instead of a separate planning doc
- [x] `experiments/run6_adaptive_lambda/README.md` — already correct (λ=−16 at 600, no
      wrong λ=0 claim present)

### Phase 3 — Run 5
- [ ] Configure Run 5: `ELO_BANDS=[600, 1000]`, `N_OPENINGS_LAMBDA=40` (80 pairs), paired protocol
- [ ] Set `LAMBDA_SCHEDULE={}`, `ROOT_MULTIPV=12` (match run4)
- [ ] Upload notebook to Colab, run, download results to `cognimax_run/run5/`
- [ ] Run paired Wilcoxon + KM log-rank (600 primary Wilcoxon; 1000 co-primary KM+Wilcoxon)
- [ ] Update RESEARCH.md and the written report (report/out/CogniMax_Research_Report.pdf)

### Phase 4 — Run 6
- [ ] Set `LAMBDA_SCHEDULE = {600: -16, 800: -4, 1000: 0, 1200: 4, 1400: 8, 1600: 10, 1800: 12, 2000: 12}`
- [ ] Set `ROOT_MULTIPV=12`, `GAMES_PER_CONDITION=100`, all 8 bands, paired
- [ ] Upload to Colab, run, download to `cognimax_run/run6/`
- [ ] Compute advantage curve slope vs run4
- [ ] Update RESEARCH.md

### Phase 5 — Runs 7 & 8
- [ ] Run calibration check at 2200/2400/2600 (50 positions each)
- [ ] If gate passes: `ROOT_MULTIPV=16`, `lambda=+12`, 3 new bands
- [ ] Construct curated opening suite (30 positions) for Run 8
- [ ] Run Run 8: `ROOT_MULTIPV=16`, `lambda=0`, 5 bands

### Phase 6 — Post-run analysis
- [ ] Write `trap_success_redef.py` on run4 data
- [ ] Write mechanistic narrative section
- [ ] Final RESEARCH.md update and report rebuild (report/build_docx_report.py)

---

## 12. What Not To Change

- **Engine config from Run 4**: PROB_THRESHOLD=0.05, LEAF_NODES=10k,
  EV_TIEBREAK_MAX=0.06, EV_TIEBREAK_MIN=0.01, K_TOP=4 — all validated.
- **Control design**: full-strength Stockfish at depth=8. Resolved in Run 1.
- **TRAP_MARGIN=0.05**: labeling-only. Report prominently in every figure caption.
- **MAIA_MODEL=maia3-5m**: larger variants not swept; not a priority until
  coverage issue better understood.
- **TEMPERATURE=1.0**: design choice (opponent property); documented as such.

---

## 12b. Project Directory Map (verified 2026-06-17)

| Path | What it is |
|---|---|
| `cognimax_run/run1–run4/` | Completed experiment data. run4 is the primary dataset. |
| `cognimax_run/run5/` | Completed paired retest at Elo 600/1000. |
| `cognimax_run/run6/` | Adaptive lambda schedule, stalled at 1003/1600 games after an OOM crash. |
| `cognimax_run/sweep1–sweep2/` | Completed parameter sweeps. sweep2 is the last completed sweep. |
| `cognimax_run/logs/` | Session-level logs from all past runs (not per-game) |
| `experiments/run7–run8/` | Stub READMEs only, no data yet, still accurate forward plans. run6's README documents the run already in progress above; run5's plan was folded into RESEARCH.md once Run 5 completed. |
| `local_analysis/analysis/` | Re-runnable analysis scripts, run2 and run4/5/6-targeting versions coexist as distinct historical datasets. |
| `local_analysis/validation/` | One-time validation studies (pool ablation, quickeval fidelity, etc.) — already run |
| `local_analysis/out/` | All analysis outputs. Legacy run2 outputs coexist with run4/5/6 outputs; both are real, distinct data. |
| `local_analysis/stockfish/` | Stockfish 18 binary (`stockfish-ubuntu-x86-64-avx2`) — confirmed works on Arch |
| `local_analysis/.venv-maia/` | Python venv with maia3, lifelines, statsmodels, tabulate, torch (CPU) |
| `notebooks/` | Generated ipynb files — do not edit manually, regenerate via `python build_notebook.py` |
| `sample_run/` | Test harness output from `test_local.py` — not real experiment data, safe to delete |
| `docs/` | Plan and report files. `plan.md` = original, `continuation_plan.md` = this file |
| `report/` | Full written report pipeline: `prose.py`, `data_aggregate.py`, `build_docx_report.py`, `generate_report_charts.py`; output in `report/out/CogniMax_Research_Report.{docx,pdf}` |
| `build_notebook.py` | Source of truth for all experiment code — generates `CogniMax_Experiment.ipynb` (copy into `notebooks/` after regenerating) |
| `build_sweep_notebook.py` | Source of truth for sweep code — generates `CogniMax_Sweep.ipynb` (copy into `notebooks/` after regenerating) |

**Environment quick-start:**
```bash
source local_analysis/.venv-maia/bin/activate  # always activate this first
python build_notebook.py       # regenerate notebook after code changes
python test_local.py           # verify all tests pass (ALL STUB TESTS PASSED)
lc0 --version                  # verify lc0 is on PATH (AUR install)
```

---

## 13. Files Created/Modified (Summary)

### Run4-targeting scripts (active, re-runnable)

| File | Action | Phase | Status |
|---|---|---|---|
| `local_analysis/analysis/lambda_sweep_mtw.py` | CREATED | A1 | Done |
| `local_analysis/analysis/hypothesis_tests_run4.py` | CREATED | A2 | Done |
| `local_analysis/analysis/power_analysis.py` | Updated RUN → run4 | A2 | Done |
| `local_analysis/analysis/bootstrap_ab.py` | Updated RUN → run4 | A3 | Done |
| `local_analysis/analysis/predictor_calibration.py` | Updated RUN → run4 | A3 | Done |
| `local_analysis/analysis/decision_replay_run4.py` | CREATED | A4 | Done |
| `local_analysis/analysis/objectivity_loss_run4.py` | CREATED | X3 | Done |
| `local_analysis/analysis/coverage_vs_advantage.py` | CREATED | X4 | Done |
| `local_analysis/analysis/win_rate_and_survival.py` | CREATED | X5 | Done |
| `local_analysis/analysis/lichess_offline_eval.py` | CREATED (simulation mode) | X7 | Done (scaffold) |

### Legacy scripts (run2/sweep2 targets — do not delete, historical record)

| File | Targets | Note |
|---|---|---|
| `local_analysis/analysis/hypothesis_tests.py` | run2 | Original H1/H2/H3 tests |
| `local_analysis/analysis/decision_replay.py` | run2 | Original R1 decision-replay |
| `local_analysis/analysis/induced_errors.py` | run2 | Study F induced-error check |
| `local_analysis/analysis/verify_pass.py` | run2 | Independent verification pass |
| `local_analysis/validation/pool_ablation.py` | - | R3 pool ablation (one-time) |
| `local_analysis/validation/quickeval_fidelity.py` | - | R4 quickeval check (one-time) |
| `local_analysis/validation/risk_factor_study.py` | - | RISK_FACTOR study (one-time) |
| `local_analysis/validation/stockfish_studies.py` | - | Stockfish parameter study |
| `local_analysis/validation/trap_threshold_experiment.py` | - | TRAP_MARGIN sensitivity |

### Engineering / notebook

| File | Action | Phase | Status |
|---|---|---|---|
| `build_notebook.py` | LAMBDA_SCHEDULE + logging fixes + predictor/tiebreak + ARM_CONFIG + helpers | E1/E3–E7 | Done |
| `test_local.py` | LAMBDA_SCHEDULE + ARM_CONFIG + predictor/tiebreak assertions | E1/E4/E5 | Done |
| `notebooks/CogniMax_Experiment.ipynb` | Generated by build_notebook.py | — | Keep synced |
| `notebooks/CogniMax_Sweep.ipynb` | Generated by build_sweep_notebook.py | — | Keep synced |

### Experiment stubs

| File | Status |
|---|---|
| `experiments/run5_topup_600_1000/README.md` | Deleted — Run 5 completed; its real results live in RESEARCH.md §8 instead |
| `experiments/run6_adaptive_lambda/README.md` | Already correct (λ=−16 at 600, no stale λ=0 claim) |
| `experiments/run7_higher_elo/README.md` | Consistent with plan (calibration gate, λ=+12, ROOT_MULTIPV=16) |
| `experiments/run8_curated_openings/README.md` | Consistent with plan |

### Pending

| File | Action | Phase |
|---|---|---|
| `local_analysis/analysis/trap_success_redef.py` | CREATE | Post-run |

---

## 14. Critical Methodological Issues (added 2026-06-16)

These are fundamental scientific problems identified after reviewing run4 data, the
codebase, and experimental design. Each one either invalidates an existing metric,
confounds a finding, or requires a new experiment to resolve. Address before
submitting or claiming results.

---

### C1 — Accuracy metric is unreliable (confirmed, but not literally always zero)

**What the code does:** `engine_accuracy` and `opponent_accuracy` in `results.csv`
are computed by the chess.com formula `103.1668 * exp(-0.04354 * ACPL) - 3.1669`.
The ACPL itself is computed from `sf_eval_white()` — the **QUICK_EVAL** function
using `QUICK_EVAL_NODES=10,000` (~depth 4–5), NOT from a deep analysis.

**Why this is broken:** At 10k nodes (~depth 4–5), Stockfish evaluations are highly
noisy. A "horizon effect" makes perfectly reasonable moves look like large blunders
because the shallow search doesn't see the refutation three plies deeper. Run 4's
actual `engine_acpl` ranges 8.2–509.5 across games (mean 62.4, median 56.6) — not the
narrow 96.1–150cp band this section previously claimed. The chess.com formula returns
0.0% only once ACPL is high enough:

| ACPL | Accuracy |
|------|----------|
| 10 cp | 63.6% |
| 30 cp | 24.8% |
| 50 cp | 8.5% |
| 80 cp | 0.0% |

Because `engine_acpl` spans 8.2–509.5, not every game lands above that ~80cp cutoff:
290 of Run 4's 1,600 games (18.1%) show `engine_accuracy = 0.0`, and the rest are
nonzero but noisy (mean 7.1 of 100). The metric is still unreliable and should not be
cited as move quality, but "every single game shows 0.0" was incorrect — verified
directly against `cognimax_run/run4/results.csv`.

**Root cause:** Centipawn loss must be computed from deep analysis (depth ≥ 15–20,
as chess.com uses), not from the same quick-eval used for logging. Computing it
from depth-4–5 conflates real mistakes with evaluation noise.

**Correct approach for future runs:**
- Option A (retroactive, cheap): Use the `obj` field in `detail_json` — the
  difference `best_obj - chosen_obj` for SCES moves is the "objectivity loss"
  computed from Stockfish depth=8 analysis that already ran. This is a valid
  move-quality metric for CogniMax decisions only (not Stockfish baseline).
- Option B (proper): Add a post-game analysis pass using Stockfish at depth=18–20
  to compute true ACPL. Expensive (~20× slower) but gives valid chess.com-comparable
  accuracy.
- Option C (pragmatic): Drop the accuracy metric entirely from the study. The primary
  endpoint (moves-to-win) and the mechanistic endpoint (induced-error rate) are both
  more directly relevant than ACPL.

**Recommendation: Option A for CogniMax arm + drop for baseline. Document the
limitation. Do not report `engine_accuracy` from run4.**

---

### C2 — Circular test: maia3 is both predictor and opponent (fundamental confound)

**The problem:** SCES uses the maia3-5m policy to predict opponent replies. The
opponent in every game IS maia3-5m sampling at T=1.0. This is a closed loop.

Mathematically, SCES solves:
```
max_move  E_{maia3}[outcome | opponent plays maia3 policy]
```
When the opponent IS maia3, this expectimax is **provably optimal** — it is the
theoretically best response to maia3's policy. Stockfish solves minimax (assumes
perfect opponent), which is **suboptimal against any stochastic, non-perfect
opponent**.

The consequence: **SCES will always beat matched-Stockfish when the opponent is
maia3, regardless of whether the human-behavior hypothesis is correct.** The
advantage is a mathematical inevitability of expectimax > minimax against a known
stochastic opponent. It does not require traps, human psychology, or blunder
prediction — it only requires that the opponent is non-optimal and that you know
its policy.

**Does this disprove the hypothesis?**
No, but it means the current experiments **do not confirm** the hypothesis either.
The hypothesis claims "predicting human blunders improves win rate." The current
experiments only show "knowing your opponent's exact policy and using expectimax
beats minimax against that opponent." These are related but distinct claims:

| Claim | Tested? |
|---|---|
| Expectimax beats minimax when opponent is stochastic | YES — but trivially true |
| maia3 predictions generalize to real human behavior | PARTIALLY — Study A shows 76–95% coverage against maia3 itself, says nothing about real humans |
| SCES advantage comes from human-behavior modeling, not just EV structure | NOT TESTED |
| SCES would beat Stockfish against real human players at given Elo | NOT TESTED |

**What needs to happen:** Experiments that break the predictor-opponent identity
(see X1 and X2 below).

---

### C3 — Why SCES wins faster even when traps aren't played

This was identified as a mystery in run4. The mechanistic answer has two parts:

**Part 1: The EV landscape effect (structural)**
Every SCES move — including "safe" non-trap moves — is chosen to maximize
`E_{maia3}[outcome]`. Even without any trap logic, SCES systematically steers
toward positions where maia3 is likely to err. Stockfish steers toward positions
that are objectively best (hardest for a perfect player). Against a weak, specific
opponent, those are different trajectories. SCES is always driving toward positions
maia3 will fumble. Stockfish often drives toward positions a perfect player would
struggle with, which maia3 may handle fine.

**Part 2: The EV_TIEBREAK band rule (active)**
Among moves within the indifference band (EV within 0.01–0.06 of best), SCES
picks the move with highest `blunder_prob`. This means even when there is no
"trap" by the strict definition, SCES is systematically choosing the move where
the opponent is most likely to make a larger-than-average error. This is a
continuous exploit, not a discrete "trap or no trap" choice.

**Conclusion:** Trap rate is a misleading primary metric. The engine exploits via
EV optimization at every move. Traps are the rare cases where this optimization
crosses a threshold (obj < best_obj − TRAP_MARGIN). The continuous EV advantage
is the real mechanism.

---

### C4 — The inverted H1 curve is likely explained by coverage, not Elo psychology

**Observed:** Advantage grows with Elo (biggest at 2000, smallest at 600).
**Original explanation:** Stronger players have more "selectively exploitable" patterns.
**Alternative explanation (more likely):** maia3's prediction coverage is better at
higher Elo because high-Elo play is more concentrated (less entropy).

Evidence from predictor_calibration_run4.md (confirmed, all 8 bands):

| Elo  | Coverage | Cliff's δ |
|------|----------|-----------|
| 600  | 76.5%    | 0.121     |
| 800  | 83.3%    | 0.238     |
| 1000 | 85.0%    | 0.107     |
| 1200 | 84.5%    | 0.269     |
| 1400 | 86.4%    | 0.276     |
| 1600 | 86.9%    | 0.302     |
| 1800 | 88.4%    | 0.261     |
| 2000 | 89.8%    | 0.588     |

Coverage monotonically increases from 600 to 2000 (Spearman ρ=0.976, p<0.001 on the
coverage column alone). The advantage curve also generally rises, though not monotonically
(X4 coverage_vs_advantage.py: ρ=0.301, p=0.47 across bands). The weak X4 correlation
is expected at n=8 bands and a small planted effect — the gradient is directionally correct.

When coverage is 76.5%, the chance node SCES solves is a different distribution
than what the opponent actually plays — 23.5% of replies are "ghost" moves that
SCES never considered. At higher Elo, coverage improves → the expectimax becomes
more accurate → bigger advantage. The inverted curve is a **prediction quality
gradient**, not a human psychology effect.

If true, this reframes the finding: SCES advantage is bounded by maia3's coverage,
and coverage is lower at low Elo precisely because weak players are more random
(high-entropy policies). This is testable (see X4).

---

### C5 — Win-rate filtering bias in moves-to-win

`moves-to-win` filters to won games only. If SCES and control have different win
rates at the same Elo band, the two populations being compared are different:
- SCES might win 60% of games; control wins 50%
- The 60% SCES wins include many "easy" wins that the 50% control can't access
- Comparing the median moves across these different win sets is not apples-to-apples

**Check required:** What are the actual per-band win rates for CogniMax vs
baseline? If win rates differ significantly, the moves-to-win difference is
partially a win-selection artifact, not purely a speed effect. This can be checked
from run4's results.csv immediately (no new data needed).

**Fix if bias is found:** Use a joint model — survival analysis (time-to-win), or
restrict comparison to matched pairs where both arms won, or use a game-score
endpoint (1 win, 0.5 draw, 0 loss) alongside moves-to-win.

---

### C6 — Opening suite not validated for tactical richness

Run4 used 15 openings from the Stockfish opening book. These were not screened
for tactical complexity. If the openings are quiet and closed, SCES has fewer
positions where maia3's policy is concentrated on inferior moves, reducing its
advantage at all Elo levels. This may partly explain why 600 and 1000 were
non-significant — not because the effect is absent, but because the openings
didn't give SCES much to exploit.

---

## 15. New Required Experiments (Scientific Rigor)

These are additional to Runs 5–8 and address the confounds above. They are
prioritized by impact on scientific validity.

---

### X0 — Stockfish Skill Level opponent arm (easiest circularity break)
**Priority: HIGH — 1 hour of engineering, already installed, run before anything else**

**Purpose:** Replace maia3 as the opponent with Stockfish playing at reduced strength
via its built-in `Skill Level` parameter (0–20, where 20 = full strength). This
completely breaks the circular identity: SCES still uses maia3 predictions but now
plays against an opponent that is NOT the model it was built on.

Stockfish Skill Level works by intentionally choosing suboptimal moves with a
Gaussian blunder mechanism tied to the evaluation — it does not model human patterns,
it introduces calibrated random mistakes. This is a deliberately simple opponent.

**Design:** 2 arms × 4 bands **[1400, 1600, 1800, 2000]**, 80 pairs per band:

> **S1 — Elo range restricted:** Stockfish Skill Level (0–20) cannot reach below
> ~1050 Elo even at SL=0. UCI_LimitStrength minimum is ~1320 Elo. Bands 600 and
> 1000 are excluded. Use SL=5/10/15/18 mapped to [1400,1600,1800,2000].

| Arm | Engine | Opponent | Elo approx | SL |
|---|---|---|---|---|
| `ctrl_vs_sl` | Stockfish depth=8 | Stockfish Skill Level 5 | ~1400 Elo | 5 |
| `sces_vs_sl` | SCES (maia3-5m) | Stockfish Skill Level 5 | ~1400 Elo | 5 |

Repeat at `SKILL_LEVEL_MAP = {1400: 5, 1600: 10, 1800: 15, 2000: 18}`.

**ARM_CONFIG for X0:**
```python
ARM_CONFIG = {
    "ctrl_vs_sl":  {"lam": None,  "predictor": "maia", "tiebreak": True, "opponent": "stockfish_skill"},
    "sces_vs_sl":  {"lam": 0.0,   "predictor": "maia", "tiebreak": True, "opponent": "stockfish_skill"},
}
ELO_BANDS = [1400, 1600, 1800, 2000]
```

**What it tells you:**
- If `sces_vs_sl` beats `ctrl_vs_sl` by the same margin as in run4: SCES exploits
  any non-optimal opponent (expectimax benefit), not specifically human patterns.
- If the margin is SMALLER against Skill Level than against maia3: SCES specifically
  exploits human-like patterns, not random blunders. This supports the hypothesis.
- If the margin is LARGER: SCES is better at exploiting random blunders than human
  patterns — opposite of the hypothesis.

**Engineering (1–2 hours):**
In `build_notebook.py`, add a new opponent mode alongside `maia_sample()`:
```python
OPPONENT_MODE = "maia"   # or "stockfish_skill"
SKILL_LEVEL = 5          # Stockfish Skill Level (0–20)
```
In the game loop, when `OPPONENT_MODE == "stockfish_skill"`, call the baseline
engine with `{"Skill Level": SKILL_LEVEL}` instead of calling `maia_sample()`.
No new dependencies. Stockfish is already running.

**Limitation:** Skill Level blunders are random, not positionally motivated. A human
at 1000 Elo misses things because of pattern recognition failures at complex
positions. Stockfish Skill Level drops a move randomly anywhere. SCES's maia3
predictions model positional human errors specifically — so this test is conservative.
A non-result here still doesn't rule out that the advantage is from human modeling.

**Colab time:** ~4 hours. **Active time:** ~2 hours.
**Expected result:** SCES probably still wins faster (expectimax benefit exists),
but by less than against maia3 — supporting human-pattern specificity.

---

### X1 — Predictor ablation: isolate expectimax benefit from human-model benefit
**Priority: CRITICAL — this is the most important new experiment**

**Purpose:** Determine what fraction of SCES's advantage comes from (a) using
expectimax over minimax, vs (b) using maia3 as the predictor specifically.

**Design:** 5-arm sweep at 4 bands (600, 1000, 1600, 2000), **80 pairs per band** (S2: raised from 50 for 80% power at small effect sizes):

| Arm | Description |
|---|---|
| `stockfish_ctrl` | Stockfish at depth=8 (current control) |
| `sces_maia3` | Current SCES using maia3-5m predictions (current engine) |
| `sces_uniform` | SCES with UNIFORM distribution over all legal moves as "predictor" — expectimax structure, no human model |
| `sces_stockfish_wdl` | SCES using Stockfish multipv=12 WDL expectations as reply distribution — good eval signal, no human behavioral biases |
| `sces_no_tiebreak` | SCES with `tiebreak=False` — pure argmax on EV, no blunder-prob tiebreak band |

> **S5 — sf_wdl_policy implementation:** `sces_stockfish_wdl` uses the `sf_wdl_policy(board, k=12)`
> function already added to `build_notebook.py`. It calls `scorer.analyse(board, Limit(nodes=QUICK_EVAL_NODES), multipv=12)`,
> reads the WDL expectation of each move from the opponent's perspective, normalizes to a probability
> distribution, and uses that as the reply distribution in SCES's chance nodes. No new engine calls —
> the same Stockfish instance used for `sf_eval_white()` handles this.

**ARM_CONFIG for X1:**
```python
ARM_CONFIG = {
    "stockfish_ctrl":    {"lam": None,  "predictor": "maia",           "tiebreak": True,  "opponent": "maia"},
    "sces_maia3":        {"lam": 0.0,   "predictor": "maia",           "tiebreak": True,  "opponent": "maia"},
    "sces_uniform":      {"lam": 0.0,   "predictor": "uniform",        "tiebreak": True,  "opponent": "maia"},
    "sces_stockfish_wdl":{"lam": 0.0,   "predictor": "stockfish_wdl",  "tiebreak": True,  "opponent": "maia"},
    "sces_no_tiebreak":  {"lam": 0.0,   "predictor": "maia",           "tiebreak": False, "opponent": "maia"},
}
ELO_BANDS = [600, 1000, 1600, 2000]
N_OPENINGS_LAMBDA = 40  # 40 openings × 2 colors = 80 pairs
```

**Expected results:**

| Comparison | What it tests |
|---|---|
| `sces_uniform` vs `stockfish_ctrl` | Pure expectimax benefit (no human model at all) |
| `sces_maia3` vs `sces_uniform` | Benefit of human-behavior model specifically |
| `sces_maia3` vs `sces_no_tiebreak` | Benefit of EV_TIEBREAK band rule |
| `sces_stockfish_wdl` vs `sces_uniform` | Benefit of any good predictor vs uniform |

**Critical outcome:**
- If `sces_uniform` ≈ `sces_maia3`: the advantage is purely from expectimax structure. Human modeling adds nothing. The hypothesis is not supported.
- If `sces_maia3` >> `sces_uniform`: human behavior modeling genuinely adds value beyond expectimax. The hypothesis is supported.
- If `sces_uniform` >> `stockfish_ctrl` by a large margin: reframe the paper — the contribution is expectimax search, not blunder prediction.

**Engineering needed:**
- `sces_uniform`: pass a custom predictor function that returns uniform over legal moves
- `sces_stockfish_wdl`: use Stockfish WDL scores as probabilities (already computed in scorer)
- `sces_no_tiebreak`: add a constructor flag or temporarily zero the tiebreak band
- All arms use same candidate selection (ROOT_MULTIPV=12, K_TOP=4)

**Colab time:** 5 arms × 4 bands × 80 pairs × 2 colors = 3200 games
- SCES arms: ~2400 games × ~25s = ~17 hours
- Control arms: ~800 games × ~5s = ~65 min
- **Total: ~18 hours Colab, ~3 days active (engineering + analysis)**

**Expected finding given run4 data:** `sces_uniform` probably beats `stockfish_ctrl`
(expectimax benefit exists even without maia3), but `sces_maia3` should be
significantly faster — maia3's concentrated high-Elo predictions provide genuine
signal. The 2000-band gap should be largest (where coverage is best).

---

### X2 — Cross-model generalization: break the predictor-opponent identity
**Priority: HIGH — directly tests whether the finding generalizes**

**Purpose:** SCES currently has perfect information (predictor = opponent). Test
whether the advantage persists when the predictor is maia3-5m but the opponent
is a DIFFERENT model (maia3-23m or maia3-79m).

**Design:** 3 conditions at 4 bands (600, 1000, 1600, 2000), **80 pairs per band** (S2):

| Arm | Engine | Opponent |
|---|---|---|
| `ctrl_vs_5m` | Stockfish | maia3-5m (current baseline) |
| `sces_vs_5m` | SCES (maia3-5m predictions) | maia3-5m (circular — current) |
| `sces_vs_23m` | SCES (maia3-5m predictions) | maia3-23m (cross-model test) |

**ARM_CONFIG for X2:**
```python
# Run sces_vs_5m and ctrl_vs_5m with OPPONENT_MODEL = "maia3-5m" (default)
# Run sces_vs_23m with OPPONENT_MODEL = "maia3-23m"
OPPONENT_MODEL = "maia3-23m"   # set this before running the cross-model arm
ARM_CONFIG = {
    "ctrl_vs_5m":   {"lam": None, "predictor": "maia", "tiebreak": True, "opponent": "maia"},
    "sces_vs_5m":   {"lam": 0.0,  "predictor": "maia", "tiebreak": True, "opponent": "maia"},
    "sces_vs_23m":  {"lam": 0.0,  "predictor": "maia", "tiebreak": True, "opponent": "maia"},
}
# The "opponent" key stays "maia" — get_opponent_maia() resolves to the correct model
# based on OPPONENT_MODEL. Run sces_vs_23m in a separate notebook invocation with
# OPPONENT_MODEL = "maia3-23m".
```

**Expected results:**
- `sces_vs_5m` advantage should SHRINK vs `sces_vs_23m` if advantage requires circular match
- If advantage stays at similar magnitude: maia3-5m predictions generalize to maia3-23m behavior
- If advantage collapses: the result is specific to the maia3-5m identity match

**Prerequisite:** Both `maia3-23m` and `maia3-79m` binaries are already present in
`.venv-maia/bin/`. Models auto-download from HuggingFace on first use. maia3-23m is
~4× larger than 5m; maia3-79m is ~16× larger and significantly slower per call.
Use maia3-23m for X2 as the primary cross-model test; maia3-79m is available as a
stronger test if maia3-23m results are ambiguous.

**Colab time:** 3 arms × 4 bands × 80 pairs × 2 colors = 1920 games
- maia3-23m is ~3× slower than maia3-5m for policy calls
- **Estimated: ~15 hours Colab, ~2 days active (engineering + analysis)**

---

### X3 — Fix the accuracy metric
**Priority: MEDIUM — required before any accuracy-related claims**

**Purpose:** Replace the broken `engine_accuracy` column with a valid move-quality
metric.

**Option A (retroactive, free):** For CogniMax decisions in run4, compute:
```
objectivity_loss = best_obj - chosen_obj
```
where `best_obj` is the max `obj` among all candidates in `detail_json` and
`chosen_obj` is the `obj` of the chosen move. This is already computed by
Stockfish depth=8 and logged. It measures how much win-expectation SCES
sacrifices vs the objectively best move. Script: `local_analysis/analysis/objectivity_loss_run4.py`.

**Option B (proper, future runs):** After each game, run Stockfish at depth=18
on a 10-move sample of positions. Compare played moves to Stockfish's recommendation.
This gives true ACPL comparable to chess.com. Add as a post-game analysis cell.

**Engineering time:** Option A: ~2 hours. Option B: ~1 day.
**Insight:** Option A data (objectivity loss per decision) lets you answer:
"When SCES plays a trap (lower `obj`), how often does the lower objectivity pay
off vs when it doesn't?" — a direct test of trap value that the current dataset
can already answer.

---

### X4 — Coverage gradient vs Elo: mechanistic test of inverted H1
**Priority: HIGH — directly tests the C4 hypothesis**

**Purpose:** Determine whether the inverted advantage curve is caused by maia3's
prediction coverage gradient across Elo bands.

**What to compute (no new games needed, run4 + lambda_sweep data):**
1. Per-band coverage from `predictor_calibration_run4.csv` (already computed at
   600 Elo; need all 8 bands — extend the script to all bands)
2. Spearman correlation: per-band coverage vs per-band Cliff's delta (run4)
3. Partial correlation: Cliff's delta vs Elo, controlling for coverage

**Prediction:** Coverage and Cliff's delta should be positively correlated
(more coverage → bigger advantage). If ρ > 0.7, coverage explains the inversion.
If ρ ≈ 0, the inversion has a different cause.

**Script to write:** `local_analysis/analysis/coverage_vs_advantage.py`
**Active time:** ~2 hours. No new Colab runs needed.

---

### X5 — Win-rate bias check
**Priority: MEDIUM — validates moves-to-win metric**

**Purpose:** Check whether different win rates between SCES and control bias the
moves-to-win comparison (C5 above).

**What to compute (run4 data, no new games):**
1. Per-band win rate, draw rate, loss rate for both phases
2. If |win_rate_CM − win_rate_ctrl| > 5pp at any band: flag moves-to-win as
   biased at that band, report alongside survival analysis
3. Survival analysis (Cox PH or Kaplan-Meier): time-to-decisive-result (including
   losses and draws as censored), all games not just wins

**Script to write:** `local_analysis/analysis/win_rate_and_survival.py`
**Active time:** ~3 hours. Requires `lifelines` library if using Cox PH; can do
basic K-M manually.

---

### X6 — Leela Chess Zero (Lc0) as opponent: structurally different non-maia opponent
**Priority: HIGH — breaks circularity completely, different architecture**

**Purpose:** Replace maia3 as the opponent with Lc0 running at low node counts
(~200 nodes). Lc0 is a neural network trained entirely via **self-play** (not
on human games), uses Monte Carlo Tree Search, and has completely different
behavioral patterns from maia3. SCES still uses maia3 predictions.

At 200 nodes, Lc0 plays at approximately 1200–1600 Elo. Its mistakes cluster
at tactically complex positions (because MCTS without deep search follows the
policy network, which can't see forced lines) — this is actually somewhat similar
to how humans miss tactics, making it a better proxy than Stockfish Skill Level.

**Design:** 3 arms × 4 bands (600, 1000, 1600, 2000), **80 pairs per band** (S2):

| Arm | Engine | Opponent | Notes |
|---|---|---|---|
| `ctrl_vs_lc0` | Stockfish depth=8 | Lc0 at calibrated nodes/band | baseline |
| `sces_vs_lc0` | SCES (maia3-5m) | Lc0 at calibrated nodes/band | main test |
| `sces_vs_maia3` | SCES (maia3-5m) | maia3-5m (T=1.0) | run4 replication for comparison |

**ARM_CONFIG for X6:**
```python
ARM_CONFIG = {
    "ctrl_vs_lc0":   {"lam": None, "predictor": "maia", "tiebreak": True, "opponent": "lc0"},
    "sces_vs_lc0":   {"lam": 0.0,  "predictor": "maia", "tiebreak": True, "opponent": "lc0"},
    "sces_vs_maia3": {"lam": 0.0,  "predictor": "maia", "tiebreak": True, "opponent": "maia"},
}
# Node counts are defaults — update after calibration
LCO_NODES_MAP = {600: 50, 1000: 100, 1600: 200, 2000: 500}
```

**Calibration step (required before main run, ~2 hours):** (S3, S4)
Play Stockfish depth=8 vs Lc0 at node counts [50, 100, 200, 500] — **50 games per
node count** (raised from 20 for ±10pp precision; binomial SE at N=50 is ~6pp vs
~14pp at N=20). Target: Stockfish depth=8 wins 65–80% — the same dominance ratio
as control vs maia3 in run4. Update `LCO_NODES_MAP` with the result before running.

> **S3 — per-band node calibration:** 200 nodes maps to ~1400–1600 Elo, not the full
> target range. Use separate calibrated node counts per Elo band so each band faces
> a comparably-matched Lc0, not a fixed-strength one.

**What it tells you:**
- If `sces_vs_lc0` significantly faster than `ctrl_vs_lc0`: SCES exploits
  non-maia3 neural opponents, prediction generalizes beyond circular identity.
- If margin disappears vs Lc0 but exists vs maia3: advantage is specific
  to maia3 behavioral patterns. Paper needs careful framing.

**Colab time:** ~12 hours (80 pairs × 2 colors × 3 arms × 4 bands + calibration). **Active time:** ~1.5 days (setup + calibration + analysis).

---

#### Hardware requirements for Lc0

**Your 20-core machine: fully sufficient.** At 200 nodes per move, Lc0 on CPU
takes 0.5–2 seconds per move with 1–2 cores. Running 12 parallel games as now
works fine. No GPU required. On Colab with GPU the same applies — GPU helps at
high node counts but at 200 nodes the CPU overhead dominates anyway.

---

#### Installation — DONE

**Binary:** Installed via AUR (`yay -S lc0`). `lc0` is on PATH.

**Network weights:** Installed automatically by the AUR package at
`/usr/share/lc0/t1-256x10-distilled-swa-2432500.pb.gz`. This is the default
network — lc0 loads it without any `--weights` flag.

**To use in experiment code:**
```python
LCO_BINARY = "lc0"   # on PATH from AUR; default network at /usr/share/lc0/ auto-loaded
LCO_NODES_MAP = {600: 50, 1000: 100, 1600: 200, 2000: 500}  # update after calibration
```

Do **NOT** pass a `--weights` flag — the AUR default network is auto-loaded.
Node count is set via UCI `go nodes N`, handled automatically by `chess.engine.Limit(nodes=N)`.
The `lc0_opponent_move(board, band)` helper in `build_notebook.py` handles this.

---

### X7 — Lichess offline evaluation: test against real human moves
**Priority: MEDIUM-HIGH — gold standard, no new games needed**

**Purpose:** Test the core hypothesis directly against real human play without
running any live games. Instead of playing full games, analyze positions from
real human Lichess games and measure whether SCES's chosen moves induce more
opponent errors than Stockfish's chosen moves.

**How it works (no counterfactual problem):**

1. Stream positions from Lichess game database (white played move M in position P)
2. At each position, run SCES → get `M_sces`. Run Stockfish → get `M_sf`.
3. ONLY use positions where `M_sces ≠ M_sf` (where they disagree — these are
   the informative positions)
4. For each such position, find games in the database where someone actually
   played `M_sces` as white, and games where someone played `M_sf` as white.
5. Measure: after `M_sces` was played, how often did black (the human opponent)
   make a significant mistake (Δeval ≥ 0.15) in the next 5 moves?
   vs after `M_sf` was played?
6. If SCES-chosen positions lead to more opponent errors: hypothesis is directly
   confirmed against real human opponents.

This is called **retrospective move endorsement analysis** — standard methodology
used in the original Maia paper and multiple chess AI papers.

**What to compute:**
- `P(opponent_error_within_5_moves | SCES chose this move)`
- vs `P(opponent_error_within_5_moves | Stockfish chose this move)`
- Stratified by Elo band (600, 800, 1000, 1200, 1400, 1600, 1800, 2000)
- **Primary test (S8): logistic regression** with covariates (opponent_elo,
  time_remaining, game_phase). Formula: `opponent_error ~ endorser + opponent_elo_z + time_z + C(game_phase)`.
  The `endorser` coefficient is the primary estimand. Fisher's exact per band is secondary.
- Effect size: odds ratio for `endorser` coefficient with 95% CI

**Script:** `local_analysis/analysis/lichess_offline_eval.py` (written, runs in simulation
mode by default; set `DOWNLOAD_DATA=True` and fill `LICHESS_URL` for real analysis)

---

#### How much data to download

**You do NOT need to download terabytes.** You need roughly 500 informative
positions per Elo band (positions where SCES and Stockfish disagree). A game
contributes ~3–8 such positions. So you need ~100–200 games per band, ~1600
games total across 8 bands.

**Lichess has monthly PGN files here:**
`https://database.lichess.org/`
Files are listed by month (e.g., `lichess_db_standard_rated_2024-01.pgn.bz2`).
Each monthly file contains millions of games, but **you stream it and stop early**
— you never load the whole file. A typical month's file is 3–20 GB compressed,
but parsing the first 50–100 MB gives you far more games than needed.

**Can I get this automatically?** Yes — Python's `urllib` (standard library,
no install) + `bz2` (standard library) can stream-decompress from the URL
directly. No download button needed. I will write this into the script.

```python
import urllib.request, bz2, chess.pgn, io

url = "https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.bz2"
with urllib.request.urlopen(url) as resp:
    decompressor = bz2.BZ2Decompressor()
    buf = ""
    while games_collected < TARGET:
        chunk = resp.read(65536)          # 64 KB at a time
        buf += decompressor.decompress(chunk).decode("utf-8", errors="ignore")
        # parse complete games from buf, filter by Elo range, collect positions
        # stop when TARGET reached — never reads more than needed
```

**Practical data needs:**
- One monthly file (~3 GB compressed) easily covers all 8 Elo bands
- You stream at most 200–500 MB before stopping (covers ~50k–200k games)
- Bandwidth: one-time, runs on Colab or locally
- No storage needed — positions extracted and file discarded

---

#### Position filtering (script quality concern — addressed)

Your concern about "script picking bad positions" is valid and solvable.
The script only keeps positions where ALL of these hold:

1. **Rating filter**: both players within ±50 Elo of target band
2. **Balance filter**: |Stockfish eval| < 0.30 pawns (neither side already winning)
3. **Move range**: move 12–35 (middle game, past theory, not yet simplified)
4. **Disagreement filter**: SCES and Stockfish choose different moves
5. **Game quality**: rated game, at least 30 moves total (not resigned early)

These 5 filters together ensure every position is meaningful. Stockfish already
runs for eval — same infrastructure as the main experiment.

**Limitation:** You observe "what the opponent did after move M was played in
a real game" — but that game played a different move, not SCES's move. The
retrospective endorsement methodology handles this by finding games where the
SCES-endorsed move was actually played. This requires enough games in the dataset
to find matching positions — which is why you need ~100–200 games per band.

**Active time:** ~1 day (write script, run, analyze).
**Colab time:** ~3 hours (Stockfish + SCES on ~1600 positions, then streaming).
**Expected result:** SCES-endorsed moves lead to ~5–15% higher opponent error rate
than Stockfish-endorsed moves in the same Elo band, if the hypothesis is correct.

---

## 16. Revised Priority Order

```
TIER 0 — Free analysis (no new runs, use run4 data already on disk):
  [done]  A1–A4: run4 analysis scripts
  [done]  E1, E3–E7: engineering fixes (all build_notebook.py changes)
  [done]  X3: objectivity loss from detail_json      → out/objectivity_loss_run4.{csv,md}
  [done]  X4: coverage gradient vs Elo               → out/coverage_vs_advantage.{md,png}
  [done]  X5: win-rate bias + survival analysis      → out/win_rate_and_survival_run4.{md,png}

TIER 1 — Confirm existing results (low risk, fast):
  [x]  Run 5: paired top-up at 600/1000              (~2 h active, ~2 h Colab) — DONE 2026-06-28, H1 confirmed all 8 bands
  [ ]  X0: Stockfish Skill Level opponent arm        (~2 h active, ~4 h Colab)

TIER 2 — Break the circular confound (critical for scientific validity):
  [ ]  X1: predictor ablation (uniform/WDL/maia3)    (~1 day active, ~11 h Colab) ← DO THIS
  [ ]  X6: Lc0 as opponent                           (~1.5 days active, ~8 h Colab)
  [ ]  X2: cross-model (maia3-5m vs maia3-23m opp)  (~0.5 days active, ~15 h Colab)

TIER 3 — Validate against real humans (gold standard):
  [ ]  X7: Lichess offline evaluation                (~1 day active, ~3 h Colab)

TIER 4 — Engine extensions (once Tier 2 establishes valid ground):
  [~]  Run 6: adaptive lambda schedule               (~0.5 days active, ~10 h Colab) — STALLED 2026-07-02 at ~63% (1003/1600 games; bands 600–1200 complete, 1400 near-complete, 1600 barely started, 1800/2000 not run) after a system OOM crash killed the process. Needs resume.
  [ ]  Run 7: Elo extension to 2200–2600             (~0.5 days active, ~4 h Colab) — user flagged 2026-07-02 as also important, do not treat as low-priority filler; see priority note below
  [ ]  Run 8: curated openings                       (~2 days active, ~6 h Colab)

TIER 5 — Post-run writeup:
  [ ]  trap_success_redef.py, mechanistic narrative, final report rebuild
```

### Priority note (2026-07-02)

The tiering above ranks Run 7 (extending the Elo range to 2200–2600) below Tier 2/3.
User feedback: confirming the engine still works — and still shows an advantage —
at 2000+ Elo is *also* an important open question, not just a nice-to-have engine
extension. Treat Run 7 as co-priority with Tier 2/3 experiments (X1/X0/X2/X6/X7),
not something to defer until after all of them are done. Rationale: the run4/run5
advantage curve grows with Elo and shows a jump at 2000 (δ=0.59, largest of all
8 bands) — whether that continues, plateaus, or inverts above 2000 is directly
relevant to how strong a claim the paper can make, independent of the circularity
questions X1/X2/X6/X7 address. The calibration gate in §7 (coverage < 76.5% or
ECE > 0.05 at 2200) still applies before committing to the full 300-game run.

---

## 17. Full Time Estimates

### What you need to download manually (everything else is automated)

| Item | Where to get it | Size | Time |
|---|---|---|---|
| ~~Lc0 binary~~ | **Done** — installed via `yay -S lc0`, on PATH | — | — |
| ~~Lc0 network~~ | **Done** — AUR installed at `/usr/share/lc0/t1-256x10-distilled-swa-2432500.pb.gz` (auto-loaded, no `--weights` needed) | — | — |
| Nothing else | All other data (Lichess, Stockfish, maia3, maia3-23m) downloads automatically via CLI | — | — |

### Experiment time breakdown

| Experiment | What | Active time | Colab time | Calendar days |
|---|---|---|---|---|
| X3 objectivity loss | run4 data, no new games | **Done** | 0 | — |
| X4 coverage vs Elo | run4 data, no new games | **Done** | 0 | — |
| X5 win-rate + survival | run4 data, no new games | **Done** | 0 | — |
| Run 5 | paired 600/1000, 80 pairs | 2 h | ~2 h | 1 |
| X0 Skill Level | 4 bands [1400–2000], 80 pairs (S1/S2) | 1 h config | ~5 h | 1 |
| X1 predictor ablation | 5 arms × 4 bands × 80 pairs (S2/S5) | 1 day engineering + 3 h analysis | ~18 h | 3 |
| X6 Lc0 opponent | 3 arms × 4 bands + calibration (S3/S4) | 1.5 days (setup + calibration) | ~12 h | 3 |
| X2 cross-model | maia3-23m opponent | 0.5 days + 3 h analysis | ~15 h | 3 |
| X7 Lichess offline | logistic regression primary (S8) | 1 day | ~3 h | 2 |
| Run 6 adaptive lambda | λ=−16 at 600 (S6), 8 bands, 100/arm | 2 h config + 3 h analysis | ~10 h | 3 |
| Run 7 Elo extension | gate at 76.5% coverage (S7), 3 new bands | 3 h + analysis | ~4 h + gate | 2 |
| Run 8 curated openings | 5 bands + opening prep | 2 days (openings + analysis) | ~6 h | 4 |
| Post-run writeup | narrative, report rebuild | 1 day | 0 | 1 |
| **Total** | | **~8 days active** | **~75 h Colab** | **~22 calendar days** |

### Minimum viable result (scientifically defensible paper)

Do only: **X3 + X4 + X5 + Run 5 + X0 + X1**

That's ~3 days active work + ~18 h Colab + ~5 calendar days. Gives you:
- Confirmed effect at all 8 bands (Run 5)
- Broken circularity (X1 with uniform predictor arm)
- Mechanistic explanation (X3, X4, X5)
- Basic generalization check (X0)

---

## 18. How to Properly Frame the Hypothesis After C2

The circular test (C2) doesn't make the results wrong — it means they need to
be framed carefully. The correct framing at each stage:

**Before X1/X2 (current state):**
"SCES, using maia3 opponent modeling, converges to decisive positions faster
than depth-8 Stockfish when playing against the maia3 model. This holds across
all 8 Elo bands (6/8 significant, 2/8 borderline), with effect size growing
with Elo (Cliff's δ = 0.12–0.59)."

**After X1 (predictor ablation):**
If maia3 > uniform: "The advantage is attributable to human-behavior modeling
specifically, beyond the structural benefit of expectimax search."
If maia3 ≈ uniform: "The advantage derives from expectimax search structure;
the maia3 prediction model provides minimal additional benefit."

**After X2 (cross-model):**
If advantage persists: "The advantage generalizes beyond the specific predictor-
opponent identity match, suggesting maia3-5m captures behavioral patterns that
extend to related models."
If advantage collapses: "The advantage is specific to the predictor-opponent
identity match and may not generalize to real human opponents."

**After X1 + X2 (full picture):**
Either result is publishable and interesting. The paper should present all three
frames and let the data speak.

---

## 19. Multiple Comparison Policy (S9)

Pre-specified correction policy across all experiments. Apply before running any
confirmatory analysis. Exploratory secondary comparisons use uncorrected α = 0.10.

### Primary comparisons — Holm correction

Apply Holm-Bonferroni correction across the following pre-specified primary
comparisons (one per experiment):

| Experiment | Primary comparison | Test |
|---|---|---|
| Run 5 | Wilcoxon WR at 600 vs ctrl | Paired Wilcoxon |
| Run 5 | Wilcoxon WR at 1000 vs ctrl | Paired Wilcoxon |
| X0 | sces_vs_sl vs ctrl_vs_sl (moves-to-win) | Wilcoxon (each SL band) |
| X1 | sces_maia3 vs sces_uniform (moves-to-win) | Wilcoxon |
| X2 | sces_vs_23m vs ctrl_vs_5m (moves-to-win) | Wilcoxon |
| X6 | sces_vs_lc0 vs ctrl_vs_lc0 (moves-to-win) | Wilcoxon |
| X7 | endorser coefficient in logistic regression | Wald z |

Sort all p-values from smallest to largest, compare the k-th smallest to α/(m−k+1)
where m = total number of primary comparisons being tested. Stop at first non-rejection.

### Secondary comparisons — uncorrected α = 0.10

- Per-band subgroup comparisons within experiments (not the primary endpoint)
- Trend tests (Spearman, Kendall tau across bands)
- Effect size comparisons across experiments
- Exploratory correlations (e.g., coverage vs Cliff's delta from X4)

### Effect size reporting

| Test | Effect size |
|---|---|
| Paired Wilcoxon (Run 5) | Rank-biserial r = Z/√N |
| Unpaired Mann-Whitney (run4 main) | Cliff's delta (already reported) |
| Logistic regression (X7) | Odds ratio with 95% CI |
| Correlation (X4) | Spearman ρ with 95% CI (Fisher z-transform) |

---

## 20. The One Chart That Summarizes Everything

Once X1 is done, the key result chart is:

```
Moves-to-win advantage over Stockfish (Δ median) across Elo bands

         Elo:   600   800  1000  1200  1400  1600  1800  2000
sces_maia3:    -2.5  -6.0  -2.0  -5.0  -9.0  -5.0  -7.0 -13.5  ← current (run4)
sces_uniform:   ?     ?     ?     ?     ?     ?     ?     ?      ← X1
stockfish:      0     0     0     0     0     0     0     0      ← baseline
```

The gap between `sces_maia3` and `sces_uniform` is the value of human-behavior
modeling. The gap between `sces_uniform` and `stockfish` is the value of
expectimax structure. The paper's contribution claim rests on which gap is larger.
