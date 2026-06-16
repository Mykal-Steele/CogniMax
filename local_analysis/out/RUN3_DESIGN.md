# RUN3 — Full-Experiment Design (evidence-gated)

*Drafted 2026-06-12 while sweep2 ran. **UPDATE: sweep2 landed the same day — all ⛩ gates are now RESOLVED in `out/sweep2_decision.md`, which supersedes the gate table below. Final config: adopt the candidate bundle (PROB_THRESHOLD 0.05, LEAF_NODES 10000, EV_TIEBREAK_MAX 0.06); keep all other defaults.** Main-project edits (§4 + opening-suite pairing §2b) may now proceed.*

*This file owns the run3 decisions. Evidence lives in FINDINGS.md (cited by section); numbers are restated here only where the number itself is the decision.*

## 1. Configuration decision procedure

A knob changes from its default ONLY if both gates pass; otherwise keep default and record why in this file:

- **Gate S (sweep2):** the arm matched/beat the default arm on moves-to-win in the right direction (Cliff's delta), with no trap-rate collapse.
- **Gate L (local):** the matching local study independently supports the change.

| Knob | Default | Candidate | Gate L status | Gate S |
|---|---|---|---|---|
| LEAF_NODES | 20000 | 10000 (maybe 6000) | ✅ C: eval error ≪ decision margins at both (FINDINGS §1.3) | ⛩ P1 |
| PROB_THRESHOLD | 0.02 | 0.05 | ⚠️ A+R7a: coverage already weak at 600 (FINDINGS §1.2, §3.5) — adopt only if the 600-shape arm shows no harm | ⛩ P2 |
| K_TOP | 4 | 6 | ✅ D: top-4 misses deep-best in ~17–22% of positions (FINDINGS §1.4) | ⛩ P3 |
| K_PROVOCATIVE | 4 | keep 4 | ✅ R3: trap-zone supply ~6.5 pool moves at default — the mechanism always has material (FINDINGS §3b) | ⛩ P4 |
| EV_TIEBREAK_MAX | 0.04 | keep 0.04 | ✅ R1: 0.06/0.08 near-replicates — no reason to change; never set MIN=0 (FINDINGS §3.4, §3.6) | ⛩ P6 (expected no-change) |
| MAX_SACRIFICE | 0.15 | **keep 0.15** | ✅ R3: nearly inert across 0.08–0.30 — empirically uncritical (FINDINGS §3b) | n/a — resolved locally |
| ROOT_MULTIPV | 12 | **16** (consider) | ✅ R3: 12→16 = +1.9pp deep-best retention, bigger gain at low bands, for one wider depth-8 root search (FINDINGS §3b). Pair with K_TOP=6 if P3 confirms | n/a — local decision; note in run3 config rationale |
| QUICK_EVAL_NODES | 10000 | **keep 10000** | ✅ R4: label agreement adequate at 10k (FINDINGS §3c) | n/a — resolved locally |
| DEPTH_LIMIT | 3 | keep 3 | B/P5: sweep2's depth arms are unpowered; do not change on their evidence (FINDINGS §1.5) | ⛩ |
| Composite candidate config | — | adopt iff it beat the **control** at 800 (sweep2 primary endpoint) AND survives the 600-shape check | — | ⛩ P7 |

## 2. Bands, game counts, baseline

- Bands: 600–2000 every 200 (as in build_notebook.py — 8 bands; plan.md's 5-band list is stale and should be fixed when plan.md is next edited).
- **Game counts: 150/arm at 600 and 800; 100/arm at 1000–2000.** Rationale: per-band tests at 600/800 cannot reach significance for the observed 1–2-move deltas at any feasible n (FINDINGS §1.5); 150 games instead powers the per-move endpoints and the curve trend. Total = 2×(2×150+6×100) = 1800 games, resumable.
- **Control (user decision, 2026-06-12): full-strength Stockfish at matched depth (`CONTROL_DEPTH = CANDIDATE_DEPTH = 8`) at every band — no Elo-weakened Stockfish anywhere.** Equal search budget, different selection policy: the fair test of "CogniMax beats low-Elo maia faster than an equally-resourced Stockfish, and trap usage decays with Elo". This matches what the current code already does (build_notebook.py:1145); the blend/Skill-0 machinery is run1-era history and study E (blend calibration) is cancelled.

## 2b. Unbiased comparison protocol (added 2026-06-12, user request: "unbias the experiment")

Two bias risks identified and addressed:

1. **Floor effect at low Elo**: weak opponents lose fast to ANY engine, so moves-to-win is compressed exactly where H1 predicts the largest advantage — a shrinking measured advantage at 600 could be an artifact of short games, not weak exploitation. Mitigations: (a) the **eval-slope endpoint** (win-expectation gained per ply over the first 30 plies) has no length floor and is reported alongside moves-to-win at every band; (b) the trend test is the primary claim, not any single band.
2. **Unpaired variance**: independent games waste power (SD ≈ 8 moves). **run3 adopts the engine-testing industry standard: a shared opening suite.** Per band, N opening lines (6 plies of maia3-vs-maia3 at the band's Elo, seeded, deduplicated); CogniMax and the control play the SAME openings with the SAME colors and per-game opponent RNG seeds; the analysis is per-opening **paired differences** (Wilcoxon signed-rank / paired permutation). Pairing typically cuts variance several-fold — more power than raising game counts, at zero compute cost.

This protocol is implemented and being piloted locally with the real engines (`local_paired_experiment.py`, real maia3-CPU + Stockfish 18, bands 600/1600) — results in `out/local_pilot/` when complete. The same opening-suite mechanism goes into build_notebook.py's game loop as part of the §4 edits (suite generated once, stored in config for reproducibility).

**Standards mapping (for the report's methods section):**
| Design element | Standard it follows |
|---|---|
| Shared opening suite, both colors per opening | Engine-testing practice (fishtest/TCEC/cutechess paired books) |
| Openings sampled from the human model at the band's own Elo | Ecological validity — openings are real skill-conditioned play, not an arbitrary book |
| Eval-window filter on suite (±1.5 pawns, depth 16, no mate scores; rejections logged in `opening_audit_*.json`) | Opening-book balance control; prevents decided-at-start pairs (the unfiltered 600 suite contained a forced-mate line — caught by audit) |
| Analysis code frozen before data complete (`local_pilot_analysis.py` header) | Analysis preregistration |
| Endpoints: paired Wilcoxon (exact, pratt zeros), Holm within family, bootstrap CIs, effect sizes | Standard nonparametric paired inference (conventions verified against current scipy docs) |
| E2 shape question two-sided by design | Equipoise — the experiment measures the curve, doesn't take sides on H1's direction |
| Matched-budget control | Isolates the selection policy as the only manipulated variable |
| Resumable append-only logs, config hash, seeds derived from condition ids | Reproducibility / provenance |

## 3. Endpoints (preregistered for run3)

1. **Primary: the Exploitative Advantage Curve trend** — Δ(moves-to-win) and Δ(win rate) vs opponent Elo, tested as an ordered trend across bands, NOT 8 separate per-band tests. This is what the proposal's H1 actually claims (advantage decays with Elo) and what the data can power. *Test choice (checked against current scipy docs): Page's test is inapplicable (it needs repeated measures; our bands are independent samples) and scipy has no built-in Jonckheere–Terpstra — so use a permutation trend test: statistic = Kendall tau between band Elo and the per-band CogniMax-vs-control effect (Cliff's delta on moves-to-win), null distribution by permuting phase labels within bands. Implement in the analysis cell; ~20 lines.*
2. **Secondary (per-move, high-power):** (a) induced opponent errors ≥0.10 win-exp per 100 replies (CogniMax vs control, per band — ~25× the observations of game-level stats); (b) trap_played + trap_rejected per 100 decisions with **TRAP_MARGIN=0.05 stated in every figure caption** (R1: the rate is definition-sensitive, halving per +0.025).
3. **Mechanism reporting:** mean chosen-move blunder_prob vs Elo (already H2 in the notebook), now backed by calibration evidence (A).
4. Holm correction within each endpoint family; effect sizes (Cliff's delta) alongside p-values everywhere.

## 4. Protocol/logging changes for run3 (edit `build_notebook.py` → regenerate → `test_local.py`, ONLY after sweep2 is downloaded)

1. **Log raw pre-pruning maia top-20 distribution** in detail_json (decomposes truncation-vs-pruning forever after; the single highest-leverage change found by this campaign).
2. **Log candidate `ev` to ≥6 decimals** (R1: 59% of decisions had 4-decimal EV ties, blocking exact replay).
3. Record versions in config.json: Stockfish build string, maia3 commit/package version, python-chess version (R5 pain point).
4. Per-game RNG seeds derived from game_id (replay determinism).
5. Keep `EV_TIEBREAK_MIN > 0` (R1: MIN=0 disables the mechanism entirely at Elo 2000).
6. Bake the §3 preregistered analysis into the notebook's analysis cell so headline numbers come from committed code.
7. Update plan.md: stale band list; replace "real strength likely ~800–1100" with R6b measurement; add pointer to local_analysis evidence docs.

## 4b. RISK_FACTOR — a principled risk-appetite dial (user proposal, validated offline 2026-06-12)

**Finding first**: SCES has NO fixed "play trap if P(miss) > X" threshold — risk emerges from EV maximization (the break-even miss probability scales with the stakes; build_notebook.py:974). That is the decision-theoretically correct design. The user's normalized dial idea is nevertheless sound and has a standard formalization: **entropic (risk-sensitive) utility**.

**Spec** (one new CONFIG constant, inert at default):
- `RISK_FACTOR = 0.5` (ρ ∈ [0,1]); `LAMBDA = LAMBDA_MAX·(2ρ−1)`, `LAMBDA_MAX = 16.0` (calibrated 2026-06-13 on 1,177 sweep2 decisions: at λ=−16 the dialed choice agrees with the objective-best move 89.9% of the time ≈ "basically Stockfish", plateauing ~90% even at −32 — the residual gap is structural (worst case over *predicted human replies*); at λ=0 = current SCES it agrees only 56.4% (the exploitation gap); at λ=+16 traps rise to 4.16/100 vs SCES's 2.38 = +75% aggression, monotone through +32 → 5.44).
- Chance nodes aggregate with `EV_λ = logsumexp(λ·v, b=p)/λ` (scipy.special.logsumexp, weighted form — API verified against current scipy docs); λ=0 reduces exactly to the current mean.
- Optional coupled supply knob: `MAX_SACRIFICE = 0.05 + 0.25·ρ` (game-level evidence for the trap-supply gradient: sweep1, FINDINGS §3d.3; soundness across the whole range: R3).
- ρ=0.5 ≡ today's engine bit-for-bit, so adding the constant does NOT change run3 (config-hash stamped).

**Evidence** (`out/risk_factor_study.md`, 3,102 real logged decisions from sweep2 + run2; validation gate: ρ=0.5 reproduces both engines' logged choices **3,102/3,102**):
- Trap rate rises monotonically with ρ in both datasets: run2 0.68 → 0.94 (neutral) → 1.51 traps/100; sweep2 1.61 → 2.04 → 2.63. Caution (ρ<0.5) suppresses traps as designed.
- The model-priced cost is ≈ zero (mean risk-neutral EV forgone ≤ 0.0005) — the dial reorders near-tied decisions rather than playing bad moves.
- Caveats, honestly: per-band counts are noisy (non-monotone at 1800 with ~10 trap events); the offline replay applies λ at the root only, so the live effect (λ in every chance node) will be **at least** this large; λ_max may need calibration upward if a stronger dial is wanted.

**Decision**: implement as an inert constant in the run3 edits (default 0.5 — H1/H2 are tested with the canonical engine; the dial is an engine feature + future-work experiment, e.g. adjustable-aggression training partners per the proposal's significance section — not something to vary mid-experiment).

## 5. Execution checklist (when sweep2 lands)

1. Download sweep2 results dir → `sweep_crosscheck.py --sweep <dir>` → fills ⛩ gates; upgrade/refute FINDINGS.md predictions P1–P8.
2. Feed sweep2 moves.csv through `decision_replay.py` (wider pools remove run2's top-4 caveat).
3. Resolve §1 table; write final config + rationale here.
4. Apply §4 edits to build_notebook.py, regenerate, `python test_local.py`.
5. Launch run3 on Colab (Drive-mounted, resumable); pull results.csv periodically and run study-B-style interim power checks after each completed band.
