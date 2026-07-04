# Experimental Design Audit — CogniMax Runs 1–5

*Generated 2026-06-28. Reference document for future analysis.*

---

## 1. Sample Balance

### Run 4 (primary evidence, 8 bands)

| Band | CM total | BL total | CM draws | BL draws | CM losses | BL losses | Balance |
|---|---|---|---|---|---|---|---|
| 600  | 100 | 100 | 0 | 1 | 0 | 0 | ✓ |
| 800  | 100 | 100 | 0 | 3 | 0 | 0 | ✓ |
| 1000 | 100 | 100 | 1 | 0 | 0 | 0 | ✓ |
| 1200 | 100 | 100 | 0 | 0 | 0 | 0 | ✓ |
| 1400 | 100 | 100 | 1 | 3 | 0 | 0 | ✓ |
| 1600 | 100 | 100 | 0 | 0 | 0 | 0 | ✓ |
| 1800 | 100 | 100 | 0 | 2 | 0 | 0 | ✓ |
| 2000 | 100 | 100 | 0 | 5 | 0 | 0 | ✓ |

**Key point:** Design is perfectly balanced (100 per arm per band). CogniMax never lost a game. The baseline (Stockfish) drew more often than CogniMax at every band — total 14 baseline draws vs 2 CogniMax draws.

### Selection bias from "wins only" analysis

The primary endpoint (moves-to-win) excludes non-win games. Bias direction:
- Baseline has more draws (14) than CogniMax (2), so baseline has more excluded games.
- Excluding baseline draws is **conservative** for CogniMax — it removes cases where the baseline "survived" (didn't lose), which would have inflated the baseline's apparent game length had they been included as censored events.
- The "wins only" analysis therefore **understates** the advantage, not overstates it.

**Verification:** Kaplan-Meier log-rank (treats non-wins as censored, uses ALL games) agrees with or exceeds Mann-Whitney significance at all bands except shows stronger significance at Elo 1000 (KM p=0.020 vs MW p=0.096). See Section 3.

---

## 2. Effect Sizes with 95% Bootstrap Confidence Intervals

All CIs are bootstrap percentile intervals with 5,000 resamples (seed=42). Cliff's delta is defined as P(CM wins faster) - P(BL wins faster); positive = CogniMax faster.

| Band | δ (Cliff's) | 95% CI | CI excludes 0? | MW p | KM p |
|---|---|---|---|---|---|
| 600  | 0.121 | [−0.039, 0.281] | No  | 0.071 | 0.087 |
| 800  | 0.238 | [0.080, 0.393]  | Yes | 0.002 | 0.001 |
| 1000 | 0.107 | [−0.051, 0.272] | No  | 0.096 | 0.020 |
| 1200 | 0.269 | [0.109, 0.423]  | Yes | 0.001 | 0.001 |
| 1400 | 0.276 | [0.125, 0.431]  | Yes | 0.000 | 0.000 |
| 1600 | 0.302 | [0.145, 0.452]  | Yes | 0.000 | 0.000 |
| 1800 | 0.261 | [0.101, 0.415]  | Yes | 0.001 | 0.000 |
| 2000 | 0.588 | [0.458, 0.710]  | Yes | 0.000 | 0.000 |

**Interpretation of CI-spans-zero at 600 and 1000:**
- The 95% CI spanning zero is consistent with MW p>0.05 for these bands.
- This is NOT a problem with the experiment design — it means n=100 unpaired games is insufficiently powered for a δ≈0.11–0.12 effect.
- Power for δ=0.11 at n=100: ~18%. These bands were always underpowered in the unpaired design.
- The paired follow-up (Run 5) resolved both bands: Elo 600 (59% of 79 pairs favour CM, p=0.003), Elo 1000 (64% of 80 pairs, p<0.001).

---

## 3. KM vs Mann-Whitney at All Bands

Both tests measure the same directional question ("does CogniMax win faster?") but differ in:
- **Mann-Whitney**: ranks based on moves-to-win, **wins only**
- **KM log-rank**: uses all games, non-wins treated as censored at final move

| Band | MW sig? | KM sig? | Interpretation |
|---|---|---|---|
| 600  | No | No | Both borderline; paired test confirmed |
| 800  | Yes | Yes | Clean result |
| 1000 | No | Yes | KM more powerful here (1 CM draw included) |
| 1200 | Yes | Yes | Clean result |
| 1400 | Yes | Yes | Clean result |
| 1600 | Yes | Yes | Clean result |
| 1800 | Yes | Yes | Clean result |
| 2000 | Yes | Yes | Clean result |

At Elo 1000, KM picks up significance that MW misses because the 1 CogniMax draw (28 moves, relatively short) is included in KM as a censored observation that helps the CM survival curve. This is the only band where the tests meaningfully disagree.

**Industry-standard recommendation:** Report both MW and KM. KM is the preferred primary test for time-to-event data because it (a) uses all games without selection bias, (b) has higher power when non-wins are present, and (c) makes fewer assumptions. MW on wins-only is appropriate as a secondary sensitivity check.

**For future runs:** The primary endpoint should be KM log-rank (all games), with MW on wins as a secondary check. This change would have shown 7/8 bands significant in Run 4 (KM) vs 6/8 (MW), and Elo 1000 would have been confirmed without needing Run 5.

---

## 4. Advantage Curve Shape — Open Research Question

The effect-size curve is non-linear and partially unexplained:

| Elo  | δ     | Shape comment |
|------|-------|---------------|
| 600  | 0.121 | Small; floor effect (beginner blunders against any move) |
| 800  | 0.238 | Jump up |
| 1000 | 0.107 | Dip; underpowered at n=100 (confirmed in Run 5) |
| 1200 | 0.269 | Plateau begins |
| 1400 | 0.276 | Plateau continues |
| 1600 | 0.302 | Plateau continues |
| 1800 | 0.261 | Dip within plateau |
| 2000 | 0.588 | Large jump |

**Elo 1800 dip (δ=0.261 < δ=0.302 at 1600):**
- Mechanistic explanation: baseline game-length std is highest at 1800 (16.6 moves vs 13.3 at 1600), meaning 33% of Stockfish baseline games end before CogniMax's median — high distribution overlap despite a larger absolute mean advantage at 1800 (7.8 moves) than 1600 (6.6 moves).
- Status: Real in the data but unexplained mechanistically. Could be sampling noise at n=100 or a genuine structural feature.
- Resolution: Run 6 (n=100 paired at all 8 bands) will provide better estimates.

**Elo 2000 exceptionalism (δ=0.588, CogniMax mean 26.1 moves — faster than at any lower band):**
- This is the most striking finding: CogniMax wins faster at Elo 2000 than at Elo 1800 (26.1 vs 28.4 moves mean), while baseline slows considerably (40.1 vs 36.2 moves).
- Likely explanation: Near-expert players make mistakes that are highly predictable by maia3 (coverage 89.8%), and exploiting those mistakes under positional pressure causes rapid collapse. Weaker players' errors are less structured.
- Status: Unconfirmed mechanism. X0 (random-blunder opponent) and X1 (predictor ablation) will test whether the maia3 model specifically drives this, or whether it's structural.

---

## 5. Run 5 Paired Design — What Changed

| Property | Run 4 | Run 5 |
|---|---|---|
| Bands tested | 8 | 2 (600, 1000) |
| Games per arm per band | 100 | 80 |
| Opening design | Random (no fixed set) | Paired (40 openings × 2 sides) |
| Primary test | Mann-Whitney U | Paired Wilcoxon signed-rank |
| Effect size | Cliff's delta | Rank-biserial r |
| Non-win handling | Exclude from analysis | All pairs matched; non-wins tracked |
| Config | Same | Same (config_hash e2a026ef6c) |

**Run 5 paired design is fairer for the borderline bands:** By playing both engines on the same opening, opening-level variance is removed. This effectively cuts the needed sample size by ~4× (80 matched pairs ≈ 320 unpaired games in power terms).

---

## 6. What Is and Isn't Covered by Planned Experiments

| Question | Status |
|---|---|
| H1 significance at 600, 1000 | ✓ Confirmed by Run 5 |
| H1 significance at 800–2000 | ✓ Confirmed by Run 4 |
| H2 (trap frequency trend) | ✓ Tested, not confirmed |
| H3 (calibration) | ✓ Confirmed |
| Circularity concern (maia3 as opponent) | Planned: X0, X1 |
| Human-model vs search-structure decomposition | Planned: X1 |
| Non-maia3 opponent generalization | Planned: X6 |
| Real human data validation | Planned: X7 |
| Lambda schedule optimization | Planned: Run 6 |
| Elo 2200–2600 extension | Planned: Run 7 |
| **Elo 1800 dip explanation** | **Partially: Run 6 (better n, not primary question)** |
| **Advantage curve shape (plateau + jump at 2000)** | **Partially: Run 6 (incidental, not primary question)** |
| **KM as primary endpoint (not MW)** | **Not addressed — should adopt from Run 6 onward** |

**Recommended action:** Register the advantage-curve shape (plateau at 1200–1800, jump at 2000) as a secondary hypothesis for Run 6. If confirmed with n=100 paired, investigate mechanistically via X1.

---

## 7. Recommended Statistical Standards for Future Runs

Based on this audit, the following practices should be adopted:

1. **Primary test: KM log-rank** (all games, non-wins censored), not MW on wins-only. MW retained as secondary sensitivity check.
2. **Report effect sizes with 95% bootstrap CIs** (5,000 resamples, consistent seed).
3. **Pre-register curve-shape hypothesis**: Before Run 6, register whether the plateau (1200–1800) and jump (2000) replicate.
4. **Power analysis before each run**: Update power estimates using Run 5 paired-design effect sizes (r=0.38 at 600, r=0.48 at 1000) as the best estimates for those bands.
5. **Report all games, not just wins**: Show total n, win n, draw n, loss n per arm per band in all results tables.
6. **KM survival curves**: Plot for all 8 bands (or at least the 2 borderline bands) as a standard output.
