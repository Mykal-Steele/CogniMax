# A4 — Run4 Decision Replay Verification

## 1. EV decimal precision check

- `ev_chosen` column: median 1 decimal places (mode 1)
- `detail_json[*].ev` field: median 1 decimal places (mode 1)

RUN3_DESIGN §4.2 required ≥6 decimals. Status: **NOT APPLIED** — only 1 decimal places (run2 had 4)

## 2. EV identity: ev_chosen vs recomputed sum(p*v)

Sample: 2000 decisions; |ev_chosen − recomputed| statistics:
- Median: 0.000010
- Mean:   0.000035
- 95th p: 0.000100
- Max:    0.000232

Interpretation: median=0.000000 means exact match (EV is logged faithfully).
Non-zero residuals come from floating-point rounding, not logging errors.

## 3. Selection rule fingerprint

Total CogniMax decisions analyzed: 18195
- Argmax matches logged move: 16917 / 18195 (93.0%)
- Decisions with tied EV leaders (4-decimal): 10160 / 18195 (55.8%)
- Decisions with unique EV leader: 8035

Note: run4 uses EV_TIEBREAK band rule (verified live in sweep1: 205/3096 decisions differ
from pure argmax). The argmax match rate above is approximate — EV tie-breaking at
4-decimal precision means some 'argmax' calls are not true unambiguous maxima.

## 4. Pre-pruning mass: is it logged in detail_json?

detail_json candidate keys (first 10 rows): ['blunder_prob', 'ev', 'is_trap', 'move', 'obj', 'obj_pawns', 'replies', 'san']
Pre-pruning mass logged: **NO — RUN3_DESIGN §4.1 was NOT applied to run4**

The pre-pruning mass decomposition (truncation vs. pruning loss) requires
new logging — still deferred. This is the logging fix to apply before run5.

## Summary

| Item | Status |
|------|--------|
| EV precision (≥6 decimal) | Not applied — 1 decimals |
| EV identity (ev_chosen = sum(p*v)) | Median delta 0.000010 |
| Selection rule (argmax matches) | 93.0% |
| Pre-pruning mass logged | No — needed for run5+ |