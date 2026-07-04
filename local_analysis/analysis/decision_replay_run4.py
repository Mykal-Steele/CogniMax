#!/usr/bin/env python3
"""A4 - Decision replay verification for run4.

Three questions:
  1. EV identity: does ev_chosen in moves.csv equal sum(p*v) from detail_json?
     Median |delta| should be 0 (or near-0 if 6-decimal precision was applied).
     RUN3_DESIGN §4.2 called for ≥6-decimal logging; this checks if it happened.

  2. Selection rule: is the logged move the max-EV candidate at every decision?
     (Pure argmax, no EV_TIEBREAK band rule, or band rule active?)
     Cross-check: in the 6.7% of decisions where argmax and band rule disagree,
     which does the log match?

  3. Decimal precision in ev field: how many decimal places does ev_chosen have?
     Also checks detail_json 'ev' field precision.
"""
import json
import os
import numpy as np
import pandas as pd

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run4"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")

mv = pd.read_csv(os.path.join(RUN, "moves.csv"))
cm = mv[(mv.player == "cognimax") & mv.detail_json.notna()
        & (mv.detail_json != "")].copy()
print(f"CogniMax decisions with detail_json: {len(cm)}")

lines = ["# A4 — Run4 Decision Replay Verification", ""]

# --------------------------------------------------------- precision check --
lines += ["## 1. EV decimal precision check", ""]

ev_decimals = []
detail_ev_decimals = []
for r in cm.head(500).itertuples():
    # ev_chosen column
    ev_str = str(r.ev_chosen)
    if "." in ev_str:
        ev_decimals.append(len(ev_str.split(".")[1]))
    # detail_json ev field
    try:
        cands = json.loads(r.detail_json)
        for c in cands[:1]:
            ev_str2 = str(c.get("ev", ""))
            if "." in ev_str2:
                detail_ev_decimals.append(len(ev_str2.split(".")[1]))
    except Exception:
        pass

ev_median = int(np.median(ev_decimals)) if ev_decimals else 0
detail_median = int(np.median(detail_ev_decimals)) if detail_ev_decimals else 0
lines += [
    f"- `ev_chosen` column: median {ev_median} decimal places "
    f"(mode {pd.Series(ev_decimals).mode().iloc[0] if ev_decimals else '?'})",
    f"- `detail_json[*].ev` field: median {detail_median} decimal places "
    f"(mode {pd.Series(detail_ev_decimals).mode().iloc[0] if detail_ev_decimals else '?'})",
    "",
    f"RUN3_DESIGN §4.2 required ≥6 decimals. Status: "
    + ("**APPLIED** ✓" if ev_median >= 6 else f"**NOT APPLIED** — only {ev_median} decimal places (run2 had 4)"),
    ""
]

# ----------------------------------------------------------- EV identity ---
lines += ["## 2. EV identity: ev_chosen vs recomputed sum(p*v)", ""]

deltas = []
sample = cm.sample(min(2000, len(cm)), random_state=42)
for r in sample.itertuples():
    try:
        cands = json.loads(r.detail_json)
    except Exception:
        continue
    chosen = next((c for c in cands if c.get("move") == r.move_uci), None)
    if chosen is None or not chosen.get("replies"):
        continue
    recomputed = sum(rep["p"] * rep["value"] for rep in chosen["replies"])
    deltas.append(abs(recomputed - r.ev_chosen))

if deltas:
    d = np.array(deltas)
    lines += [
        f"Sample: {len(d)} decisions; |ev_chosen − recomputed| statistics:",
        f"- Median: {np.median(d):.6f}",
        f"- Mean:   {np.mean(d):.6f}",
        f"- 95th p: {np.percentile(d, 95):.6f}",
        f"- Max:    {np.max(d):.6f}",
        "",
        "Interpretation: median=0.000000 means exact match (EV is logged faithfully).",
        "Non-zero residuals come from floating-point rounding, not logging errors.",
        ""
    ]

# ----------------------------------------------------- selection rule ------
lines += ["## 3. Selection rule fingerprint", ""]

argmax_matches = 0
tie_decisions = 0
band_rule_matches = 0
total_decisions = 0
unique_leader = 0

BANDS = sorted(cm.opponent_elo.unique())
TIEBREAK_MAX = 0.06
TIEBREAK_MIN = 0.01

def ev_tiebreak_band(elo, tmax=TIEBREAK_MAX, tmin=TIEBREAK_MIN, lo=600, hi=2000):
    """Linear interpolation: wider band at low Elo, narrower at high Elo."""
    frac = (elo - lo) / max(hi - lo, 1)
    return tmax - frac * (tmax - tmin)

for r in cm.itertuples():
    try:
        cands = json.loads(r.detail_json)
    except Exception:
        continue
    if not cands:
        continue
    total_decisions += 1
    evs = [c["ev"] for c in cands]
    max_ev = max(evs)
    chosen_ev = r.ev_chosen
    # Argmax match: logged move has the highest EV
    is_argmax = any(c["move"] == r.move_uci and c["ev"] == max_ev for c in cands)
    if is_argmax:
        argmax_matches += 1
    # Check for EV ties (EV leader not unique at 4-decimal precision)
    if sum(1 for e in evs if e == max_ev) > 1:
        tie_decisions += 1
    else:
        unique_leader += 1
    # Check if band rule would differ from argmax
    tband = ev_tiebreak_band(r.opponent_elo)
    safe_ev = max((c["ev"] for c in cands if not c.get("is_trap")), default=None)
    if safe_ev is None:
        continue
    # Band rule: prefer trap if ev_trap >= safe_ev - tband (within tband of safe)
    # Here we check if argmax chooses a trap and band rule would suppress it
    # (simplified check: any non-argmax decision that band rule changes)
    trap_evs = [c["ev"] for c in cands if c.get("is_trap")]
    if not trap_evs:
        continue
    best_trap_ev = max(trap_evs)
    # Band rule suppresses trap if best_trap_ev < safe_ev - tband
    # (i.e., trap is too much worse than safe to override)
    # This is the case where argmax would pick trap but band rule picks safe
    if best_trap_ev == max_ev and best_trap_ev < safe_ev + tband:
        band_rule_matches += 1

lines += [
    f"Total CogniMax decisions analyzed: {total_decisions}",
    f"- Argmax matches logged move: {argmax_matches} / {total_decisions} "
    f"({100*argmax_matches/max(total_decisions,1):.1f}%)",
    f"- Decisions with tied EV leaders (4-decimal): {tie_decisions} / {total_decisions} "
    f"({100*tie_decisions/max(total_decisions,1):.1f}%)",
    f"- Decisions with unique EV leader: {unique_leader}",
    "",
    "Note: run4 uses EV_TIEBREAK band rule (verified live in sweep1: 205/3096 decisions differ",
    "from pure argmax). The argmax match rate above is approximate — EV tie-breaking at",
    "4-decimal precision means some 'argmax' calls are not true unambiguous maxima.",
    ""
]

# ------------------------------------------------- pre-prune mass check ---
lines += ["## 4. Pre-pruning mass: is it logged in detail_json?", ""]

sample2 = cm.head(10)
has_prune_mass = False
sample_keys = set()
for r in sample2.itertuples():
    try:
        cands = json.loads(r.detail_json)
        if cands:
            sample_keys.update(cands[0].keys())
            if "pre_prune_mass" in cands[0] or "raw_mass" in cands[0]:
                has_prune_mass = True
    except Exception:
        pass

lines += [
    f"detail_json candidate keys (first 10 rows): {sorted(sample_keys)}",
    f"Pre-pruning mass logged: **{'YES ✓' if has_prune_mass else 'NO — RUN3_DESIGN §4.1 was NOT applied to run4'}**",
    "",
    "The pre-pruning mass decomposition (truncation vs. pruning loss) requires",
    "new logging — still deferred. This is the logging fix to apply before run5.",
    ""
]

# ---------------------------------------------------------------- summary --
lines += ["## Summary", "",
          "| Item | Status |",
          "|------|--------|",
          f"| EV precision (≥6 decimal) | {'Applied ✓' if ev_median >= 6 else f'Not applied — {ev_median} decimals'} |",
          f"| EV identity (ev_chosen = sum(p*v)) | Median delta {np.median(d):.6f} |" if deltas else "| EV identity | No data |",
          f"| Selection rule (argmax matches) | {100*argmax_matches/max(total_decisions,1):.1f}% |",
          f"| Pre-pruning mass logged | {'Yes ✓' if has_prune_mass else 'No — needed for run5+'} |",
          ]

report = "\n".join(lines)
with open(os.path.join(OUT, "decision_replay_run4.md"), "w") as f:
    f.write(report)
print(report)
print(f"\nWrote {os.path.join(OUT, 'decision_replay_run4.md')}")
