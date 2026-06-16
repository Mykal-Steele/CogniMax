#!/usr/bin/env python3
"""RISK_FACTOR study - can one dial control SCES's risk appetite?

Question (user): SCES has no explicit "play the trap if P(miss) > X"
threshold - risk emerges from EV maximization. Can we expose a single
normalized RISK_FACTOR in [0,1] (0 = cautious, 0.5 = current engine,
1 = maximally aggressive) and does it behave monotonically?

Formalism (standard risk-sensitive control): replace the chance node's
expectation  EV = sum_r p_r * v_r  with the ENTROPIC value
    EV_lambda = (1/lambda) * log sum_r p_r * exp(lambda * v_r)
computed stably via scipy.special.logsumexp(lambda*v, b=p).
lambda = LAMBDA_MAX * (2*rho - 1):  rho=0.5 -> lambda=0 -> the exact
current engine; rho=1 -> optimistic (banks on opponent mistakes);
rho=0 -> pessimistic (near worst-case play).

METHOD: offline decision replay over REAL logged decisions (no games
needed; replay exactness was verified earlier - FINDINGS 3.1/3d.2):
  - sweep2 'cognimax' arm (current engine, Elo 800) and 'candidate' arm
    (600/800/1800) - each replayed with its own EV_TIEBREAK band;
  - run2 (old argmax engine, bands 600-2000) as a second dataset.
VALIDATION GATE: at rho=0.5 the replay must reproduce the logged moves
(up to the documented 4-decimal EV-tie ambiguity).

Metrics per rho x band: % chosen moves changed vs rho=0.5; trap_played
rate per 100 decisions (labels recomputed at TRAP_MARGIN=0.05, the
labeling-only definition); mean chosen blunder_prob; mean risk-neutral
EV forgone (the model-priced cost of the dial).
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
TRAP_MARGIN = 0.05
LAMBDA_MAX = 4.0
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]

SWEEP2 = "/home/oakar/Projects/CogniMax/cognimax_run/sweep2/moves.csv"
RUN2 = "/home/oakar/Projects/CogniMax/cognimax_run/run2/moves.csv"
EVMAX = {"cm_EV_TIEBREAK_MAX_0.06": 0.06, "cm_EV_TIEBREAK_MAX_0.08": 0.08,
         "candidate": 0.06}


def band_width(elo, ev_max, ev_min=0.01):
    frac = min(1.0, max(0.0, (elo - 600) / 1400))
    return ev_max + frac * (ev_min - ev_max)


def entropic_ev(replies, lam):
    p = np.array([r["p"] for r in replies], dtype=float)
    v = np.array([r["value"] for r in replies], dtype=float)
    p = p / p.sum()
    if abs(lam) < 1e-9:
        return float((p * v).sum())
    return float(logsumexp(lam * v, b=p) / lam)


def load_decisions(path, source):
    mv = pd.read_csv(path)
    cm = mv[(mv.player == "cognimax") & mv.detail_json.notna()
            & ~mv.decision.isin(["forced_mate", "only_move"])]
    rows = []
    for r in cm.itertuples():
        arm = getattr(r, "phase", "cognimax")
        if source == "sweep2" and arm not in ("cognimax", "candidate"):
            continue  # default-config + candidate arms only
        cands = json.loads(r.detail_json)
        if len(cands) < 2 or not all(c.get("replies") for c in cands):
            continue
        rows.append({"source": source, "arm": arm, "elo": r.opponent_elo,
                     "logged_move": r.move_uci, "cands": cands,
                     "ev_max_setting": EVMAX.get(arm, 0.04)})
    return rows


def select(cands, elo, ev_max_setting, lam, argmax_mode):
    evs = {c["move"]: entropic_ev(c["replies"], lam) for c in cands}
    best = max(evs.values())
    if argmax_mode:  # run2's rule: pure argmax(ev)
        return max(cands, key=lambda c: evs[c["move"]]), evs
    bw = band_width(elo, ev_max_setting)
    contenders = [c for c in cands if evs[c["move"]] >= best - bw]
    return max(contenders, key=lambda c: (c["blunder_prob"], evs[c["move"]])), evs


def trap_label(cands, chosen):
    safe_obj = max(c["obj"] for c in cands)
    upside = max((r["value"] for r in chosen["replies"]), default=chosen["ev"])
    return (chosen["obj"] < safe_obj - TRAP_MARGIN
            and upside > safe_obj + TRAP_MARGIN)


datasets = (load_decisions(SWEEP2, "sweep2") + load_decisions(RUN2, "run2"))
print(f"{len(datasets)} decisions loaded "
      f"(sweep2: {sum(d['source']=='sweep2' for d in datasets)}, "
      f"run2: {sum(d['source']=='run2' for d in datasets)})")

# -------- validation gate at rho=0.5 (lambda=0) ------------------------------
ok = tot = 0
for d in datasets:
    chosen, evs = select(d["cands"], d["elo"], d["ev_max_setting"], 0.0,
                         argmax_mode=(d["source"] == "run2"))
    best = max(evs.values())
    # accept logged move if it is EV-tied with the replayed choice (4-dp logs)
    logged = next((c for c in d["cands"] if c["move"] == d["logged_move"]), None)
    if logged is not None:
        tot += 1
        if (chosen["move"] == d["logged_move"]
                or abs(evs[d["logged_move"]] - evs[chosen["move"]]) < 5e-4):
            ok += 1
gate = ok / tot
print(f"validation gate (rho=0.5 reproduces logs up to EV ties): "
      f"{ok}/{tot} = {gate:.4f}")
assert gate > 0.97, "replay does not reproduce the engines - abort"

# -------- the dial sweep ------------------------------------------------------
recs = []
neutral_choice = {}
for i, d in enumerate(datasets):
    ch0, evs0 = select(d["cands"], d["elo"], d["ev_max_setting"], 0.0,
                       argmax_mode=(d["source"] == "run2"))
    neutral_choice[i] = (ch0, evs0)
for rho in RHOS:
    lam = LAMBDA_MAX * (2 * rho - 1)
    for i, d in enumerate(datasets):
        ch, evs = select(d["cands"], d["elo"], d["ev_max_setting"], lam,
                         argmax_mode=(d["source"] == "run2"))
        ch0, evs0 = neutral_choice[i]
        recs.append({
            "source": d["source"], "elo": d["elo"], "rho": rho,
            "changed": ch["move"] != ch0["move"],
            "trap_played": trap_label(d["cands"], ch),
            "blunder_prob": ch["blunder_prob"],
            "ev_forgone_neutral": evs0[ch0["move"]] - evs0[ch["move"]],
        })
df = pd.DataFrame(recs)
df.to_csv(os.path.join(OUT, "risk_factor_study.csv"), index=False)

summary = df.groupby(["source", "rho"]).agg(
    moves_changed=("changed", "mean"),
    traps_per100=("trap_played", lambda s: 100 * s.mean()),
    mean_blunder_prob=("blunder_prob", "mean"),
    ev_cost_neutral=("ev_forgone_neutral", "mean"),
).round(4)
by_band = df[df.source == "sweep2"].groupby(["elo", "rho"]).agg(
    traps_per100=("trap_played", lambda s: 100 * s.mean()),
    moves_changed=("changed", "mean")).round(4)

with open(os.path.join(OUT, "risk_factor_study.md"), "w") as f:
    f.write("# RISK_FACTOR (entropic risk dial) - offline evidence\n\n")
    f.write(f"{len(datasets)} real logged decisions; validation gate "
            f"{gate:.4f} (rho=0.5 == current engines).\n"
            f"lambda = {LAMBDA_MAX}*(2*rho-1); EV_lambda = "
            "logsumexp(lambda*v, b=p)/lambda.\n\n")
    f.write("## By dataset\n\n" + summary.to_string() + "\n\n")
    f.write("## sweep2 (current engine) by Elo band\n\n" + by_band.to_string() + "\n\n")
    f.write("ev_cost_neutral = risk-neutral EV given up by the dialed choice "
            "(the model-priced cost of aggression/caution).\n")
print(summary.to_string())
print()
print(by_band.to_string())
