#!/usr/bin/env python3
"""Independent verification pass for the run2 local-analysis campaign.

Re-derives the headline numbers from raw run2 data with FRESH code (nothing
imported from the original scripts) and runs a few adversarial numeric checks
that support the code review in out/verification_pass.md.

Sections:
  S0  adversarial numeric spot-checks (join leakage, renormalized p floor,
      pred_mass identity, argmax consistency over ALL decisions)
  S1  Study A re-derivation (coverage + blunder pred/real at 600 and 2000)
  S2  Study F re-derivation (induced-error rates at 600, threshold 0.10)
  S3  R1 re-derivation (argmax check on 200 sampled decisions; 0.05 re-prune
      move-change rate overall)
  S4  run2 800-band moves-to-win medians/means
  S5  power: detectable delta at n=100 for Elo 600, from first principles
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

RUN = "/home/oakar/Projects/CogniMax/cognimax_run/run2"
mv = pd.read_csv(f"{RUN}/moves.csv")
res = pd.read_csv(f"{RUN}/results.csv")

REPORT = []


def check(name, mine, reported, tol=5e-4):
    ok = abs(mine - reported) <= tol
    REPORT.append((name, mine, reported, "MATCH" if ok else "MISMATCH"))
    print(f"[{'MATCH' if ok else 'MISMATCH':8s}] {name}: mine={mine:.4f} "
          f"reported={reported:.4f}")
    return ok


# ---------------------------------------------------------------- S0 checks
print("== S0 adversarial spot-checks ==")

# S0.1 'next row' join leakage: how many cognimax rows are the LAST row of a
# game (so a naive shift(-1) would pull the next game's first row)?
mvs = mv.sort_values(["game_id", "ply"]).reset_index(drop=True)
last_of_game = mvs.groupby("game_id").tail(1)
n_last_cogni = (last_of_game.player == "cognimax").sum()
print(f"S0.1 games ending on a cognimax move: {n_last_cogni} "
      f"(these MUST be filtered by the next_game guard)")

# S0.2 logged reply p's are renormalized: min logged p and total mass
ps, masses = [], []
for dj in mv.loc[mv.player.eq("cognimax") & mv.detail_json.notna(),
                 "detail_json"]:
    for c in json.loads(dj):
        if c["replies"]:
            ps.extend(r["p"] for r in c["replies"])
            masses.append(sum(r["p"] for r in c["replies"]))
ps = np.array(ps)
masses = np.array(masses)
print(f"S0.2 logged reply p: min={ps.min():.4f}; mass per candidate "
      f"min={masses.min():.4f} max={masses.max():.4f} (1.0 -> renormalized; "
      f"'pred_mass' in study A is then identically 1 and meaningless)")

# S0.3 argmax consistency over ALL decisions (decision_replay claims
# 1925/1925: logged move always has the max candidate ev)
dec = []
for row in mv.itertuples():
    if row.player != "cognimax" or not isinstance(row.detail_json, str):
        continue
    if row.decision in ("forced_mate", "only_move"):
        continue
    dec.append((row.game_id, row.ply, int(row.opponent_elo), row.move_uci,
                json.loads(row.detail_json)))
n_all = len(dec)
n_max = sum(
    next(c["ev"] for c in cands if c["move"] == uci) == max(c["ev"] for c in cands)
    for _, _, _, uci, cands in dec)
print(f"S0.3 logged move has max candidate ev in {n_max}/{n_all} decisions")

# S0.4 strictness of the blunder definition: candidates where some reply value
# EQUALS safe_obj exactly (strict '>' vs '>=' would differ there)
n_eq = 0
for _, _, _, _, cands in dec:
    safe_obj = max(c["obj"] for c in cands)
    for c in cands:
        if any(r["value"] == safe_obj for r in c["replies"]):
            n_eq += 1
            break
print(f"S0.4 decisions with a reply value EXACTLY == safe_obj: {n_eq} "
      f"(> vs >= sensitivity)")

# ------------------------------------------------- S1 Study A re-derivation
print("\n== S1 Study A (coverage, blunder pred vs real) ==")
# fresh join: for each cognimax decision row, fetch the row at ply+1 in the
# same game (the opponent reply) via an explicit (game_id, ply) index.
idx = mv.set_index(["game_id", "ply"])
stats_a = {}
for row in mv.itertuples():
    if row.player != "cognimax" or not isinstance(row.detail_json, str):
        continue
    key = (row.game_id, row.ply + 1)
    if key not in idx.index:
        continue  # game ended on our move
    nxt = idx.loc[key]
    if nxt["player"] != "maia":
        continue
    cands = json.loads(row.detail_json)
    chosen = next((c for c in cands if c["move"] == row.move_uci), None)
    if chosen is None or not chosen.get("replies"):
        continue
    safe_obj = max(c["obj"] for c in cands)
    actual = str(nxt["move_uci"])
    rep = next((r for r in chosen["replies"] if r["move"] == actual), None)
    elo = int(row.opponent_elo)
    bp = chosen.get("blunder_prob")
    stats_a.setdefault(elo, []).append((
        rep is not None,
        bp,
        (rep["value"] > safe_obj) if rep is not None else None))

for elo, exp_cov, exp_pred, exp_real in ((600, 0.8757, 0.2766, 0.2581),
                                         (2000, 0.9718, 0.2936, 0.2826)):
    rows = stats_a[elo]
    cov = np.mean([r[0] for r in rows])
    covered = [r for r in rows if r[0] and r[1] is not None]
    pred = np.mean([r[1] for r in covered])
    real = np.mean([r[2] for r in covered])
    check(f"A coverage @{elo}", cov, exp_cov)
    check(f"A blunder_pred @{elo}", pred, exp_pred)
    check(f"A blunder_real @{elo}", real, exp_real)
print(f"   (decisions @600: {len(stats_a[600])}, @2000: {len(stats_a[2000])})")

# ------------------------------------------------- S2 Study F re-derivation
print("\n== S2 Study F (induced errors @600, thr 0.10) ==")
m = mv.merge(res[["game_id", "engine_color"]], on="game_id")
m["exp_eng"] = np.where(m.engine_color.eq("white"),
                        m.eval_after_exp, 1.0 - m.eval_after_exp)
m = m.sort_values(["game_id", "ply"])
m["prev"] = m.groupby("game_id").exp_eng.shift(1)
o = m[m.player.eq("maia") & m.prev.notna() & m.opponent_elo.eq(600)]
for ph, exp_rate in (("cognimax", 0.1117), ("baseline", 0.0708)):
    g = o[o.phase.eq(ph)]
    rate = ((g.exp_eng - g.prev) >= 0.10).mean()
    check(f"F err rate {ph} @600", rate, exp_rate)
    print(f"   n {ph} = {len(g)}")

# ------------------------------------------------------- S3 R1 re-derivation
print("\n== S3 R1 (argmax sample + 0.05 re-prune change rate) ==")
rng = np.random.default_rng(99)
sample = [dec[i] for i in rng.choice(len(dec), size=200, replace=False)]
n_ok = sum(
    next(c["ev"] for c in cands if c["move"] == uci) == max(c["ev"] for c in cands)
    for _, _, _, uci, cands in sample)
REPORT.append(("R1 argmax sample (200)", n_ok, 200,
               "MATCH" if n_ok == 200 else "MISMATCH"))
print(f"[{'MATCH' if n_ok == 200 else 'MISMATCH':8s}] argmax holds on "
      f"{n_ok}/200 sampled decisions (expected 200/200)")


def tb_band(elo):                      # engine's elo-linear band, 0.04 -> 0.01
    frac = min(1.0, max(0.0, (elo - 600) / 1400))
    return 0.04 + frac * (0.01 - 0.04)


def pick(scored, tb):                  # engine rule: band + (bp, ev) key
    best = max(s["ev"] for s in scored)
    cont = [s for s in scored if s["ev"] >= best - tb]
    return max(cont, key=lambda s: (s["bp"], s["ev"]))


def score_at(cands, thr, safe_obj):
    out = []
    for c in cands:
        reps = c["replies"]
        if not reps:
            out.append({"move": c["move"], "ev": c["ev"], "bp": 0.0})
            continue
        kept = [r for r in reps if r["p"] >= thr] or \
               [max(reps, key=lambda r: r["p"])]
        mass = sum(r["p"] for r in kept)
        out.append({"move": c["move"],
                    "ev": sum(r["p"] * r["value"] for r in kept) / mass,
                    "bp": sum(r["p"] for r in kept if r["value"] > safe_obj)
                          / mass})
    return out


changed = 0
for _, _, elo, _, cands in dec:
    safe_obj = max(c["obj"] for c in cands)
    tb = tb_band(elo)
    base = pick(score_at(cands, 0.0, safe_obj), tb)
    new = pick(score_at(cands, 0.05, safe_obj), tb)
    changed += new["move"] != base["move"]
rate = changed / n_all
check("R1 0.05 re-prune move-change rate (overall)", rate, 0.021, tol=2e-3)
print(f"   changed {changed}/{n_all}")

# --------------------------------------------------------- S4 800-band MTW
print("\n== S4 run2 800-band moves-to-win ==")
w8 = res[res.opponent_elo.eq(800) & res.winner.eq("engine")]
for ph, exp_med, exp_mean in (("baseline", 26.5, 25.8), ("cognimax", 25.5, 24.8)):
    g = w8[w8.phase.eq(ph)].num_moves
    check(f"800 {ph} median", g.median(), exp_med, tol=1e-9)
    check(f"800 {ph} mean", g.mean(), exp_mean, tol=0.05)

# ----------------------------------------------------- S5 power first-princ.
print("\n== S5 detectable delta at n=100, Elo 600 ==")
w6 = res[res.opponent_elo.eq(600) & res.winner.eq("engine")]
sds = [w6[w6.phase.eq(ph)].num_moves.std() for ph in ("baseline", "cognimax")]
sd_avg = float(np.mean(sds))                  # script's 'pooled' = mean of SDs
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
delta = sd_avg * (za + zb) * np.sqrt(2 / (100 * 0.864))
check("B detectable@n100 @600 (mean-of-SDs, ARE 0.864)", delta, 3.65, tol=0.01)
# proper pooled SD (sqrt of mean variance) for reference
sd_pool = float(np.sqrt(np.mean(np.square(sds))))
delta_p = sd_pool * (za + zb) * np.sqrt(2 / (100 * 0.864))
print(f"   SDs: baseline={sds[0]:.2f} cognimax={sds[1]:.2f}; "
      f"mean-of-SDs={sd_avg:.2f} -> {delta:.3f}; "
      f"true pooled SD={sd_pool:.2f} -> {delta_p:.3f}")
# normality-ARE (3/pi) variant for context
delta_n = sd_avg * (za + zb) * np.sqrt(2 / (100 * (3 / np.pi)))
print(f"   with ARE=3/pi (normality): {delta_n:.3f} "
      f"(0.864 is the worst-case bound -> conservative)")

print("\n== summary ==")
for name, mine, rep, verdict in REPORT:
    print(f"{verdict:9s} {name}: mine={mine} reported={rep}")
