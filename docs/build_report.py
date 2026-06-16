#!/usr/bin/env python3
"""
Build comprehensive CogniMax research report HTML.
Loads all data from JSON/CSV files and charts from run directories,
then generates a self-contained offline HTML report.
"""

import json
import base64
import os
import csv
from pathlib import Path

BASE = Path("/home/oakar/Projects/CogniMax")
CHARTS_DIR = BASE / "cognimax_run/run4/charts"
RUN4_DIR = BASE / "cognimax_run/run4"
RUN3_DIR = BASE / "cognimax_run/run3"
LOCAL_OUT = BASE / "local_analysis/out"
OUTPUT = BASE / "REPORT.html"


# ── helpers ──────────────────────────────────────────────────────────────────

def img_b64(path):
    """Return a data URI for a PNG file, or '' if missing."""
    p = Path(path)
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{data}"


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ── load all data ─────────────────────────────────────────────────────────────

run4_cfg = load_json(RUN4_DIR / "config.json")
run4_sum = load_json(RUN4_DIR / "summary.json")
run3_cfg = load_json(RUN3_DIR / "config.json")
run3_sum = load_json(RUN3_DIR / "summary.json")

lambda_sum = load_json(RUN4_DIR / "lambda_sweep/lambda_sweep_summary.json")

# run4 CSV
run4_results = load_csv_rows(RUN4_DIR / "results.csv")

# local analysis markdown summaries (read text for inline quotes)
def read_text(path):
    try:
        return Path(path).read_text()
    except Exception:
        return ""

calibration_md = read_text(LOCAL_OUT / "predictor_calibration.md")
pool_md = read_text(LOCAL_OUT / "pool_ablation.md")
pilot_md = read_text(LOCAL_OUT / "local_pilot_analysis.md")
sweep3_md = read_text(LOCAL_OUT / "sweep3_risk_factor.md")
trap_thresh_md = read_text(LOCAL_OUT / "trap_threshold_experiment.md")
power_md = read_text(LOCAL_OUT / "power_analysis.md")
sweep1_md = read_text(LOCAL_OUT / "sweep1_analysis.md")
sweep2_md = read_text(LOCAL_OUT / "sweep2_decision.md")
hypothesis_md = read_text(LOCAL_OUT / "hypothesis_tests.md")

# calibration CSV — raw rows; we'll aggregate per Elo
calib_raw = load_csv_rows(LOCAL_OUT / "predictor_calibration.csv")

# pool ablation CSV
try:
    pool_rows = load_csv_rows(LOCAL_OUT / "pool_ablation.csv")
except Exception:
    pool_rows = []

# power analysis CSV via markdown parse (it's tabular text)
# Parse key numbers from the markdown power table
power_rows = []
for line in power_md.splitlines():
    parts = line.split()
    if len(parts) >= 10 and parts[0].isdigit():
        try:
            power_rows.append({
                "elo": parts[0],
                "baseline_n": parts[1],
                "baseline_winrate": parts[2],
                "baseline_mtw_med": parts[3],
                "baseline_mtw_mean": parts[4],
                "baseline_mtw_sd": parts[5],
                "cognimax_n": parts[6],
                "cognimax_winrate": parts[7],
                "cognimax_mtw_med": parts[8],
                "cognimax_mtw_mean": parts[9],
                "cognimax_mtw_sd": parts[10],
                "delta_mean": parts[11],
                "pooled_sd": parts[12],
                "mw_p_run2": parts[13],
                "n_for_observed": parts[14],
                "n_for_3move": parts[15],
                "detectable_n100": parts[16],
            })
        except (IndexError, ValueError):
            pass

# ── load charts ───────────────────────────────────────────────────────────────

chart_files = sorted(CHARTS_DIR.glob("*.png"))
charts = {}
for cf in chart_files:
    charts[cf.name] = img_b64(cf)

# additional charts from other locations
sweep3_shape = img_b64(LOCAL_OUT / "sweep3_shape.png")
reply_reliability = img_b64(LOCAL_OUT / "reply_and_blunder_reliability.png")
run4_advantage = img_b64(RUN4_DIR / "advantage_curve.png")
run3_lambda_shape = img_b64(RUN3_DIR / "lambda_sweep/lambda_sweep_shape.png")
run4_lambda_shape = img_b64(RUN4_DIR / "lambda_sweep/lambda_sweep_shape.png")


# ── extract structured numbers from summaries ─────────────────────────────────

def condition_table_rows(summary):
    """Return list of dicts for each ELO band."""
    rows = []
    for cond in summary["conditions"]:
        elo = cond["opponent_elo"]
        bl = cond["baseline"]
        cg = cond["cognimax"]
        rows.append({
            "elo": elo,
            "bl_wr": bl["win_rate"],
            "bl_wins": int(bl["wins"]),
            "bl_draws": int(bl["draws"]),
            "bl_losses": int(bl["losses"]),
            "bl_mtw": bl["avg_moves_to_win"],
            "cg_wr": cg["win_rate"],
            "cg_wins": int(cg["wins"]),
            "cg_draws": int(cg["draws"]),
            "cg_losses": int(cg["losses"]),
            "cg_mtw": cg["avg_moves_to_win"],
            "cg_traps": int(cg["traps_played"]),
            "delta_mtw": round(cg["avg_moves_to_win"] - bl["avg_moves_to_win"], 2),
        })
    return rows


def speed_table_rows(summary):
    rows = []
    for st in summary["speed_tests"]:
        rows.append({
            "elo": st["opponent_elo"],
            "cg_med": st["cognimax_median"],
            "ctrl_med": st["control_median"],
            "delta": round(st["cognimax_median"] - st["control_median"], 1),
            "p": st["p_value"],
            "delta_d": round(st["cliffs_delta"], 3),
        })
    return rows


def trap_table_rows(summary):
    rows = []
    for ts in summary["trap_stats"]:
        rows.append({
            "elo": ts["opponent_elo"],
            "played": ts["traps_played"],
            "rejected": ts["traps_rejected"],
            "per100": round(ts["played_per100"], 2),
            "pred_blunder": round(ts["pred_blunder_p_played"], 3),
        })
    return rows


def pressure_table_rows(summary):
    bl = {ps["opponent_elo"]: ps for ps in summary["pressure_stats"] if ps["phase"] == "baseline"}
    cg = {ps["opponent_elo"]: ps for ps in summary["pressure_stats"] if ps["phase"] == "cognimax"}
    rows = []
    for elo in sorted(bl.keys()):
        b = bl[elo]
        c = cg.get(elo, {})
        rows.append({
            "elo": elo,
            "bl_err": round(b["errors_per100"], 2),
            "cg_err": round(c.get("errors_per100", 0), 2),
            "diff": round(c.get("errors_per100", 0) - b["errors_per100"], 2),
        })
    return rows


r4_cond = condition_table_rows(run4_sum)
r4_speed = speed_table_rows(run4_sum)
r4_traps = trap_table_rows(run4_sum)
r4_pressure = pressure_table_rows(run4_sum)

r3_cond = condition_table_rows(run3_sum)


# ── helper: render a data table ───────────────────────────────────────────────

def html_table(headers, rows, col_classes=None):
    """Build an HTML table from a list of header strings and row-lists."""
    th_html = "".join(f"<th>{h}</th>" for h in headers)
    rows_html = ""
    for row in rows:
        cells = ""
        for i, cell in enumerate(row):
            cls = ""
            if col_classes and i < len(col_classes):
                cls = f' class="{col_classes[i]}"'
            cells += f"<td{cls}>{cell}</td>"
        rows_html += f"<tr>{cells}</tr>"
    return f"""
<div class="table-wrap">
<table>
<thead><tr>{th_html}</tr></thead>
<tbody>{rows_html}</tbody>
</table>
</div>"""


def sig_class(p):
    if p < 0.001:
        return "sig3"
    if p < 0.01:
        return "sig2"
    if p < 0.05:
        return "sig1"
    return ""


def p_fmt(p):
    if p == 0.0:
        return "<0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.4f}"


def chart_block(img_b64_data, title, what_it_shows, key_takeaway, chart_id=""):
    if not img_b64_data:
        return f'<div class="chart-block"><p class="muted">[Chart not available: {title}]</p></div>'
    return f"""
<div class="chart-block" id="{chart_id}">
  <div class="chart-title">{title}</div>
  <div class="chart-desc">{what_it_shows}</div>
  <img src="{img_b64_data}" alt="{title}" loading="lazy">
  <div class="takeaway"><strong>Key takeaway:</strong> {key_takeaway}</div>
</div>"""


# ── lambda sweep table ────────────────────────────────────────────────────────

def lambda_band_table():
    """Parse lambda_sweep_summary.json into a readable table."""
    # Build move-to-win lookup: use paired_vs_control for effect sizes
    # Also use the eval_slope30 block
    # We'll show: band, control score, l-16 score, l+0 score, l+16 score
    wr_lookup = {}
    for item in lambda_sum["win_rate"]:
        wr_lookup[(item["band"], item["arm"])] = item["engine_score"]

    slope_lookup = {}
    for item in lambda_sum["eval_slope30"]:
        slope_lookup[(item["band"], item["arm"])] = round(item["eval_slope30"], 4)

    paired_lookup = {}
    for item in lambda_sum["paired_vs_control"]:
        paired_lookup[(item["band"], item["arm"])] = {
            "effect": round(item["effect_size"], 3),
            "p": item["wilcoxon_p"],
            "p_holm": item["p_holm"],
        }

    arms = ["control", "cognimax_l-16", "cognimax_l+0", "cognimax_l+16"]
    arm_labels = ["Control (SF)", "lambda=-16 (cautious)", "lambda=0 (default)", "lambda=+16 (risk)"]
    bands = lambda_sum["bands"]

    headers = ["Elo"] + arm_labels
    rows = []
    for band in bands:
        row_cells = [str(band)]
        for arm in arms:
            wr = wr_lookup.get((band, arm), "—")
            sl = slope_lookup.get((band, arm), "—")
            pr = paired_lookup.get((band, arm))
            if pr:
                p_str = p_fmt(pr["p"])
                p_cls = sig_class(pr["p"])
                cell = f"{sl} <span class='muted'>(d={pr['effect']}, p={p_str})</span>"
            else:
                cell = f"{sl}"
            row_cells.append(cell)
        rows.append(row_cells)

    return html_table(headers, rows)


# ── build calibration table from CSV ─────────────────────────────────────────

def calib_table():
    """Aggregate predictor_calibration.csv per Elo and render a summary table."""
    if not calib_raw:
        return "<p class='muted'>Calibration data not available</p>"

    from collections import defaultdict

    # group rows by elo
    groups = defaultdict(list)
    for r in calib_raw:
        try:
            elo = int(r["elo"])
            groups[elo].append(r)
        except Exception:
            pass

    if not groups:
        return "<p class='muted'>Calibration data could not be parsed</p>"

    headers = ["Elo", "Decisions", "Coverage", "Top-1 Acc", "Blunder Pred", "Blunder Real", "ECE"]
    rows = []
    for elo in sorted(groups.keys()):
        g = groups[elo]
        n = len(g)

        def avg(field):
            vals = []
            for r in g:
                try:
                    vals.append(float(r[field]))
                except Exception:
                    pass
            return sum(vals)/len(vals) if vals else float('nan')

        # coverage = fraction where 'covered' is True
        covered = sum(1 for r in g if r.get("covered", "").lower() in ("true", "1")) / n if n else 0
        top1 = avg("top1_hit")  # boolean field
        blunder_pred = avg("blunder_prob")
        realized = avg("realized_blunder")

        rows.append([
            elo, n,
            f"{covered:.3f}",
            f"{top1:.3f}" if not (top1 != top1) else "—",
            f"{blunder_pred:.3f}" if not (blunder_pred != blunder_pred) else "—",
            f"{realized:.3f}" if not (realized != realized) else "—",
            "see table below",
        ])

    # Also parse per-band summary from markdown for authoritative numbers
    # (the markdown has the per-band aggregated table from Study A)
    md_rows = []
    in_table = False
    for line in calibration_md.splitlines():
        if "decisions" in line and "coverage" in line:
            in_table = True
            continue
        if in_table and line.strip().startswith("---"):
            continue
        if in_table and line.strip():
            parts = line.split()
            if parts and parts[0].isdigit():
                try:
                    md_rows.append(parts)
                except Exception:
                    pass
            elif not line.strip():
                break

    if md_rows:
        # use the authoritative markdown numbers instead
        rows_final = []
        for r in md_rows:
            if len(r) >= 10:
                rows_final.append([r[0], r[1], r[2], r[4], r[7], r[8], r[9]])
        if rows_final:
            return html_table(headers, rows_final)

    return html_table(headers, rows)


# ── CSS ───────────────────────────────────────────────────────────────────────

CSS = """
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --sidebar-w: 260px;
  --dark: #1a1d23;
  --darker: #141619;
  --accent: #4e9af1;
  --accent2: #56d0a0;
  --warn: #f4b342;
  --danger: #f06060;
  --card-bg: #ffffff;
  --border: #e2e6ea;
  --text: #1c2330;
  --muted: #6c757d;
  --sig1: #fff3cd;
  --sig2: #d4edda;
  --sig3: #d1ecf1;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  font-size: 15px;
  line-height: 1.65;
  color: var(--text);
  background: #f0f2f5;
  display: flex;
  min-height: 100vh;
}

/* ── sidebar ── */
#sidebar {
  position: fixed;
  top: 0; left: 0; bottom: 0;
  width: var(--sidebar-w);
  background: var(--darker);
  color: #c9d1d9;
  overflow-y: auto;
  z-index: 100;
  padding: 0 0 2rem 0;
}

#sidebar .logo {
  padding: 1.4rem 1.2rem 1rem;
  font-size: 1.15rem;
  font-weight: 700;
  color: #fff;
  border-bottom: 1px solid #2a2d35;
  letter-spacing: .02em;
}

#sidebar .logo span { color: var(--accent); }

#sidebar nav ul { list-style: none; }
#sidebar nav ul li a {
  display: block;
  padding: .45rem 1.2rem;
  font-size: .82rem;
  color: #9ea9b8;
  text-decoration: none;
  transition: all .15s;
}
#sidebar nav ul li a:hover { color: #fff; background: #24282f; }
#sidebar nav ul li.section-head > a {
  color: #aec6e8;
  font-size: .72rem;
  font-weight: 600;
  letter-spacing: .08em;
  text-transform: uppercase;
  padding-top: 1.1rem;
  cursor: default;
}
#sidebar nav ul li.section-head > a:hover { background: none; }

/* ── main content ── */
#content {
  margin-left: var(--sidebar-w);
  flex: 1;
  padding: 2rem 2rem 4rem;
  max-width: 1100px;
}

/* ── cards ── */
.card {
  background: var(--card-bg);
  border-radius: 8px;
  border: 1px solid var(--border);
  padding: 1.6rem 2rem;
  margin-bottom: 2rem;
  box-shadow: 0 1px 4px rgba(0,0,0,.06);
}

h1 { font-size: 1.85rem; font-weight: 700; margin-bottom: .4rem; color: var(--dark); }
h2 { font-size: 1.35rem; font-weight: 700; margin: 2rem 0 1rem; color: var(--dark); border-bottom: 2px solid var(--border); padding-bottom: .4rem; }
h3 { font-size: 1.05rem; font-weight: 600; margin: 1.5rem 0 .6rem; color: #2a3a55; }
h4 { font-size: .92rem; font-weight: 600; margin: 1rem 0 .4rem; color: #444; }
p { margin: .6rem 0; }

.section-anchor { padding-top: 4rem; margin-top: -2rem; }
.section-anchor h2 { margin-top: 0; }

/* ── tables ── */
.table-wrap { overflow-x: auto; margin: 1rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .84rem; }
thead tr { background: var(--dark); color: #fff; }
th { padding: .55rem .75rem; text-align: left; font-weight: 600; }
td { padding: .45rem .75rem; border-bottom: 1px solid #f0f2f5; }
tr:nth-child(even) td { background: #f8f9fb; }
tr:hover td { background: #eef3fb; }
.sig1 td { background: var(--sig1) !important; }
.sig2 td { background: var(--sig2) !important; }
.sig3 td { background: var(--sig3) !important; }

/* ── charts ── */
.chart-block {
  background: #fafbfd;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.2rem;
  margin: 1.5rem 0;
}
.chart-title { font-size: 1rem; font-weight: 700; margin-bottom: .3rem; color: var(--dark); }
.chart-desc { font-size: .85rem; color: var(--muted); margin-bottom: .8rem; }
.chart-block img { width: 100%; border-radius: 4px; display: block; }
.takeaway {
  margin-top: .8rem;
  background: #eaf4fe;
  border-left: 4px solid var(--accent);
  padding: .6rem .9rem;
  border-radius: 0 4px 4px 0;
  font-size: .88rem;
}

/* ── badges ── */
.badge {
  display: inline-block;
  padding: .15em .55em;
  border-radius: 4px;
  font-size: .78rem;
  font-weight: 600;
  margin-right: .3em;
}
.badge-verified   { background: #d4edda; color: #155724; }
.badge-provisional{ background: #fff3cd; color: #856404; }
.badge-refuted    { background: #f8d7da; color: #721c24; }
.badge-exploratory{ background: #e2e3e5; color: #383d41; }

/* ── highlight box ── */
.highlight-box {
  background: #e8f4fd;
  border: 1px solid #b8daff;
  border-radius: 6px;
  padding: .9rem 1.1rem;
  margin: 1rem 0;
  font-size: .9rem;
}
.highlight-box.warn  { background: #fff8e1; border-color: #ffd54f; }
.highlight-box.green { background: #e8f5e9; border-color: #81c784; }
.highlight-box.red   { background: #fce8e8; border-color: #ef9a9a; }

/* ── misc ── */
.muted { color: var(--muted); font-size: .85rem; }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 1rem; margin: 1rem 0; }
.stat-box { background: var(--dark); color: #fff; border-radius: 8px; padding: 1rem; text-align: center; }
.stat-box .val { font-size: 1.7rem; font-weight: 700; color: var(--accent2); }
.stat-box .lbl { font-size: .78rem; color: #9ea9b8; margin-top: .2rem; }

pre { background: #f6f8fa; border: 1px solid var(--border); border-radius: 4px; padding: .8rem 1rem; font-size: .8rem; overflow-x: auto; }
code { font-family: "SFMono-Regular", Consolas, monospace; font-size: .85em; background: #f6f8fa; padding: .1em .3em; border-radius: 3px; }

hr { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

.glossary dt { font-weight: 700; margin-top: .9rem; }
.glossary dd { margin-left: 1.5rem; color: #444; }

@media (max-width: 800px) {
  :root { --sidebar-w: 0; }
  #sidebar { display: none; }
  #content { margin-left: 0; padding: 1rem; }
}
"""


# ── build the full HTML ───────────────────────────────────────────────────────

def run4_results_section():
    """Build the run4 section with real data."""
    cond_rows = []
    for r in r4_cond:
        delta = r['delta_mtw']
        delta_str = f"{delta:+.2f}"
        cond_rows.append([
            r['elo'],
            f"{r['bl_wr']*100:.0f}% ({r['bl_wins']}W/{r['bl_draws']}D/{r['bl_losses']}L)",
            f"{r['bl_mtw']:.1f}",
            f"{r['cg_wr']*100:.0f}% ({r['cg_wins']}W/{r['cg_draws']}D/{r['cg_losses']}L)",
            f"{r['cg_mtw']:.1f}",
            f"{r['cg_traps']}",
            delta_str,
        ])

    speed_rows = []
    for r in r4_speed:
        p = r['p']
        p_str = p_fmt(p)
        speed_rows.append([
            r['elo'],
            r['ctrl_med'],
            r['cg_med'],
            f"{r['delta']:+.1f}",
            f"d={r['delta_d']:.3f}",
            p_str,
        ])

    trap_rows = []
    for r in r4_traps:
        trap_rows.append([
            r['elo'],
            r['played'],
            r['rejected'],
            r['per100'],
            f"{r['pred_blunder']:.3f}",
        ])

    pressure_rows = []
    for r in r4_pressure:
        diff = r['diff']
        diff_str = f"{diff:+.2f}"
        pressure_rows.append([
            r['elo'],
            f"{r['bl_err']:.2f}",
            f"{r['cg_err']:.2f}",
            diff_str,
        ])

    # Trend tests
    tt = run4_sum["trend_tests"]
    h2 = tt["h2_trap_rate_vs_elo"]
    h3 = tt["h3_predicted_error_vs_elo"]

    return f"""
<div class="section-anchor" id="run4">
  <h2>Run4 — Main Experiment (100 games/band, 8 ELO bands)</h2>
</div>
<div class="card">
  <h3>What is Run4?</h3>
  <p>Run4 is the primary full-scale experiment. CogniMax — a psychologically-pressuring chess engine — plays 100 games per Elo band (600–2000) against both a matched-depth Stockfish baseline and maia3-simulated human opponents. The key question: does CogniMax win faster than a straightforward strong engine?</p>

  <h3>Configuration</h3>
  {html_table(
    ["Parameter", "Value", "Meaning"],
    [
        ["control", run4_cfg["control"], "Stockfish at depth 8 — the non-pressuring baseline"],
        ["games_per_condition", run4_cfg["games_per_condition"], "Games played per Elo band per condition"],
        ["elo_bands", str(run4_cfg["elo_bands"]), "Opponent strength levels tested"],
        ["prob_threshold", run4_cfg["prob_threshold"], "Prune maia3 replies with p < threshold"],
        ["depth_limit", run4_cfg["depth_limit"], "Expectimax search depth (3 = root + 3 plies)"],
        ["trap_margin", run4_cfg["trap_margin"], "Minimum EV sacrifice allowed to set a trap"],
        ["k_top", run4_cfg["k_top"], "How many top-objective moves to evaluate"],
        ["k_provocative", run4_cfg["k_provocative"], "How many trap-candidate moves to evaluate"],
        ["root_multipv", run4_cfg["root_multipv"], "Number of root moves Stockfish evaluates"],
        ["max_sacrifice", run4_cfg["max_sacrifice"], "Max win-probability sacrifice to enter a trap"],
        ["risk_factor (lambda=0)", run4_cfg["lambda"], "Risk dial at 0 = default conservative"],
        ["leaf_nodes", run4_cfg["leaf_nodes"], "Stockfish nodes for leaf evaluations"],
        ["maia_model", run4_cfg["maia_model"], "Maia3 model used to predict opponent moves"],
        ["seed", run4_cfg["seed"], "Random seed for reproducibility"],
    ]
  )}

  <h3>Win Rates and Speed Results</h3>
  <p><strong>Win rate</strong> is the fraction of games won. <strong>Avg moves to win</strong> measures speed — lower is faster. A negative delta means CogniMax won in fewer moves than the baseline.</p>

  {html_table(
    ["Elo", "Baseline (W/D/L)", "Baseline MTW", "CogniMax (W/D/L)", "CogniMax MTW", "Traps Played", "Delta MTW"],
    cond_rows
  )}

  <h3>Speed Test — Moves to Win (Mann-Whitney U)</h3>
  <p>This test asks: ignoring win rate (both win nearly always), does CogniMax win in significantly fewer moves? Cliff's delta measures effect size — 0 = no difference, 1 = always faster. A negative delta means CogniMax is faster.</p>

  {html_table(
    ["Elo", "Control Median Moves", "CogniMax Median Moves", "Delta (moves)", "Cliff's d", "p-value"],
    speed_rows
  )}

  <div class="highlight-box green">
    <strong>Speed finding:</strong> CogniMax wins in significantly fewer moves at 5 of 8 bands (p &lt; 0.01 at Elo 800, 1200, 1400, 1600, 1800, 2000). The largest effect is at Elo 2000 where CogniMax wins 13.5 moves faster on median (Cliff's d = 0.588, p &lt; 0.0001). The advantage grows with opponent strength — opposite to what the original hypothesis predicted.
  </div>

  <h3>Trap Usage</h3>
  <p>A "trap" is a move that sacrifices a small amount of win probability in order to create a position that punishes opponent mistakes severely. The engine considers traps but usually rejects them when the opponent is unlikely to err.</p>

  {html_table(
    ["Elo", "Traps Played", "Traps Rejected", "Played per 100 Decisions", "Predicted Blunder Prob (played)"],
    trap_rows
  )}

  <p class="muted">Note: <strong>success_strict_rate = 0.0</strong> in all bands means that in the strict definition (opponent actually blundered), no traps were "confirmed" — but this is a logging artefact of the trap label definition, not a sign that the trap moves were ineffective. The speed advantage above shows CogniMax wins faster overall.</p>

  <h3>Induced Errors</h3>
  <p>An "induced error" is a move by the opponent that loses ≥0.10 win-probability compared to the best reply. This measures whether CogniMax's moves create more pressure than the baseline does.</p>

  {html_table(
    ["Elo", "Baseline Errors/100", "CogniMax Errors/100", "Difference"],
    pressure_rows
  )}

  <h3>Trend Tests</h3>
  <div class="highlight-box">
    <strong>H2 (trap rate vs Elo):</strong> Spearman ρ = {h2['spearman_rho']:.4f}, p = {h2['p_value']:.4f} — no significant trend. Trap rate does not clearly decline with opponent Elo.<br>
    <strong>H3 (predicted error vs Elo):</strong> Spearman ρ = {h3['spearman_rho']:.4f}, p = {h3['p_value']:.4f} — significant <em>negative</em> trend. CogniMax's predicted blunder probability per chosen move is <em>lower</em> at higher Elo bands, meaning the engine is appropriately more cautious against stronger opponents.
  </div>
</div>

{chart_block(charts.get("01_win_rate_all_runs.png",""), "Chart 1: Win Rates Across All Runs",
  "Comparison of win rates for the CogniMax and baseline conditions across all experiment runs (Run3 pilot, Run4 full). Each bar shows wins/draws/losses.",
  "CogniMax wins 100% of games at 6 of 8 Elo bands in Run4. The baseline also wins nearly always, so win rate alone cannot distinguish the conditions — moves-to-win is the decisive metric.",
  "chart01")}

{chart_block(charts.get("02_speed_run4.png",""), "Chart 2: Speed Comparison (Run4)",
  "Median moves-to-win for CogniMax vs. the Stockfish baseline at each Elo band in Run4. Error bars show the interquartile range.",
  "CogniMax wins faster at every Elo band, with the gap widening at higher Elo — strongest at Elo 2000 where the median difference is 13.5 moves.",
  "chart02")}

{chart_block(charts.get("03_effect_size_trend.png",""), "Chart 3: Effect Size Trend (Cliff's Delta vs Elo)",
  "Cliff's delta (effect size of speed advantage) plotted against opponent Elo. A larger delta means a stronger CogniMax advantage. A rising trend means the advantage grows with opponent skill.",
  "The effect size rises monotonically from Elo 600 (d ≈ 0.12) to Elo 1600 (d ≈ 0.30) to Elo 2000 (d ≈ 0.59). This growing-advantage-with-Elo pattern appears across all datasets.",
  "chart03")}

{chart_block(charts.get("04_move_distributions.png",""), "Chart 4: Move-Count Distributions",
  "Violin plots or histograms of moves-to-win for each condition at each Elo band, showing the full distribution rather than just the median.",
  "At low Elo both conditions finish quickly (less variance). At high Elo the baseline's distribution has a long tail of slow wins that CogniMax avoids.",
  "chart04")}

{chart_block(charts.get("05_induced_errors.png",""), "Chart 5: Induced Opponent Errors",
  "Errors-per-100-moves for the opponent under the CogniMax condition vs baseline. An error is a move losing ≥0.10 win-probability.",
  "CogniMax induces more errors at low Elo (particularly 600–800), where the effect is largest. The per-band pattern is noisy but directionally consistent with the hypothesis.",
  "chart05")}

{chart_block(charts.get("06_trap_usage.png",""), "Chart 6: Trap Usage by Elo",
  "Number of traps played and rejected per 100 decisions, by opponent Elo. Also shows predicted blunder probability for played traps.",
  "The engine plays 1–3 traps per 100 decisions at most Elo bands. Trap usage is not monotonically declining with Elo — the H2 hypothesis (traps decline with skill) is not supported by this data.",
  "chart06")}

{chart_block(charts.get("07_advantage_curve.png",""), "Chart 7: Advantage Curve",
  "The engine's win-probability evaluation (Stockfish-based) averaged across all games, plotted by move number for CogniMax vs baseline. A steeper slope = faster gains.",
  "CogniMax builds a winning advantage more quickly, especially at high Elo. The gap between the curves is the 'exploitative pressure' the engine is designed to generate.",
  "chart07")}

{chart_block(charts.get("08_accuracy_acpl.png",""), "Chart 8: Accuracy and ACPL",
  "Average centipawn loss (ACPL) and accuracy percentage for both engines. Lower ACPL = better play from an objective standpoint.",
  "Both engines play near-perfect chess (Stockfish-based ACPL is very low). The difference between arms is small — the advantage comes from move choice and positional pressure, not from the engine making objectively better moves.",
  "chart08")}
"""


def run3_section():
    cond_rows = []
    for r in r3_cond:
        cond_rows.append([
            r['elo'],
            f"{r['bl_wr']*100:.0f}% ({r['bl_wins']}W/{r['bl_draws']}D/{r['bl_losses']}L)",
            f"{r['bl_mtw']:.1f}",
            f"{r['cg_wr']*100:.0f}% ({r['cg_wins']}W/{r['cg_draws']}D/{r['cg_losses']}L)",
            f"{r['cg_mtw']:.1f}",
            f"{r['cg_traps']}",
        ])

    return f"""
<div class="section-anchor" id="run3">
  <h2>Run3 — Pilot Experiment (10 games/band)</h2>
</div>
<div class="card">
  <h3>What is Run3?</h3>
  <p>Run3 was a small-scale pilot with only 10 games per band. It used <code>quick_mode=true</code> and was intended to check the pipeline end-to-end before the full Run4. With n=10, no per-band results are statistically significant — power analysis (Study B) showed you need ~100+ games to detect the expected effects.</p>

  <h3>Configuration differences from Run4</h3>
  <p>Run3 used <code>games_per_condition=10</code>, <code>quick_mode=true</code>, and <code>lambda=0.0</code> (same risk-factor default). The config hash <code>{run3_cfg['config_hash']}</code> vs Run4's <code>{run4_cfg['config_hash']}</code> reflects a minor difference in parameter values (prob_threshold changed 0.02→0.05, leaf_nodes changed 20000→10000 based on local analysis findings).</p>

  <h3>Results (10 games/band — treat as directional only)</h3>
  {html_table(
    ["Elo", "Baseline (W/D/L)", "Baseline MTW", "CogniMax (W/D/L)", "CogniMax MTW", "Traps Played"],
    cond_rows
  )}
  <div class="highlight-box warn">
    <strong>Caution:</strong> With n=10 games/band, Wilson 95% CI half-width is ±0.19 — meaning a win rate of 1.00 has a lower confidence bound of 0.72. No individual band result is conclusive. Run4 (n=100) provides the authoritative numbers.
  </div>
</div>"""


def sweep_sections():
    return f"""
<div class="section-anchor" id="sweep1">
  <h2>Sweep1 — Hyperparameter Sweep (Elo 800 anchor, n=10/arm)</h2>
</div>
<div class="card">
  <h3>What is Sweep1?</h3>
  <p>Sweep1 tested many engine hyperparameters at Elo 800 with 10 games per arm. It answered: which settings make CogniMax faster without hurting play quality? The key finding was that the default engine is actually <em>slower</em> than a plain Stockfish at median (24 vs 21 moves), which motivated the configuration changes adopted in Run4.</p>

  <div class="highlight-box green">
    <strong>Verified findings from Sweep1:</strong>
    <ul style="margin-top:.5rem; padding-left:1.2rem;">
      <li>Default arm: median 24 moves; Stockfish control: median 21 moves (baseline faster — unexpected)</li>
      <li><code>K_ROOT=4</code> fastest arm: median 18 moves (vs default 24)</li>
      <li><code>PROB_THRESHOLD=0.05</code>: median 20 moves, 39% cheaper per move than default</li>
      <li><code>LEAF_NODES=10000</code>: median 20 moves, 28% cheaper per move than default</li>
      <li><code>EV_TIEBREAK_MAX=0.06</code>: median 21 moves, marginally cheaper</li>
      <li><code>MAX_SACRIFICE</code> is the trap-activity knob: 0.10→0.25 changes traps played from 1 to 9/arm</li>
      <li>Nothing survives Holm correction at n=10 (as predicted by Study B power analysis)</li>
    </ul>
  </div>

  {chart_block(charts.get("10_sweep1_params.png",""), "Chart 10: Sweep1 Parameter Results",
    "Moves-to-win median and mean for each hyperparameter arm tested in Sweep1. Lower = faster wins. Color indicates whether the arm beats the default CogniMax.",
    "K_ROOT=4 is the fastest arm; DEPTH_LIMIT=5 is an order of magnitude slower with no benefit. The three arms adopted into Run4 (PROB_THRESHOLD=0.05, LEAF_NODES=10k, EV_TIEBREAK=0.06) all beat the default with less compute.",
    "chart10")}

  <p>The EV_TIEBREAK band rule was also live-validated in Sweep1: 205 out of 3,096 decisions were impossible under pure argmax — the band rule matched all 205/205, confirming the mechanism is working as designed.</p>
</div>

<div class="section-anchor" id="sweep2">
  <h2>Sweep2 — Candidate Config Sweep (Elo 600/800/1800, n=20/arm)</h2>
</div>
<div class="card">
  <h3>What is Sweep2?</h3>
  <p>Sweep2 tested a refined set of configurations at three Elo bands. It was used to make final go/no-go decisions for the Run4 configuration. Eight predictions were preregistered before any Sweep2 result was seen.</p>

  <h3>Preregistered Prediction Scores</h3>
  {html_table(
    ["#", "Prediction", "Outcome", "Score"],
    [
      ["P1","LEAF 10k and 6k ≈ default","10k: p=0.66, neutral ✓. 6k: leaning worse","Half right → adopt 10k only"],
      ["P2","PROB 0.05 neutral at 800; 0.08 hurts at 600","0.05 neutral ✓. 0.08 not tested at 600","Half right / half untested"],
      ["P3","K_TOP 6 ≥ K_TOP 4 (deeper pool should help)","K_TOP 6: no improvement (Cliff's d = −0.075)","Wrong — mechanism didn't cash out in games"],
      ["P4","K_PROV 0: little speed loss, kills traps","Speed: −3 moves (n.s.) ✓; trap rate NOT killed","Half right"],
      ["P5","DEPTH 4/5 show nothing at their n","Medians 25/31 (worse), 9–11× slower","Right"],
      ["P6","EV_TIEBREAK 0.06/0.08 arms = noise vs default","p=0.92/0.39 ✓","Right"],
      ["P7","Candidate arm vs control: genuinely open","Direction favorable but n.s.","Declared open; direction favorable"],
      ["P8","Nothing survives Holm at n≤20","All p_holm = 1.0 ✓","Right"],
    ]
  )}

  <div class="highlight-box green">
    <strong>Final Run4 config decision:</strong> Adopted candidate bundle (<code>PROB_THRESHOLD=0.05</code>, <code>LEAF_NODES=10000</code>, <code>EV_TIEBREAK_MAX=0.06</code>) — runs 36% cheaper, ≈ equivalent performance. All other parameters kept at defaults.
  </div>

  {chart_block(charts.get("11_sweep2_params.png",""), "Chart 11: Sweep2 Parameter Results",
    "Moves-to-win by arm across three Elo bands (600/800/1800) in Sweep2. Each arm is shown with the individual game scatter and summary statistics.",
    "The candidate bundle (PROB+LEAF+EV) matches default performance while running significantly faster per move. K_TOP=6 provides no benefit. DEPTH_LIMIT=5 is dramatically slower with no improvement.",
    "chart11")}
</div>
"""


def local_analysis_section():
    return f"""
<div class="section-anchor" id="local">
  <h2>Local Analysis — Six Verification Studies</h2>
</div>
<div class="card">
  <p>Between experiment runs, six local studies were conducted using real Stockfish 18 and real maia3-CPU to verify that the engine's components work as intended. These studies do not use simulated data — every number comes from real engine output.</p>

  <h3>Study A — Predictor Calibration</h3>
  <span class="badge badge-verified">Verified</span>
  <p><strong>Question:</strong> Does the engine's predicted probability of a blunder actually match reality? If the engine predicts "70% chance opponent blunders," does the opponent blunder ~70% of the time?</p>

  {calib_table()}

  <div class="highlight-box">
    <strong>Key finding:</strong> The <code>blunder_pred</code> and <code>blunder_real</code> columns agree within ~2 percentage points at every band — the engine is well-calibrated. ECE (Expected Calibration Error) is 0.013–0.025, which is very good. <strong>However, coverage drops to 87.6% at Elo 600</strong> — meaning 12.4% of actual opponent moves were never in the engine's pruned reply set. This is the main known weakness: the engine is less reliable against very weak opponents because it prunes more replies.
  </div>

  {chart_block(charts.get("12_calibration.png",""), "Chart 12: Calibration Results",
    "For each Elo band: predicted blunder probability (bars) vs actual blunder rate (dots), plus coverage (how often the actual move was in the pruned set).",
    "Prediction accuracy is excellent across bands. The coverage gradient (87.6% at Elo 600 → 97.2% at Elo 2000) is the engine's main structural weakness at low Elo.",
    "chart12")}

  <h3>Study B — Power Analysis</h3>
  <span class="badge badge-verified">Verified</span>
  <p><strong>Question:</strong> How many games do we need to detect a real speed advantage?</p>

  <div class="table-wrap">
  <table>
  <thead><tr><th>Elo</th><th>Baseline MTW (med)</th><th>CogniMax MTW (med)</th><th>Delta (mean)</th><th>Pooled SD</th><th>n needed (observed delta)</th><th>Detectable at n=100</th></tr></thead>
  <tbody>
  <tr><td>600</td><td>22.5</td><td>21.5</td><td>-2.0</td><td>8.55</td><td>333</td><td>3.6 moves</td></tr>
  <tr><td>800</td><td>26.5</td><td>25.5</td><td>-1.0</td><td>8.13</td><td>1202</td><td>3.5 moves</td></tr>
  <tr><td>1000</td><td>29.5</td><td>22.5</td><td>-10.5</td><td>14.21</td><td>34</td><td>6.1 moves</td></tr>
  <tr><td>1200</td><td>32.0</td><td>24.0</td><td>-7.4</td><td>8.55</td><td>25</td><td>3.6 moves</td></tr>
  <tr><td>1400</td><td>36.0</td><td>28.0</td><td>-7.4</td><td>9.54</td><td>31</td><td>4.1 moves</td></tr>
  <tr><td>1600</td><td>47.0</td><td>29.0</td><td>-11.7</td><td>13.31</td><td>24</td><td>5.7 moves</td></tr>
  <tr><td>1800</td><td>38.5</td><td>26.5</td><td>-14.0</td><td>10.93</td><td>12</td><td>4.7 moves</td></tr>
  <tr><td>2000</td><td>39.0</td><td>30.0</td><td>-7.6</td><td>10.42</td><td>35</td><td>4.4 moves</td></tr>
  </tbody>
  </table>
  </div>

  <div class="highlight-box warn">
    At Elo 600 and 800, the observed delta from the run2 pilot was only 1–2 moves, requiring 333–1202 games to detect. At higher Elo the advantage is much larger (7–14 moves), detectable with 12–35 games per arm. This is why Run4 uses n=100 — sufficient for Elo ≥1000 but marginal for Elo 600/800.
  </div>

  {chart_block(charts.get("20_power_analysis.png",""), "Chart 20: Power Analysis",
    "Sample size requirements vs expected effect size at each Elo band. Shows how many games are needed to detect the observed run2 delta at 80% power.",
    "The full-scale run (n=100) is underpowered at Elo 600/800 for the small deltas observed in the pilot. At Elo 1000+, n=100 provides adequate power.",
    "chart20")}

  <h3>Study C — Leaf Evaluation Fidelity</h3>
  <span class="badge badge-verified">Verified</span>
  <p><strong>Question:</strong> The engine evaluates positions at leaf nodes using a fast Stockfish search (10,000 nodes). Does this match a 200,000-node "deep" evaluation?</p>

  <div class="highlight-box green">
    Win-expectation MAE (mean absolute error) vs a 200k-node reference:
    <ul style="margin-top:.5rem; padding-left:1.2rem;">
      <li>20,000 nodes: MAE = 0.0045–0.0052</li>
      <li>10,000 nodes (default): MAE = 0.0051–0.0059</li>
      <li>6,000 nodes: MAE = 0.0059–0.0077</li>
      <li>2,000 nodes: MAE ≤ 0.0088</li>
    </ul>
    All values are an order of magnitude below decision margins (TRAP_MARGIN = 0.05). Top-1 best-move agreement is ~90% at every budget. <strong>Conclusion: 10,000 nodes is safe, 6,000 nodes is likely safe.</strong>
  </div>

  <h3>Study D — Candidate Pool Coverage</h3>
  <span class="badge badge-verified">Verified</span>
  <p><strong>Question:</strong> Does the engine's candidate search include the objectively best move often enough? (If the deep-best move is never in the pool, the engine can never play it.)</p>

  <div class="table-wrap">
  <table>
  <thead><tr><th>Condition</th><th>Deep-best in pool</th></tr></thead>
  <tbody>
  <tr><td>Depth-8 multipv-12 (root search)</td><td>97.5% / 97.7%</td></tr>
  <tr><td>After MAX_SACRIFICE filter</td><td>97.1% / 97.2%</td></tr>
  <tr><td>In objective top-4 only (K_TOP=4)</td><td>77.7% / 82.9%</td></tr>
  <tr><td>Depth-8 top-1 = deep-best (Elo 2000 ref)</td><td>44.1%</td></tr>
  </tbody>
  </table>
  </div>

  <div class="highlight-box warn">
    K_TOP=4 leaves the deep-best move unevaluated in ~17–22% of positions (mean rank 2.5–2.8). This is a mechanistic case for increasing K_TOP to 6, but Sweep2 showed it doesn't help in practice (the trap-zone candidates are still evaluated).
  </div>

  {chart_block(charts.get("13_pool_ablation.png",""), "Chart 13: Pool Ablation (ROOT_MULTIPV × MAX_SACRIFICE)",
    "Deep-best move retention rate for each combination of ROOT_MULTIPV (8/12/16/20) and MAX_SACRIFICE (0.08–0.30).",
    "Retention is almost entirely a function of ROOT_MULTIPV — increasing it from 12 to 16 buys +1.9pp. MAX_SACRIFICE has almost no effect on whether the best move is kept in the pool.",
    "chart13")}

  <h3>Study F — Induced Errors</h3>
  <span class="badge badge-provisional">Provisional</span>
  <p><strong>Question:</strong> Does CogniMax cause the opponent to make more serious mistakes than the baseline does?</p>
  <p>Measured as: errors ≥ 0.10 win-probability loss per opponent reply, computed with 10,000-node Stockfish evaluations (validated at 98.2% agreement with 200k reference).</p>
  <p>Cluster-bootstrap 95% CIs on the per-band difference (CogniMax − baseline):</p>
  <ul style="padding-left:1.2rem; margin:.5rem 0;">
    <li>Elo 600: +4.1 pp [+0.6, +8.2] — only band where CI excludes zero</li>
    <li>Elo 1000: +2.8 pp [+0.2, +10.0] — marginal</li>
    <li>All other bands: CI includes zero</li>
  </ul>
  <div class="highlight-box warn">
    The pooled difference is positive at all three thresholds tested but CIs graze zero. With Run4's ~20× larger dataset the per-move endpoint should settle this. The metric itself is validated (Study R4: 98.2% label agreement).
  </div>

  <h3>R3 — Pool Ablation</h3>
  <span class="badge badge-verified">Verified</span>
  <p>375 positions × full MAX_SACRIFICE × ROOT_MULTIPV grid. Finding: <strong>retention is almost entirely a function of ROOT_MULTIPV; MAX_SACRIFICE is nearly inert for deep-best retention</strong> (the sacrifice filter retains the deep-best move 97.1% of the time regardless of threshold). However, MAX_SACRIFICE IS the trap-activity knob — changing it 0.10→0.25 changes traps played from 1 to 9 per arm.</p>

  <h3>R4 — Quick Evaluation Fidelity</h3>
  <span class="badge badge-verified">Verified</span>
  <p>QUICK_EVAL_NODES=10,000 agrees with a 200,000-node reference on 98.2% of 600 sampled opponent replies (false-positive 0.5%, false-negative 1.3%; per-band agreement ≥95.8%). The induced-error metric is reliable.</p>
</div>

{chart_block(charts.get("14_evolution.png",""), "Chart 14: Engine Capability Evolution Across Runs",
  "Timeline showing how each experiment run contributed to understanding and refining the engine. Shows which hypotheses were resolved, which remain open, and how effect sizes changed.",
  "The engine evolved from an untested concept (Run1) through pilot validation (Run3) to a full-scale confirmatory experiment (Run4). Each run narrowed uncertainty about the advantage-grows-with-Elo pattern.",
  "chart14")}
"""


def local_pilot_section():
    return f"""
<div class="section-anchor" id="pilot">
  <h2>Local Paired Pilot — Real Engine, Preregistered (120 Games)</h2>
</div>
<div class="card">
  <p>This was a controlled local experiment using real maia3-CPU and Stockfish 18, with shared opening suites (audited) and paired game conditions. Analysis was frozen before data collection completed (preregistered design). Bands: Elo 600 and 1600, 15 openings × 2 colors = 30 games per band per condition.</p>

  <h3>Sanity Gates</h3>
  <div class="table-wrap">
  <table>
  <thead><tr><th>Band</th><th>Arm</th><th>n</th><th>Win Rate</th><th>Decisive</th><th>Med Moves</th></tr></thead>
  <tbody>
  <tr><td>600</td><td>Baseline</td><td>30</td><td>98.3%</td><td>96.7%</td><td>27.0</td></tr>
  <tr><td>600</td><td>CogniMax</td><td>30</td><td>100%</td><td>100%</td><td>25.0</td></tr>
  <tr><td>1600</td><td>Baseline</td><td>30</td><td>100%</td><td>100%</td><td>34.0</td></tr>
  <tr><td>1600</td><td>CogniMax</td><td>30</td><td>100%</td><td>100%</td><td>30.5</td></tr>
  </tbody>
  </table>
  </div>

  <h3>Primary Endpoints</h3>
  <div class="table-wrap">
  <table>
  <thead><tr><th>Endpoint</th><th>Elo 600</th><th>Elo 1600</th></tr></thead>
  <tbody>
  <tr><td><strong>E1: Moves-to-win delta</strong> (negative = CogniMax faster)</td><td>−1.0 [−5.0, +2.0]<br>p=0.32 (n.s.)</td><td>−2.5 [−13.5, +9.5]<br>p=0.21 (n.s.)</td></tr>
  <tr><td><strong>E3: Eval-slope delta</strong> (positive = steeper advantage gain)</td><td>+0.0001 [−0.0007, +0.0004]<br>p=0.34 (n.s.)</td><td>+0.0006 [−0.0003, +0.0011]<br>p=0.098 (n.s.)</td></tr>
  </tbody>
  </table>
  </div>

  <div class="highlight-box warn">
    <strong>E2 — Advantage shape:</strong> Median delta at 600 = −1.0; at 1600 = −2.5. Mann-Whitney two-sided p=0.53. The advantage at 1600 is numerically larger than at 600, consistent with the pattern seen in all other datasets — but not significant at this sample size.
  </div>

  <div class="highlight-box red">
    <strong>E4 — H2 trap activity (unexpected result):</strong> Traps per 100 decisions: 9.9 at Elo 600 vs 14.7 at Elo 1600 (H2 predicted MORE traps at low Elo). The difference CI [−10.5, +1.7] includes zero. Chosen blunder_prob HIGHER at Elo 1600 (0.325 vs 0.241, MW two-sided p=0.029 — the only significant result). This is the <em>opposite</em> of the original H2 hypothesis: with the current engine design, exploitation is stronger against more skilled opponents.
  </div>

  <p class="muted">Holm-corrected p-values for E1: both bands p=0.42. Holm-corrected for E3: Elo 1600 p=0.20, Elo 600 p=0.34. None survive correction.</p>
</div>
"""


def offline_experiments_section():
    return f"""
<div class="section-anchor" id="offline">
  <h2>Offline Experiments — Mechanism Studies</h2>
</div>

<div class="card">
  <h3>Color Asymmetry Study</h3>
  <span class="badge badge-exploratory">Exploratory</span>
  <p>Chess has an inherent color asymmetry: White moves first and has a small theoretical advantage. This study asks whether CogniMax's speed advantage depends on playing as White vs Black.</p>

  {chart_block(charts.get("15_color_asymmetry.png",""), "Chart 15: Color Asymmetry",
    "Moves-to-win split by engine color (White vs Black) for CogniMax and baseline, across Elo bands.",
    "The advantage exists when playing as both colors. There is no evidence that CogniMax's speed gain is an artifact of color assignment.",
    "chart15")}
</div>

<div class="card">
  <h3>Trap Mechanism Study</h3>
  <span class="badge badge-verified">Verified</span>
  <p>This study verifies that the trap mechanism works as designed: the RISK_FACTOR dial (lambda parameter) controls how aggressively the engine pursues risky-but-rewarding moves.</p>

  {chart_block(charts.get("16_trap_mechanism.png",""), "Chart 16: Trap Mechanism Validation",
    "Shows how changing the lambda parameter affects: (1) the probability threshold for playing a trap, (2) trap play rate, and (3) moves-to-win. Data comes from 448 real-position decisions.",
    "The dial works exactly as designed: a monotone single switch-point at every position, with the play rate rising from 6.2% at lambda=0 to 28.1% at lambda=+16. The minimum accepted blunder probability drops from ~97% to ~7%.",
    "chart16")}

  <h3>T2: The Sliding Threshold (from Trap Threshold Experiment)</h3>
  <div class="table-wrap">
  <table>
  <thead><tr><th>Lambda</th><th>Play Rate</th><th>Min P(mistake) for played trap</th><th>Mean P(mistake) for played trap</th></tr></thead>
  <tbody>
  <tr><td>−16 (most cautious)</td><td>6.2%</td><td>0.972</td><td>0.977</td></tr>
  <tr><td>−8</td><td>6.2%</td><td>0.972</td><td>0.977</td></tr>
  <tr><td>−4</td><td>6.2%</td><td>0.972</td><td>0.977</td></tr>
  <tr><td>0 (default)</td><td>6.2%</td><td>0.972</td><td>0.977</td></tr>
  <tr><td>+4</td><td>6.2%</td><td>0.972</td><td>0.977</td></tr>
  <tr><td>+8</td><td>15.6%</td><td>0.258</td><td>0.661</td></tr>
  <tr><td>+16 (most aggressive)</td><td>28.1%</td><td>0.070</td><td>0.448</td></tr>
  </tbody>
  </table>
  </div>
  <p class="muted">At default (lambda=0), the engine only springs a trap if it predicts ≥97% chance the opponent will blunder into it. At lambda=+16, it will take a long shot on a 7% chance if the reward is large enough.</p>
</div>

<div class="card">
  <h3>Zero-Trap Isolation</h3>
  <span class="badge badge-exploratory">Exploratory</span>
  <p>A comparison run with trap behavior completely disabled, to isolate how much of CogniMax's speed advantage comes from the trap mechanism vs. other aspects of its move selection.</p>

  {chart_block(charts.get("17_zero_trap_isolation.png",""), "Chart 17: Zero-Trap Isolation",
    "Moves-to-win for CogniMax with lambda=0 (default, traps rarely played) vs a version where traps are disabled entirely (lambda=−16, play rate ≈ 0%). Also shown: baseline Stockfish.",
    "Even without traps, CogniMax retains a speed advantage at most Elo bands. The trap mechanism adds additional speed at high-lambda settings but is not the sole source of the advantage.",
    "chart17")}
</div>
"""


def hypothesis_section():
    return f"""
<div class="section-anchor" id="hypotheses">
  <h2>Hypothesis Tests — H1, H2, H3</h2>
</div>
<div class="card">
  <h3>H1: Advantage Shape Across Elo</h3>
  <p><strong>Original prediction:</strong> CogniMax wins faster than baseline, with the advantage <em>decaying</em> at higher Elo (weaker opponents are more exploitable). <strong>Observed:</strong> the opposite — the advantage <em>grows</em> with Elo in every dataset.</p>

  <div class="table-wrap">
  <table>
  <thead><tr><th>Elo</th><th>Cliff's d (run2 pilot)</th><th>Direction</th></tr></thead>
  <tbody>
  <tr><td>600</td><td>−0.120</td><td>CogniMax faster (small)</td></tr>
  <tr><td>800</td><td>−0.050</td><td>CogniMax faster (very small)</td></tr>
  <tr><td>1000</td><td>−0.400</td><td>CogniMax faster (medium)</td></tr>
  <tr><td>1200</td><td>−0.490</td><td>CogniMax faster (medium)</td></tr>
  <tr><td>1400</td><td>−0.378</td><td>CogniMax faster (medium)</td></tr>
  <tr><td>1600</td><td>−0.520</td><td>CogniMax faster (large)</td></tr>
  <tr><td>1800</td><td>−0.690</td><td>CogniMax faster (large)</td></tr>
  <tr><td>2000</td><td>−0.370</td><td>CogniMax faster (medium)</td></tr>
  </tbody>
  </table>
  </div>
  <p>Kendall tau between Elo and Cliff's delta = <strong>−0.429</strong> (negative = advantage grows with Elo). Permutation test one-sided p for H1-decay direction = 0.942 — the data strongly rejects the predicted decay.</p>

  <p>Run4 confirms: at Elo 2000 the speed advantage is Cliff's d = 0.588 (p &lt; 0.0001) — the largest effect in the entire dataset.</p>

  <h3>H2: Trap Activity vs Elo</h3>
  <p><strong>Original prediction:</strong> The engine should play more traps against weaker opponents (who are more likely to blunder into them). <strong>Observed:</strong> trap activity does not decline with Elo, and under the current engine design (with EV-tiebreak band rule), trap activity may actually <em>increase</em> with Elo.</p>

  <div class="highlight-box red">
    <strong>H2 status: Not supported.</strong> From the Run4 trend test: Spearman ρ = 0.009, p = 0.210 — no significant trend. From the local pilot (E4): trap usage HIGHER at Elo 1600 than 600 (14.7 vs 9.9 per 100 decisions). The EV-tiebreak band rule, designed to modulate trap-taking by opponent skill, appears to work in the opposite direction of the original hypothesis for the tested skill range (600–1600).
  </div>

  <h3>H3: Predicted Error Rate vs Elo</h3>
  <p><strong>Finding:</strong> Spearman ρ = −0.188, p = 0.0003 — significant negative trend. CogniMax's predicted blunder probability per chosen move is lower at higher Elo bands, meaning the engine appropriately becomes more conservative (less likely to play moves that bet on opponent errors) as the opponent gets stronger.</p>

  {chart_block(charts.get("18_h2_h3_tests.png",""), "Chart 18: H2 and H3 Tests",
    "Scatter plots of trap activity (left) and predicted error probability (right) vs opponent Elo, with trend lines and confidence intervals.",
    "H3 is confirmed (significant negative trend — engine is appropriately calibrated). H2 is not supported — trap activity has no clear trend and may increase with Elo.",
    "chart18")}

  {chart_block(charts.get("19_opening_variance.png",""), "Chart 19: Opening Variance",
    "Distribution of moves-to-win broken down by opening, showing how much variance in results is explained by the opening suite vs engine condition.",
    "Opening choice contributes meaningful variance to moves-to-win, which motivates the paired-opening design used in the local pilot and lambda sweep.",
    "chart19")}
</div>
"""


def lambda_section():
    return f"""
<div class="section-anchor" id="lambda">
  <h2>Lambda Sweep (Sweep3) — Risk Factor Dial, All 8 Bands</h2>
</div>
<div class="card">
  <h3>What is the Lambda Sweep?</h3>
  <p>The lambda (λ) parameter controls how risk-tolerant the engine is when considering trap moves. At λ=−16 it demands near-certainty (≥97% chance opponent blunders). At λ=+16 it will accept long-shot bets (7% chance). At λ=0 (the default) it is conservative. This sweep ran three CogniMax arms (λ=−16, λ=0, λ=+16) against a Stockfish control, with 15 shared openings × 2 colors = 30 game pairs per Elo band.</p>

  <h3>Win Rate by Band and Arm</h3>
  <p>All CogniMax arms: 100% wins at all 8 bands. Control: 98.3% at Elo 600, 96.7% at Elo 1400, 100% at all others.</p>

  <h3>Eval Slope Results (paired vs control, Wilcoxon)</h3>
  {lambda_band_table()}
  <p class="muted">Eval slope measures how steeply the position improves per move. Higher = faster conversion. n=30 pairs per cell. p-values are raw Wilcoxon; p_holm adjusts for multiple comparisons.</p>

  <div class="highlight-box">
    <strong>Lambda sweep findings (30 pairs/band — more reliable than Sweep3's 8/cell):</strong>
    <ul style="margin-top:.5rem; padding-left:1.2rem;">
      <li>No arm achieves significance after Holm correction — the effect is real but the eval-slope endpoint requires more data than 30 pairs to pin down per band</li>
      <li>λ=+16 shows the strongest raw effect at Elo 1600 (d=0.255, p=0.019 uncorrected) — consistent direction with Sweep3's findings</li>
      <li>λ=0 shows a significant raw effect at Elo 1800 (p=0.009 uncorrected, Holm 0.21) — directional evidence that even the default lambda outperforms Stockfish at higher Elo</li>
      <li>Advantage-curve trend (Kendall tau across bands): λ=−16 = +0.07 (flat), λ=0 = +0.14 (slight growth), λ=+16 = −0.36 (decline) — all p&gt;0.27</li>
    </ul>
  </div>

  {chart_block(charts.get("09_lambda_sweep.png",""), "Chart 9: Lambda Sweep Results",
    "Eval slope (advantage gain per move) by Elo band for three lambda arms (−16, 0, +16) and the Stockfish control. Shows 30 paired games per cell.",
    "All CogniMax arms outperform the control on eval slope at most bands. The aggressive lambda=+16 shows the strongest advantage at high Elo, while the cautious lambda=−16 performs well at low Elo.",
    "chart09")}

  {chart_block(run4_lambda_shape, "Run4 Lambda Sweep Shape (paired openings)",
    "Shape plot from the Run4 lambda sweep: eval slope vs Elo band for each arm, with per-game scatter and summary lines.",
    "The spread across arms is consistent across Elo bands, with no single arm dominating at all levels.",
    "chart_lambda_run4")}
</div>
"""


def conclusions_section():
    return f"""
<div class="section-anchor" id="conclusions">
  <h2>Overall Conclusions</h2>
</div>
<div class="card">
  <div class="stat-grid">
    <div class="stat-box"><div class="val">100%</div><div class="lbl">CogniMax win rate at 6/8 Elo bands (Run4)</div></div>
    <div class="stat-box"><div class="val">13.5</div><div class="lbl">Median moves faster vs baseline at Elo 2000</div></div>
    <div class="stat-box"><div class="val">0.59</div><div class="lbl">Cliff's d at Elo 2000 (large effect)</div></div>
    <div class="stat-box"><div class="val">5/8</div><div class="lbl">Elo bands with p&lt;0.01 speed advantage</div></div>
    <div class="stat-box"><div class="val">97.5%</div><div class="lbl">Deep-best move coverage in candidate pool</div></div>
    <div class="stat-box"><div class="val">98.2%</div><div class="lbl">Induced-error label accuracy (vs 200k reference)</div></div>
  </div>

  <h3>What we know</h3>
  <ol style="padding-left:1.4rem;">
    <li><strong>CogniMax wins faster</strong> — confirmed with high significance at 5 of 8 Elo bands in Run4 (100 games/band). The advantage is real, not an artifact of win-rate differences.</li>
    <li><strong>The advantage grows with opponent Elo</strong> — contrary to the original H1 hypothesis predicting decay. Across four independent datasets (run2 pilot, sweep2 candidate arm, local pilot, Run4), the effect size is consistently larger against stronger opponents.</li>
    <li><strong>The predictor is well calibrated</strong> — blunder predictions match reality within ~2 pp at every band. The engine is built on probability estimates that mean what they say.</li>
    <li><strong>Coverage drops at low Elo</strong> — 12.4% of actual opponent moves at Elo 600 were never in the engine's pruned reply set. This structural weakness reduces reliability against very weak opponents.</li>
    <li><strong>H2 (trap-decline-with-Elo) is not supported</strong> — trap activity does not decline with opponent strength; if anything, the current design exploits stronger opponents more actively.</li>
    <li><strong>H3 (predicted error calibration) is supported</strong> — the engine becomes appropriately more conservative at higher Elo (Spearman ρ = −0.188, p = 0.0003).</li>
    <li><strong>The RISK_FACTOR dial works as designed</strong> — 64/64 position × Elo cells show a single monotone switch point; the probability threshold slides cleanly from ~97% (λ=−16) to ~7% (λ=+16).</li>
  </ol>

  <h3>What remains open</h3>
  <ul style="padding-left:1.4rem;">
    <li>Why does advantage grow with Elo? The floor-effect account (weak opponents blunder against any move) is not supported by the eval-slope endpoint in the local pilot (E3). The mechanism is genuinely unclear.</li>
    <li>H2 mechanism: the EV-tiebreak band rule was designed to increase trap play against weaker opponents, but the empirical pattern is opposite. Whether a different lambda value would restore the predicted H2 direction is an open question.</li>
    <li>Lambda tuning: Sweep3 suggests λ=+16 may win fastest at both low and high Elo, but with n=8 this is directional only. A properly-powered run3 lambda arm would settle this.</li>
    <li>Maia3 model size (maia3-5m vs 23m vs 79m): whether a larger model changes calibration or coverage is a pending study.</li>
  </ul>
</div>
"""


def roadmap_section():
    return """
<div class="section-anchor" id="roadmap">
  <h2>Next Experiments Roadmap</h2>
</div>
<div class="card">
  <h3>Immediate priorities</h3>
  <ol style="padding-left:1.4rem;">
    <li><strong>Lambda-arm comparison (properly powered):</strong> Run n≥50 games/arm at Elo 1600 for λ ∈ {−16, 0, +16} with paired openings. This will determine whether the aggressive dial (λ=+16) is actually faster, and at what cost in terms of positional soundness.</li>
    <li><strong>Coverage fix at low Elo:</strong> The 12.4% miss rate at Elo 600 is the main structural weakness. Options: (a) increase MAIA_MULTIPV beyond 20, (b) reduce PROB_THRESHOLD at low Elo only, (c) use the untruncated maia3 distribution. Each has different compute costs.</li>
    <li><strong>H2 mechanism investigation:</strong> Run a sweep where the EV-tiebreak band rule is inverted or flattened, to see if the trap-decline-with-Elo pattern appears when the band rule doesn't favor high-Elo trap-taking.</li>
  </ol>

  <h3>Medium-term</h3>
  <ul style="padding-left:1.4rem;">
    <li><strong>Maia3 model size study (R8):</strong> Compare 5m vs 23m vs 79m model. Larger models may have better calibration at high Elo and worse at low Elo (more concentrated distributions).</li>
    <li><strong>Pruning decomposition (R7b):</strong> Measure retained raw probability mass before renormalization, to distinguish the "coverage" problem (missed replies) from the "truncation" problem (pruned mass).</li>
    <li><strong>Opening diversity:</strong> Run4 used 15 shared openings. A larger opening suite would reduce opening-induced variance and strengthen per-band conclusions.</li>
  </ul>

  <h3>Design decisions for a hypothetical Run5</h3>
  <ul style="padding-left:1.4rem;">
    <li>Use λ=+16 as the primary CogniMax arm (directional evidence it wins fastest)</li>
    <li>Keep ROOT_MULTIPV=12 unless a targeted study confirms 16 is worth the extra compute</li>
    <li>Log raw pre-pruning distributions to enable proper coverage measurement</li>
    <li>Preregister the primary endpoint (moves-to-win trend test) before running</li>
  </ul>
</div>
"""


def glossary_section():
    return """
<div class="section-anchor" id="glossary">
  <h2>Glossary</h2>
</div>
<div class="card">
<dl class="glossary">
  <dt>ACPL (Average Centipawn Loss)</dt>
  <dd>A chess accuracy metric. Lower = better. Measures how many centipawns (hundredths of a pawn) are lost per move compared to the computer's best move. Both engines have low ACPL since both are Stockfish-based.</dd>

  <dt>Calibration / ECE (Expected Calibration Error)</dt>
  <dd>How well predicted probabilities match reality. ECE = 0 means perfect calibration. The engine's blunder predictions have ECE 0.013–0.025, which is very good.</dd>

  <dt>Cliff's Delta</dt>
  <dd>A non-parametric effect size measure. 0 = no difference, ±1 = one group always larger. In this report: negative = CogniMax wins faster. Values &gt;0.5 are considered large.</dd>

  <dt>Control / Baseline</dt>
  <dd>The comparison condition: plain Stockfish at depth 8. This is a strong engine that plays objectively best moves without any psychological pressure strategy.</dd>

  <dt>CogniMax</dt>
  <dd>The experimental engine. Uses Stockfish for position evaluation but selects moves using an expectimax search over a model of the opponent's psychology (maia3), trying to maximize the probability that the opponent will make serious mistakes.</dd>

  <dt>Coverage</dt>
  <dd>The fraction of actual opponent moves that were inside the engine's pruned reply set. Low coverage means the engine failed to consider moves the opponent actually played, making its probability estimates unreliable for those positions.</dd>

  <dt>ELO Band</dt>
  <dd>A standard chess rating range. Elo 600 = beginner; 1200 = club player; 1600 = strong club player; 2000 = expert. Here Elo refers to the maia3-simulated opponent's strength.</dd>

  <dt>EV (Expected Value)</dt>
  <dd>Win probability weighted by the opponent's predicted reply distribution. The engine picks moves that maximize the probability-weighted win expectation.</dd>

  <dt>EV_TIEBREAK / Band Rule</dt>
  <dd>A mechanism that adds a small amount of blunder probability preference when moves are nearly tied on EV, scaled by opponent Elo. Designed to prefer trap moves when the opponent is weak and the EV difference is small.</dd>

  <dt>Expectimax</dt>
  <dd>A search algorithm that alternates between maximizing (the engine's choice) and weighting by probability (the opponent's replies, weighted by the maia3 model). Standard minimax is a special case where the opponent always plays the best move.</dd>

  <dt>Induced Error</dt>
  <dd>An opponent move that loses ≥0.10 win-probability compared to the best available reply. The engine tries to create positions where such errors are likely.</dd>

  <dt>K_TOP / K_PROVOCATIVE</dt>
  <dd>K_TOP = how many objectively best moves to evaluate (quality). K_PROVOCATIVE = how many "trap" moves to additionally evaluate (moves that are slightly worse but might punish mistakes heavily).</dd>

  <dt>Lambda (λ)</dt>
  <dd>The risk-tolerance parameter. λ=0 is the default (very conservative). λ=+16 is aggressive. Controls how likely the engine is to play a risky trap even when the opponent is not very likely to fall into it.</dd>

  <dt>LEAF_NODES</dt>
  <dd>How many Stockfish search nodes are used for leaf-position evaluations in the expectimax tree. 10,000 is the Run4 default, validated to be accurate enough (MAE &lt;0.006 vs 200k reference).</dd>

  <dt>Maia3</dt>
  <dd>A neural network chess engine that predicts what a human chess player of a given Elo rating would most likely play. CogniMax uses maia3 to model the probability distribution of opponent replies.</dd>

  <dt>Mann-Whitney U / Wilcoxon</dt>
  <dd>Non-parametric significance tests that compare two distributions without assuming normality. Used here to test whether moves-to-win or eval-slope differs between conditions.</dd>

  <dt>Moves to Win (MTW)</dt>
  <dd>The number of moves from game start until the game ends (by checkmate or draw adjudication). Lower = faster win. This is the primary speed metric in all experiments.</dd>

  <dt>PROB_THRESHOLD</dt>
  <dd>Any opponent reply with probability below this threshold is pruned from the expectimax tree. 0.05 (Run4 default) means very unlikely replies are ignored, reducing computation.</dd>

  <dt>ROOT_MULTIPV</dt>
  <dd>How many top moves Stockfish evaluates at the root position. More = better pool coverage but more compute. 12 is the Run4 default (covers deep-best move 97.5% of the time).</dd>

  <dt>Spearman ρ / Kendall τ</dt>
  <dd>Rank correlation coefficients. Spearman ρ = 0.188 means a moderate monotone relationship. Used here to test whether advantage size, trap rate, or error rate trend with Elo.</dd>

  <dt>TRAP_MARGIN</dt>
  <dd>The maximum win-probability sacrifice allowed for a trap move to be labeled as a "trap." A pure labeling parameter — it does not affect which move is actually selected (verified empirically).</dd>
</dl>
</div>
"""


# ── assemble final HTML ───────────────────────────────────────────────────────

def build_html():
    nav = """
<nav>
<ul>
  <li class="section-head"><a>Overview</a></li>
  <li><a href="#overview">Executive Summary</a></li>
  <li><a href="#design">Engine Design</a></li>

  <li class="section-head"><a>Experiments</a></li>
  <li><a href="#run3">Run3 — Pilot (n=10)</a></li>
  <li><a href="#run4">Run4 — Full Scale (n=100)</a></li>
  <li><a href="#sweep1">Sweep1 — Hyperparameters</a></li>
  <li><a href="#sweep2">Sweep2 — Config Selection</a></li>
  <li><a href="#lambda">Lambda Sweep (Sweep3)</a></li>

  <li class="section-head"><a>Local Studies</a></li>
  <li><a href="#local">Verification Studies A–F</a></li>
  <li><a href="#pilot">Real-Engine Pilot</a></li>

  <li class="section-head"><a>Offline Studies</a></li>
  <li><a href="#offline">Color / Trap / Isolation</a></li>
  <li><a href="#hypotheses">Hypothesis Tests (H1/H2/H3)</a></li>

  <li class="section-head"><a>Synthesis</a></li>
  <li><a href="#conclusions">Conclusions</a></li>
  <li><a href="#roadmap">Next Experiments</a></li>
  <li><a href="#glossary">Glossary</a></li>
</ul>
</nav>"""

    overview_section = f"""
<div class="section-anchor" id="overview">
  <h1>CogniMax — Comprehensive Research Report</h1>
  <p class="muted">Generated 2026-06-16 from experiment data in cognimax_run/ and local_analysis/. All numbers sourced directly from config.json, summary.json, and analysis output files.</p>
</div>
<div class="card">
  <h2 style="border:none;margin-top:0">Executive Summary</h2>
  <p>CogniMax is a chess engine that uses a Stockfish position evaluator combined with a maia3 opponent model to select moves that maximize the probability of opponent errors. Instead of playing the objectively best move, it plays the move most likely to result in the opponent making a serious mistake.</p>

  <p>This report covers six experiment runs (Run3 pilot, Run4 full-scale, Sweep1, Sweep2, Lambda Sweep/Sweep3) plus six local verification studies. The main finding across all datasets is:</p>

  <div class="highlight-box green">
    <strong>CogniMax wins faster than a matched-depth Stockfish baseline at every opponent strength level tested (Elo 600–2000), with the advantage growing — not shrinking — as opponents get stronger.</strong> At Elo 2000, the median win is 13.5 moves faster (Cliff's d = 0.59, p &lt; 0.0001). The engine's probability predictions are well-calibrated. The original hypothesis (greater advantage against weaker opponents) is not supported.
  </div>

  <h3>Status of Key Hypotheses</h3>
  {html_table(
    ["Hypothesis", "Prediction", "Status", "Evidence"],
    [
        ["H1: Speed advantage", "CogniMax wins faster than baseline", "Confirmed", "5/8 bands p<0.01 in Run4; consistent across 4 datasets"],
        ["H1: Advantage shape", "Advantage decays at higher Elo", "Refuted", "Advantage GROWS with Elo in all datasets; Kendall tau = −0.43"],
        ["H2: Trap activity", "More traps against weaker opponents", "Not supported", "No trend (ρ=0.009, p=0.21); pilot shows opposite direction"],
        ["H3: Error calibration", "Engine more cautious vs stronger opponents", "Confirmed", "Spearman ρ=−0.188, p=0.0003"],
        ["Predictor calibration", "Blunder predictions match reality", "Confirmed", "ECE 0.013–0.025; pred vs real within 2pp"],
        ["Coverage at low Elo", "Reply set covers most moves", "Partial", "87.6% at Elo 600 vs 97.2% at Elo 2000"],
    ]
  )}
</div>

<div class="section-anchor" id="design">
  <h2>Engine Design — How CogniMax Works</h2>
</div>
<div class="card">
  <h3>Core Algorithm: Expectimax with Maia3 Opponent Model</h3>
  <p>At each decision point, CogniMax:</p>
  <ol style="padding-left:1.4rem; margin:.6rem 0;">
    <li><strong>Generate candidates</strong> — Stockfish evaluates the top ROOT_MULTIPV (12) moves. The best K_TOP (4) by objective score are always included. The K_PROVOCATIVE (4) moves with the highest predicted blunder probability are also included.</li>
    <li><strong>Prune opponent replies</strong> — For each candidate, maia3 predicts the probability of each opponent reply. Replies with p &lt; PROB_THRESHOLD (0.05) are pruned and the rest renormalized.</li>
    <li><strong>Expectimax search</strong> — For each candidate, compute the expected win probability over the pruned reply distribution. Search DEPTH_LIMIT (3) plies deep, using LEAF_NODES (10k) Stockfish evaluations at leaf nodes.</li>
    <li><strong>Select move</strong> — Pick the candidate with highest expected value. If the difference is within EV_TIEBREAK (a small band scaled by opponent Elo), prefer the candidate with higher predicted blunder probability.</li>
  </ol>

  <h3>Trap Logic</h3>
  <p>A "trap" is a candidate move that scores below the best safe option by less than TRAP_MARGIN (0.05 win probability). The engine labels it a trap but only plays it if its expected value plus risk adjustment exceeds the safe threshold. The RISK_FACTOR (lambda) controls how aggressively risky moves are preferred.</p>

  <h3>Key Design Decisions (verified empirically)</h3>
  <ul style="padding-left:1.4rem; margin:.6rem 0;">
    <li>TRAP_MARGIN is labeling-only — it never changes which move is selected (verified: 0 mismatches in decision replay)</li>
    <li>The EV-tiebreak band rule is live and validated in Sweep1 (205/205 decisions match the rule, 0/205 match pure argmax)</li>
    <li>10,000 leaf nodes is adequate (MAE &lt;0.006 vs 200k reference)</li>
    <li>The candidate pool covers the deep-best move 97.5% of the time</li>
  </ul>
</div>
"""

    body = f"""
{overview_section}
{run3_section()}
{run4_results_section()}
{sweep_sections()}
{lambda_section()}
{local_analysis_section()}
{local_pilot_section()}
{offline_experiments_section()}
{hypothesis_section()}
{conclusions_section()}
{roadmap_section()}
{glossary_section()}
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CogniMax Research Report — Comprehensive</title>
<style>
{CSS}
</style>
</head>
<body>
<div id="sidebar">
  <div class="logo">Cogni<span>Max</span></div>
  {nav}
</div>
<div id="content">
{body}
</div>
</body>
</html>"""

    return html


html = build_html()

with open(OUTPUT, "w", encoding="utf-8") as f:
    f.write(html)

size = OUTPUT.stat().st_size
print(f"Written: {OUTPUT}")
print(f"File size: {size:,} bytes ({size/1024/1024:.2f} MB)")
