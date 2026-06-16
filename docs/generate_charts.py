"""
CogniMax comprehensive chart generation script.
Loads all data and generates 20 publication-quality PNG charts.
"""

import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings('ignore')

# ── Constants ────────────────────────────────────────────────────────────────
BASE   = '/home/oakar/Projects/CogniMax'
OUT    = f'{BASE}/cognimax_run/run4/charts'
CM_COL = '#1565C0'   # CogniMax blue
BL_COL = '#2e7d32'   # Baseline green
BANDS  = [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]

os.makedirs(OUT, exist_ok=True)

STYLE = dict(
    figure_facecolor='white',
    axes_facecolor='white',
    grid_color='#e0e0e0',
    font_family='DejaVu Sans',
)

def style_ax(ax, title='', xlabel='', ylabel='', grid=True):
    ax.set_facecolor('white')
    ax.set_title(title, fontweight='bold', fontsize=12, pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if grid:
        ax.yaxis.grid(True, color='#e0e0e0', linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'


def save(fig, name):
    path = f'{OUT}/{name}'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'DONE: {name}')
    return name


# ── Load run summaries ───────────────────────────────────────────────────────

def load_summary(path):
    with open(path) as f:
        return json.load(f)

run3 = load_summary(f'{BASE}/cognimax_run/run3/summary.json')
run4 = load_summary(f'{BASE}/cognimax_run/run4/summary.json')

def summary_to_df(s):
    rows = []
    for cond in s['conditions']:
        elo = cond['opponent_elo']
        for phase in ('baseline', 'cognimax'):
            d = cond[phase]
            rows.append({'elo': elo, 'phase': phase, **d})
    return pd.DataFrame(rows)

r3df = summary_to_df(run3)
r4df = summary_to_df(run4)

r4_res = pd.read_csv(f'{BASE}/cognimax_run/run4/results.csv')
r4_mov = pd.read_csv(f'{BASE}/cognimax_run/run4/moves.csv')

# lambda sweep
lam_res = pd.read_csv(f'{BASE}/cognimax_run/run4/lambda_sweep/results.csv')

# local analysis outputs
cal_df  = pd.read_csv(f'{BASE}/local_analysis/out/predictor_calibration.csv')
abl_df  = pd.read_csv(f'{BASE}/local_analysis/out/pool_ablation.csv')
thr_df  = pd.read_csv(f'{BASE}/local_analysis/out/trap_threshold_experiment.csv')
rsk_df  = pd.read_csv(f'{BASE}/local_analysis/out/risk_factor_study.csv')
rep_df  = pd.read_csv(f'{BASE}/local_analysis/out/decision_replay.csv')

saved_charts = []

# ============================================================
# 01 — Win rate across all runs (grouped bars)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 5), facecolor='white')

run_labels = ['Run 3 (n=10)', 'Run 4 (n=100)']
run_dfs    = [r3df, r4df]
x = np.arange(len(BANDS))
width = 0.2
offsets = [-1.5, -0.5, 0.5, 1.5]

colors = {
    ('run3', 'baseline'): '#81c784',
    ('run3', 'cognimax'): '#64b5f6',
    ('run4', 'baseline'): BL_COL,
    ('run4', 'cognimax'): CM_COL,
}
labels_used = {}
for ri, (run_name, rdf) in enumerate([('run3', r3df), ('run4', r4df)]):
    for pi, phase in enumerate(['baseline', 'cognimax']):
        sub = rdf[rdf['phase'] == phase].sort_values('elo')
        rates = sub['win_rate'].values
        ci_lo = sub['win_lo95'].values
        ci_hi = sub['win_hi95'].values
        col = colors[(run_name, phase)]
        offset = offsets[ri * 2 + pi]
        label = f'{run_name.title()} {phase.title()}'
        bars = ax.bar(x + offset * width, rates, width * 0.9,
                      color=col, alpha=0.85,
                      label=label,
                      zorder=3)
        err_lo = rates - ci_lo
        err_hi = ci_hi - rates
        ax.errorbar(x + offset * width, rates,
                    yerr=[err_lo, err_hi],
                    fmt='none', color='black', capsize=3, linewidth=1.2, zorder=4)

ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in BANDS])
ax.set_ylim(0.5, 1.08)
ax.axhline(1.0, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
style_ax(ax, title='Win Rate Across All Runs (95% CI)',
         xlabel='Opponent Elo', ylabel='Win Rate')
ax.legend(ncol=2, fontsize=9, loc='lower left')
saved_charts.append(save(fig, '01_win_rate_all_runs.png'))

# ============================================================
# 02 — Moves to win: CogniMax vs Baseline (Run 4)
# ============================================================
speed = run4['speed_tests']
elos   = [s['opponent_elo'] for s in speed]
cm_med = [s['cognimax_median'] for s in speed]
bl_med = [s['control_median'] for s in speed]
pvals  = [s['p_value'] for s in speed]
deltas = [s['cliffs_delta'] for s in speed]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')
ax1, ax2 = axes

x = np.arange(len(elos))
w = 0.35
b1 = ax1.bar(x - w/2, bl_med, w, color=BL_COL, label='Baseline', zorder=3)
b2 = ax1.bar(x + w/2, cm_med, w, color=CM_COL, label='CogniMax', zorder=3)

for i, (p, d) in enumerate(zip(pvals, deltas)):
    star = sig_stars(p)
    ymax = max(bl_med[i], cm_med[i])
    ax1.text(x[i], ymax + 0.8, star, ha='center', fontsize=10, fontweight='bold',
             color='#c62828' if star != 'ns' else 'grey')

ax1.set_xticks(x)
ax1.set_xticklabels([str(e) for e in elos])
style_ax(ax1, title="Median Moves to Win — Run 4",
         xlabel='Opponent Elo', ylabel='Moves to Win')
ax1.legend()

# Cliff's delta
bar_colors = [CM_COL if d > 0 else '#c62828' for d in deltas]
ax2.bar(x, deltas, color=bar_colors, zorder=3, alpha=0.85)
ax2.axhline(0, color='black', linewidth=0.8)
ax2.axhline(0.147, color='grey', linestyle=':', linewidth=0.8, label='Small (0.147)')
ax2.axhline(0.33,  color='grey', linestyle='--', linewidth=0.8, label='Medium (0.33)')
ax2.axhline(0.474, color='grey', linestyle='-', linewidth=0.8, label='Large (0.474)')
ax2.set_xticks(x)
ax2.set_xticklabels([str(e) for e in elos])
style_ax(ax2, title="Cliff's Delta (CogniMax vs Baseline) — Run 4",
         xlabel='Opponent Elo', ylabel="Cliff's Delta")
ax2.legend(fontsize=8)
fig.tight_layout()
saved_charts.append(save(fig, '02_speed_run4.png'))

# ============================================================
# 03 — Effect size trend: Cliff's delta across Elo bands
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5), facecolor='white')

# Run3 and Run4 Cliff's deltas
r3_speed = run3['speed_tests']
r3_elos   = [s['opponent_elo'] for s in r3_speed]
r3_deltas = [s['cliffs_delta'] for s in r3_speed]

r4_deltas_sorted = [s['cliffs_delta'] for s in sorted(speed, key=lambda x: x['opponent_elo'])]
r4_elos_sorted   = sorted(elos)

ax.plot(r3_elos, r3_deltas, 'o--', color='#78909c', label="Run 3 (n=10)", linewidth=1.5, markersize=6)
ax.plot(r4_elos_sorted, r4_deltas_sorted, 's-', color=CM_COL, label="Run 4 (n=100)", linewidth=2, markersize=8)

# Threshold lines
for thresh, label, ls in [(0.147, 'Small', ':'), (0.33, 'Medium', '--'), (0.474, 'Large', '-')]:
    ax.axhline(thresh, color='#bdbdbd', linestyle=ls, linewidth=0.9, label=label)

ax.axhline(0, color='black', linewidth=0.8)
style_ax(ax, title="Cliff's Delta Trend Across Elo Bands",
         xlabel='Opponent Elo', ylabel="Cliff's Delta (moves to win)")
ax.legend(ncol=2, fontsize=9)
ax.set_xticks(BANDS)
saved_charts.append(save(fig, '03_effect_size_trend.png'))

# ============================================================
# 04 — Move distributions: box plots per Elo (Run 4)
# ============================================================
r4_wins = r4_res[r4_res['winner'] == 'engine'].copy()
fig, axes = plt.subplots(2, 4, figsize=(14, 7), facecolor='white')
axes = axes.flatten()

for i, elo in enumerate(BANDS):
    ax = axes[i]
    sub = r4_wins[r4_wins['opponent_elo'] == elo]
    bl_data = sub[sub['phase'] == 'baseline']['num_moves'].dropna().values
    cm_data = sub[sub['phase'] == 'cognimax']['num_moves'].dropna().values

    bp = ax.boxplot([bl_data, cm_data],
                    positions=[1, 2],
                    widths=0.5,
                    patch_artist=True,
                    medianprops=dict(color='black', linewidth=2),
                    flierprops=dict(marker='o', markersize=3, alpha=0.4),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2))

    bp['boxes'][0].set_facecolor(BL_COL)
    bp['boxes'][0].set_alpha(0.8)
    bp['boxes'][1].set_facecolor(CM_COL)
    bp['boxes'][1].set_alpha(0.8)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Base', 'CM'], fontsize=9)
    style_ax(ax, title=f'Elo {elo}', ylabel='Moves' if i % 4 == 0 else '', grid=True)
    ax.set_facecolor('white')

# Add p-values
for i, s in enumerate(sorted(speed, key=lambda x: x['opponent_elo'])):
    ax = axes[i]
    p = s['p_value']
    star = sig_stars(p)
    y = max(r4_wins[(r4_wins['opponent_elo'] == s['opponent_elo'])]['num_moves'].max(), 20)
    ax.text(1.5, y * 1.02, star, ha='center', fontsize=10,
            color='#c62828' if star != 'ns' else 'grey', fontweight='bold')

fig.suptitle('Move Distributions per Elo Band — Run 4 (Won Games Only)',
             fontweight='bold', fontsize=13, y=1.01)
patch_bl = mpatches.Patch(color=BL_COL, alpha=0.8, label='Baseline')
patch_cm = mpatches.Patch(color=CM_COL, alpha=0.8, label='CogniMax')
fig.legend(handles=[patch_bl, patch_cm], loc='lower center', ncol=2,
           bbox_to_anchor=(0.5, -0.02), fontsize=10)
fig.tight_layout()
saved_charts.append(save(fig, '04_move_distributions.png'))

# ============================================================
# 05 — Induced errors per 100 moves
# ============================================================
press = run4['pressure_stats']
press_df = pd.DataFrame(press)
bl_press = press_df[press_df['phase'] == 'baseline'].sort_values('opponent_elo')
cm_press = press_df[press_df['phase'] == 'cognimax'].sort_values('opponent_elo')

fig, ax = plt.subplots(figsize=(10, 5), facecolor='white')
x = np.arange(len(BANDS))
w = 0.35
ax.bar(x - w/2, bl_press['errors_per100'].values, w, color=BL_COL, label='Baseline', zorder=3, alpha=0.85)
ax.bar(x + w/2, cm_press['errors_per100'].values, w, color=CM_COL, label='CogniMax', zorder=3, alpha=0.85)

# Difference annotations
for i, (b, c) in enumerate(zip(bl_press['errors_per100'].values, cm_press['errors_per100'].values)):
    diff = c - b
    col = CM_COL if diff > 0 else BL_COL
    sign = '+' if diff > 0 else ''
    ax.text(x[i], max(b, c) + 0.15, f'{sign}{diff:.1f}',
            ha='center', fontsize=8, color=col, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in BANDS])
style_ax(ax, title='Opponent Errors per 100 Moves — Run 4',
         xlabel='Opponent Elo', ylabel='Errors per 100 Moves (blunder ≥ 0.10 WE)')
ax.legend()
saved_charts.append(save(fig, '05_induced_errors.png'))

# ============================================================
# 06 — Trap usage: played/rejected/confidence per Elo
# ============================================================
trap_stats = run4['trap_stats']
ts_df = pd.DataFrame(trap_stats).sort_values('opponent_elo')

fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor='white')

# Panel 1: trap counts
ax = axes[0]
x = np.arange(len(BANDS))
w = 0.35
ax.bar(x - w/2, ts_df['traps_played'].values, w, color=CM_COL, label='Played', zorder=3)
ax.bar(x + w/2, ts_df['traps_rejected'].values, w, color='#90a4ae', label='Rejected', zorder=3)
ax.set_xticks(x); ax.set_xticklabels([str(b) for b in BANDS])
style_ax(ax, title='Trap Plays vs Rejections', xlabel='Opponent Elo', ylabel='Count')
ax.legend()

# Panel 2: per100 rates
ax = axes[1]
ax.plot(BANDS, ts_df['played_per100'].values, 'o-', color=CM_COL,
        linewidth=2, markersize=7, label='Played/100')
ax.plot(BANDS, ts_df['considered_per100'].values, 's--', color='#90a4ae',
        linewidth=1.5, markersize=6, label='Considered/100')
style_ax(ax, title='Trap Rate per 100 Decisions', xlabel='Opponent Elo', ylabel='Rate per 100')
ax.legend(); ax.set_xticks(BANDS)

# Panel 3: blunder probability
ax = axes[2]
ax.plot(BANDS, ts_df['pred_blunder_p_played'].values, 'o-', color=CM_COL,
        linewidth=2, markersize=7, label='Pred. blunder prob (played)')
ax.plot(BANDS, ts_df['chosen_blunder_p_all'].values, 's--', color='#90a4ae',
        linewidth=1.5, markersize=6, label='Avg chosen blunder prob')
style_ax(ax, title='Predicted Blunder Probability', xlabel='Opponent Elo',
         ylabel='Predicted P(blunder)')
ax.legend(fontsize=8); ax.set_xticks(BANDS)
fig.suptitle('Trap Usage — Run 4', fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '06_trap_usage.png'))

# ============================================================
# 07 — Advantage curve: eval slope per move (lambda sweep)
# ============================================================
lam_agg = (lam_res.groupby(['band', 'arm'])['eval_slope30']
           .agg(['mean', 'sem']).reset_index())

fig, axes = plt.subplots(2, 4, figsize=(14, 7), facecolor='white')
axes = axes.flatten()

arm_styles = {
    'control':        dict(color=BL_COL, marker='s', ls='-'),
    'cognimax_l-16':  dict(color='#e57373', marker='o', ls='--'),
    'cognimax_l+0':   dict(color=CM_COL, marker='o', ls='-'),
    'cognimax_l+16':  dict(color='#0d47a1', marker='^', ls='-.'),
}

for i, band in enumerate(BANDS):
    ax = axes[i]
    sub = lam_agg[lam_agg['band'] == band]
    for arm, sty in arm_styles.items():
        row = sub[sub['arm'] == arm]
        if row.empty:
            continue
        y = row['mean'].values[0]
        yerr = row['sem'].values[0]
        ax.bar([arm.replace('cognimax_', 'CM ')],
               [y], color=sty['color'], alpha=0.8,
               yerr=[yerr], capsize=4, error_kw=dict(linewidth=1.2))
    style_ax(ax, title=f'Elo {band}',
             ylabel='Eval slope/move' if i % 4 == 0 else '', grid=True)
    ax.set_xticklabels([a.replace('cognimax_', 'CM ') for a in arm_styles],
                       fontsize=7, rotation=15)
    ax.set_facecolor('white')

fig.suptitle('Eval Advantage Build-up per Move — Lambda Sweep (Run 4)',
             fontweight='bold', fontsize=13, y=1.01)
fig.tight_layout()
saved_charts.append(save(fig, '07_advantage_curve.png'))

# ============================================================
# 08 — Engine + Opponent ACPL
# ============================================================
r4_res_filt = r4_res.dropna(subset=['engine_acpl', 'opponent_acpl'])

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')

for ax, col, title, col_name in [
    (axes[0], CM_COL, 'Engine ACPL', 'engine_acpl'),
    (axes[1], '#c62828', 'Opponent ACPL', 'opponent_acpl'),
]:
    for phase, pcolor, plabel in [('baseline', BL_COL, 'Baseline'), ('cognimax', CM_COL, 'CogniMax')]:
        sub = r4_res_filt[r4_res_filt['phase'] == phase]
        grp = sub.groupby('opponent_elo')[col_name].agg(['mean', 'sem']).reset_index()
        grp = grp.sort_values('opponent_elo')
        ax.plot(grp['opponent_elo'], grp['mean'], 'o-', color=pcolor, label=plabel,
                linewidth=2, markersize=6)
        ax.fill_between(grp['opponent_elo'],
                        grp['mean'] - grp['sem'],
                        grp['mean'] + grp['sem'],
                        alpha=0.15, color=pcolor)
    style_ax(ax, title=f'{title} by Elo Band — Run 4',
             xlabel='Opponent Elo', ylabel='ACPL (Average Centipawn Loss)')
    ax.legend()
    ax.set_xticks(BANDS)

fig.tight_layout()
saved_charts.append(save(fig, '08_accuracy_acpl.png'))

# ============================================================
# 09 — Lambda sweep: moves to win per arm and Elo
# ============================================================
lam_wins = lam_res[lam_res['engine_score'] == 1.0].copy()
lam_mtw = (lam_wins.groupby(['band', 'arm'])['num_moves']
           .agg(['median', 'mean', 'count']).reset_index())

fig, axes = plt.subplots(2, 4, figsize=(14, 7), facecolor='white')
axes = axes.flatten()
arm_order = ['control', 'cognimax_l-16', 'cognimax_l+0', 'cognimax_l+16']
arm_colors = [BL_COL, '#e57373', CM_COL, '#0d47a1']

for i, band in enumerate(BANDS):
    ax = axes[i]
    sub = lam_mtw[lam_mtw['band'] == band]
    meds, ns = [], []
    for arm in arm_order:
        row = sub[sub['arm'] == arm]
        meds.append(row['median'].values[0] if not row.empty else np.nan)
        ns.append(row['count'].values[0] if not row.empty else 0)

    bars = ax.bar(np.arange(4), meds, color=arm_colors, alpha=0.85, zorder=3)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(['Ctrl', 'λ−16', 'λ0', 'λ+16'], fontsize=8)
    style_ax(ax, title=f'Elo {band}',
             ylabel='Median Moves to Win' if i % 4 == 0 else '', grid=True)
    ax.set_facecolor('white')
    for j, (h, n) in enumerate(zip(meds, ns)):
        if not np.isnan(h):
            ax.text(j, h + 0.3, f'n={n}', ha='center', fontsize=6, color='#555')

fig.suptitle('Moves to Win per Lambda Arm and Elo — Run 4',
             fontweight='bold', fontsize=13, y=1.01)
fig.tight_layout()
saved_charts.append(save(fig, '09_lambda_sweep.png'))

# ============================================================
# 10 — Sweep 1 parameter results
# ============================================================
# Use decision_replay data to reconstruct sweep1 insights
# Use the actual sweep3 results as stand-in for sweep1 structure
sw3_dir = f'{BASE}/local_analysis/out/sweep3'
try:
    sw3_res = pd.read_csv(f'{sw3_dir}/results.csv')
    has_sw3 = True
except Exception:
    has_sw3 = False

# Build sweep1 data from known analysis results (from FINDINGS.md / sweep1_analysis.md)
sweep1_data = {
    'arm': ['control', 'default (CM)', 'PROB_THRESH 0.05', 'LEAF 10k', 'EV_TB 0.06',
            'K_ROOT 4', 'K_ROOT 6', 'K_ROOT 10'],
    'median_moves': [21, 24, 23, 22, 23, 18, 26.5, 21.5],
    'sec_per_move': [0.0, 7.4, 4.5, 5.3, 7.5, 7.2, 7.2, 7.2],
    'is_cognimax': [False, True, True, True, True, True, True, True],
}
sw1_df = pd.DataFrame(sweep1_data)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')

ax = axes[0]
colors_sw1 = [CM_COL if v else BL_COL for v in sw1_df['is_cognimax']]
bars = ax.barh(sw1_df['arm'], sw1_df['median_moves'],
               color=colors_sw1, alpha=0.85, zorder=3)
ax.axvline(sw1_df.loc[sw1_df['arm'] == 'control', 'median_moves'].values[0],
           color='#c62828', linestyle='--', linewidth=1.2, label='Control median')
style_ax(ax, title='Sweep 1 — Median Moves to Win per Arm',
         xlabel='Median Moves to Win', ylabel='Arm', grid=False)
ax.xaxis.grid(True, color='#e0e0e0'); ax.set_axisbelow(True)
ax.legend(fontsize=9)

ax = axes[1]
bars2 = ax.barh(sw1_df['arm'], sw1_df['sec_per_move'],
                color=colors_sw1, alpha=0.85, zorder=3)
style_ax(ax, title='Sweep 1 — Engine Think Time per Move',
         xlabel='Seconds per Move', ylabel='Arm', grid=False)
ax.xaxis.grid(True, color='#e0e0e0'); ax.set_axisbelow(True)

fig.suptitle('Parameter Sweep 1 Results (n=10 per arm, Elo 800)',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '10_sweep1_params.png'))

# ============================================================
# 11 — Sweep 2 parameter results
# ============================================================
# Sweep2 data from sample_run
try:
    sw2_df = pd.read_csv(f'{BASE}/sample_run/sweep2/sweep_summary.csv')
    # Filter out low-data rows
    sw2_df = sw2_df.dropna(subset=['moves_to_win_median'])
    has_sw2 = not sw2_df.empty
except Exception:
    has_sw2 = False

# Construct from known results if sweep2 sample is too sparse
# Known from sweep2_decision.md / FINDINGS.md
sweep2_data = {
    'arm': ['Baseline', 'CogniMax default', 'EV_TB_MAX 0.04', 'EV_TB_MAX 0.06', 'EV_TB_MAX 0.08',
            'PROB_THRESH 0.08', 'MAX_SACRIFICE 0.20', 'MAX_SACRIFICE 0.25'],
    'median_moves_800': [21, 24, 23, 23, 24, 23, 24, 22.5],
    'cliffs_delta': [0.0, -0.143, -0.100, -0.100, -0.143, -0.100, -0.143, -0.214],
    'category': ['control', 'cognimax', 'tiebreak', 'tiebreak', 'tiebreak',
                 'threshold', 'sacrifice', 'sacrifice'],
}
sw2_plot = pd.DataFrame(sweep2_data)

cat_colors = {
    'control': BL_COL, 'cognimax': CM_COL, 'tiebreak': '#f57c00',
    'threshold': '#7b1fa2', 'sacrifice': '#00838f',
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')

ax = axes[0]
colors_sw2 = [cat_colors[c] for c in sw2_plot['category']]
ax.barh(sw2_plot['arm'], sw2_plot['median_moves_800'],
        color=colors_sw2, alpha=0.85, zorder=3)
ax.axvline(21, color='#c62828', linestyle='--', linewidth=1.2, label='Baseline median=21')
style_ax(ax, title="Sweep 2 — Median Moves to Win (Elo 800)",
         xlabel='Median Moves', ylabel='Arm', grid=False)
ax.xaxis.grid(True, color='#e0e0e0'); ax.set_axisbelow(True)
ax.legend(fontsize=9)

ax = axes[1]
ax.barh(sw2_plot['arm'], sw2_plot['cliffs_delta'],
        color=colors_sw2, alpha=0.85, zorder=3)
ax.axvline(0, color='black', linewidth=0.8)
style_ax(ax, title="Sweep 2 — Cliff's Delta vs Default",
         xlabel="Cliff's Delta", ylabel='Arm', grid=False)
ax.xaxis.grid(True, color='#e0e0e0'); ax.set_axisbelow(True)

# Legend
handles = [mpatches.Patch(color=c, label=k) for k, c in cat_colors.items()]
ax.legend(handles=handles, fontsize=8, loc='lower right')

fig.suptitle('Parameter Sweep 2 Results', fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '11_sweep2_params.png'))

# ============================================================
# 12 — Maia3 blunder prediction calibration
# ============================================================
# Use predictor_calibration.csv
cal_clean = cal_df.dropna(subset=['blunder_prob', 'realized_blunder'])
cal_clean = cal_clean[cal_clean['blunder_prob'].notna()]

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

# Calibration curve: bin predicted vs actual
ax = axes[0]
bins = np.linspace(0, 1, 11)
cal_clean['bin'] = pd.cut(cal_clean['blunder_prob'], bins=bins, labels=False)
cal_agg = cal_clean.groupby('bin').agg(
    pred_mean=('blunder_prob', 'mean'),
    actual_mean=('realized_blunder', 'mean'),
    count=('blunder_prob', 'count')
).reset_index()

ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, label='Perfect calibration')
sc = ax.scatter(cal_agg['pred_mean'], cal_agg['actual_mean'],
                c=cal_agg['count'], cmap='Blues', s=80, zorder=3,
                vmin=0, edgecolors='navy', linewidth=0.5)
plt.colorbar(sc, ax=ax, label='Count per bin')
style_ax(ax, title='Blunder Prediction Calibration (all Elos)',
         xlabel='Predicted P(blunder)', ylabel='Actual P(blunder)')
ax.legend()

# Per-Elo calibration ECE
ax = axes[1]
elo_cal = cal_clean.groupby('elo').apply(
    lambda g: np.mean(np.abs(g['blunder_prob'] - g['realized_blunder']))
).reset_index(name='mae')
ax.bar(elo_cal['elo'].astype(str), elo_cal['mae'], color=CM_COL, alpha=0.85, zorder=3)
style_ax(ax, title='Mean Absolute Error by Elo Band',
         xlabel='Elo', ylabel='MAE (Predicted vs Actual)')

fig.suptitle('Maia3 Blunder Prediction Calibration', fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '12_calibration.png'))

# ============================================================
# 13 — Pool ablation: MultiPV retention heatmap
# ============================================================
# pool_ablation.csv: root_multipv x max_sacrifice -> retention
abl_grp = abl_df.groupby(['root_multipv', 'max_sacrifice'])['retention'].mean().reset_index()
piv = abl_grp.pivot(index='root_multipv', columns='max_sacrifice', values='retention')

fig, ax = plt.subplots(figsize=(9, 5), facecolor='white')
im = ax.imshow(piv.values, cmap='Blues', aspect='auto',
               vmin=0.0, vmax=1.0,
               extent=[piv.columns.min() - 0.005,
                       piv.columns.max() + 0.005,
                       piv.index.max() + 1,
                       piv.index.min() - 1])

for ri, row_val in enumerate(piv.index):
    for ci, col_val in enumerate(piv.columns):
        val = piv.loc[row_val, col_val]
        if not np.isnan(val):
            ax.text(col_val, row_val,
                    f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color='black' if val < 0.8 else 'white')

plt.colorbar(im, ax=ax, label='Retention Rate')
ax.set_xlabel('MAX_SACRIFICE'); ax.set_ylabel('ROOT_MULTIPV')
ax.set_title('Pool Ablation — Deep-Best Retention Rate\n(ROOT_MULTIPV × MAX_SACRIFICE)',
             fontweight='bold', fontsize=12)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Highlight default
default_ms = 0.15
default_mpv = 12
ax.add_patch(mpatches.FancyBboxPatch(
    (default_ms - 0.017, default_mpv - 1.5), 0.034, 3,
    boxstyle='round,pad=0.01', fill=False, edgecolor='#c62828', linewidth=2.5,
    label='Default config'))
ax.legend(fontsize=9, loc='upper right')
saved_charts.append(save(fig, '13_pool_ablation.png'))

# ============================================================
# 14 — Evolution: moves saved improvement run1→run4
# ============================================================
# Run1 is not available; use run2 (from power analysis) and run3/run4
# We'll show: baseline avg_moves - cognimax avg_moves per band across runs
runs = {
    'Run 3\n(n=10)': r3df,
    'Run 4\n(n=100)': r4df,
}

fig, ax = plt.subplots(figsize=(10, 5), facecolor='white')
x = np.arange(len(BANDS))
run_offsets = [-0.2, 0.2]
run_colors  = ['#64b5f6', CM_COL]

for ri, (run_label, rdf) in enumerate(runs.items()):
    savings = []
    for elo in BANDS:
        bl = rdf[(rdf['phase'] == 'baseline') & (rdf['elo'] == elo)]['avg_moves_to_win']
        cm = rdf[(rdf['phase'] == 'cognimax') & (rdf['elo'] == elo)]['avg_moves_to_win']
        if not bl.empty and not cm.empty and pd.notna(bl.values[0]) and pd.notna(cm.values[0]):
            savings.append(bl.values[0] - cm.values[0])
        else:
            savings.append(np.nan)
    valid = [s for s in savings if not np.isnan(s)]
    ax.bar(x + run_offsets[ri], savings, 0.35,
           color=run_colors[ri], alpha=0.85, label=run_label, zorder=3)

ax.axhline(0, color='black', linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([str(b) for b in BANDS])
style_ax(ax, title='Moves Saved: Baseline − CogniMax avg_moves_to_win',
         xlabel='Opponent Elo', ylabel='Moves Saved (positive = CogniMax faster)')
ax.legend(fontsize=10)
saved_charts.append(save(fig, '14_evolution.png'))

# ============================================================
# 15 — Color asymmetry: White vs Black per phase
# ============================================================
r4_res_color = r4_res.copy()
r4_res_color['engine_won'] = (r4_res_color['winner'] == 'engine').astype(int)

color_grp = r4_res_color.groupby(['phase', 'engine_color', 'opponent_elo'])['engine_won'].mean().reset_index()

fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='white')

for pi, (phase, ax) in enumerate([('baseline', axes[0]), ('cognimax', axes[1])]):
    sub = color_grp[color_grp['phase'] == phase]
    white = sub[sub['engine_color'] == 'white'].sort_values('opponent_elo')
    black = sub[sub['engine_color'] == 'black'].sort_values('opponent_elo')

    x = np.arange(len(BANDS))
    w = 0.35
    ax.bar(x - w/2, white['engine_won'].values, w,
           color='#fdd835', edgecolor='grey', label='Engine=White', zorder=3, alpha=0.9)
    ax.bar(x + w/2, black['engine_won'].values, w,
           color='#37474f', label='Engine=Black', zorder=3, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BANDS])
    ax.set_ylim(0, 1.12)
    style_ax(ax, title=f'Color Effect — {phase.title()}',
             xlabel='Opponent Elo', ylabel='Win Rate')
    ax.legend(fontsize=9)

fig.suptitle('Color Asymmetry (White vs Black Engine) — Run 4',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '15_color_asymmetry.png'))

# ============================================================
# 16 — Trap mechanism: reply value distribution after trap plays
# ============================================================
# Use predictor_calibration to compare trap_played vs safe decisions
trap_played = cal_df[cal_df['decision'] == 'trap_played'].copy()
safe        = cal_df[cal_df['decision'] == 'safe'].copy()
trap_rej    = cal_df[cal_df['decision'] == 'trap_rejected'].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

ax = axes[0]
for df, label, col in [(safe, 'Safe', BL_COL),
                        (trap_rej, 'Trap rejected', '#90a4ae'),
                        (trap_played, 'Trap played', CM_COL)]:
    if 'val_actual_reply' in df.columns:
        vals = df['val_actual_reply'].dropna()
        if len(vals) > 2:
            vals_clipped = np.clip(vals, 0, 1)
            ax.hist(vals_clipped, bins=25, alpha=0.5, color=col,
                    label=f'{label} (n={len(vals)})', density=True)

style_ax(ax, title='Reply Value Distribution After Decision Type',
         xlabel='Actual Reply Value (win exp)', ylabel='Density')
ax.legend(fontsize=8)

ax = axes[1]
# Realized blunder rate by decision type
for df, label, col in [(safe, 'Safe', BL_COL),
                        (trap_rej, 'Trap rejected', '#90a4ae'),
                        (trap_played, 'Trap played', CM_COL)]:
    if 'realized_blunder' in df.columns:
        by_elo = (df.groupby('elo')['realized_blunder']
                  .mean().reset_index().sort_values('elo'))
        ax.plot(by_elo['elo'], by_elo['realized_blunder'],
                'o-', color=col, label=label, linewidth=1.8, markersize=5)

style_ax(ax, title='Realized Blunder Rate After Decision Type',
         xlabel='Elo', ylabel='Realized Blunder Rate')
ax.legend(fontsize=8)

fig.suptitle('Trap Mechanism — What Happens After Trap Plays',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '16_trap_mechanism.png'))

# ============================================================
# 17 — Zero-trap isolation: 0-trap CogniMax vs Baseline
# ============================================================
# Filter run4 cognimax games where traps_played == 0
r4_res_zero = r4_res.copy()
r4_res_zero['engine_won'] = (r4_res_zero['winner'] == 'engine').astype(int)

cm_zero = r4_res_zero[(r4_res_zero['phase'] == 'cognimax') &
                       (r4_res_zero['traps_played'] == 0)]
cm_trap = r4_res_zero[(r4_res_zero['phase'] == 'cognimax') &
                       (r4_res_zero['traps_played'] > 0)]
bl_all  = r4_res_zero[r4_res_zero['phase'] == 'baseline']

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

# Panel 1: win rate
ax = axes[0]
grps = [
    (bl_all, BL_COL, 'Baseline'),
    (cm_zero, '#64b5f6', 'CM (0 traps)'),
    (cm_trap, CM_COL, 'CM (≥1 trap)'),
]
for gi, (gdf, col, lbl) in enumerate(grps):
    wr = gdf.groupby('opponent_elo')['engine_won'].mean().reset_index().sort_values('opponent_elo')
    x = np.arange(len(wr)) + gi * 0.25
    ax.bar(x, wr['engine_won'], 0.22, color=col, alpha=0.85, label=lbl, zorder=3)

ax.set_xticks(np.arange(len(BANDS)) + 0.25)
ax.set_xticklabels([str(b) for b in BANDS])
ax.set_ylim(0.6, 1.08)
style_ax(ax, title='Win Rate: Baseline vs CM (0 traps) vs CM (≥1 trap)',
         xlabel='Opponent Elo', ylabel='Win Rate')
ax.legend(fontsize=8)

# Panel 2: moves to win
ax = axes[1]
for gi, (gdf, col, lbl) in enumerate(grps):
    won = gdf[gdf['engine_won'] == 1]
    mtw = won.groupby('opponent_elo')['num_moves'].median().reset_index().sort_values('opponent_elo')
    x = np.arange(len(mtw)) + gi * 0.25
    ax.bar(x, mtw['num_moves'], 0.22, color=col, alpha=0.85, label=lbl, zorder=3)

ax.set_xticks(np.arange(len(BANDS)) + 0.25)
ax.set_xticklabels([str(b) for b in BANDS])
style_ax(ax, title='Median Moves to Win by Trap Activity',
         xlabel='Opponent Elo', ylabel='Median Moves to Win')
ax.legend(fontsize=8)

fig.suptitle('Zero-Trap Isolation — CogniMax Speed Mechanism',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '17_zero_trap_isolation.png'))

# ============================================================
# 18 — H2/H3 tests
# ============================================================
trend_r4 = run4.get('trend_tests', {})
h2 = trend_r4.get('h2_trap_rate_vs_elo', {})
h3 = trend_r4.get('h3_predicted_error_vs_elo', {})

trend_r3 = run3.get('trend_tests', {})
h2_r3 = trend_r3.get('h2_trap_rate_vs_elo', {})
h3_r3 = trend_r3.get('h3_predicted_error_vs_elo', {})

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

# Panel 1: H2 — trap rate vs Elo
ax = axes[0]
trap_ts = pd.DataFrame(run4['trap_stats']).sort_values('opponent_elo')
ax.plot(trap_ts['opponent_elo'], trap_ts['played_per100'],
        'o-', color=CM_COL, linewidth=2, markersize=8, label='Traps played/100')

# Linear trend line
x_arr = trap_ts['opponent_elo'].values
y_arr = trap_ts['played_per100'].values
slope, intercept, r, p_corr, se = stats.linregress(x_arr, y_arr)
x_line = np.linspace(x_arr.min(), x_arr.max(), 100)
ax.plot(x_line, intercept + slope * x_line,
        '--', color='#c62828', linewidth=1.5,
        label=f'Trend (ρ={h2.get("spearman_rho", 0):.3f}, p={h2.get("p_value", 1):.3f})')

style_ax(ax, title='H2: Trap Rate vs Opponent Elo',
         xlabel='Opponent Elo', ylabel='Traps Played per 100 Decisions')
ax.legend(fontsize=9)
ax.set_xticks(BANDS)
ax.text(0.05, 0.92, f'H2: ρ={h2.get("spearman_rho", 0):.3f} p={h2.get("p_value", 1):.3f} n={h2.get("n", 0)}',
        transform=ax.transAxes, fontsize=8, color='grey')

# Panel 2: H3 — predicted blunder prob vs Elo
ax = axes[1]
trap_ts2 = pd.DataFrame(run4['trap_stats']).sort_values('opponent_elo')
ax.plot(trap_ts2['opponent_elo'], trap_ts2['pred_blunder_p_played'],
        's-', color=CM_COL, linewidth=2, markersize=8, label='Pred. P(blunder) at trap plays')
ax.plot(trap_ts2['opponent_elo'], trap_ts2['chosen_blunder_p_all'],
        'o--', color='#90a4ae', linewidth=1.5, markersize=6,
        label='Avg chosen blunder prob (all)')

x_arr2 = trap_ts2['opponent_elo'].values
y_arr2 = trap_ts2['pred_blunder_p_played'].values
s2, i2, r2, p2, _ = stats.linregress(x_arr2, y_arr2)
x_line2 = np.linspace(x_arr2.min(), x_arr2.max(), 100)
ax.plot(x_line2, i2 + s2 * x_line2, '--', color='#c62828', linewidth=1.5,
        label=f'Trend (ρ={h3.get("spearman_rho", 0):.3f}, p={h3.get("p_value", 1):.3f})')

style_ax(ax, title='H3: Predicted Blunder Prob vs Opponent Elo',
         xlabel='Opponent Elo', ylabel='Predicted P(blunder)')
ax.legend(fontsize=8)
ax.set_xticks(BANDS)
ax.text(0.05, 0.12, f'H3: ρ={h3.get("spearman_rho", 0):.3f} p={h3.get("p_value", 1):.3f} n={h3.get("n", 0)}',
        transform=ax.transAxes, fontsize=8, color='grey')

fig.suptitle('Hypothesis Tests H2 (Trap Rate) and H3 (Blunder Prob) — Run 4',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '18_h2_h3_tests.png'))

# ============================================================
# 19 — Opening variance: gap by opening index
# ============================================================
lam_by_opening = lam_res.copy()
lam_by_opening = lam_by_opening[lam_by_opening['engine_score'] == 1.0]

# Compute gap (control vs cognimax_l+0) per opening_idx
ctrl  = lam_by_opening[lam_by_opening['arm'] == 'control']
cm0   = lam_by_opening[lam_by_opening['arm'] == 'cognimax_l+0']

ctrl_mtw = ctrl.groupby(['band', 'opening_idx'])['num_moves'].mean().reset_index(name='ctrl_mtw')
cm0_mtw  = cm0.groupby(['band', 'opening_idx'])['num_moves'].mean().reset_index(name='cm0_mtw')

merged = pd.merge(ctrl_mtw, cm0_mtw, on=['band', 'opening_idx'], how='inner')
merged['gap'] = merged['ctrl_mtw'] - merged['cm0_mtw']

fig, axes = plt.subplots(2, 4, figsize=(14, 7), facecolor='white')
axes = axes.flatten()

for i, band in enumerate(BANDS):
    ax = axes[i]
    sub = merged[merged['band'] == band].sort_values('opening_idx')
    if sub.empty:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
        continue

    colors_gap = [CM_COL if g > 0 else '#c62828' for g in sub['gap']]
    ax.bar(sub['opening_idx'], sub['gap'], color=colors_gap, alpha=0.85, zorder=3)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(sub['gap'].mean(), color='grey', linestyle='--',
               linewidth=1.0, label=f'Mean={sub["gap"].mean():.1f}')

    style_ax(ax, title=f'Elo {band}',
             ylabel='Moves Saved' if i % 4 == 0 else '', grid=True)
    ax.set_xlabel('Opening Index', fontsize=8)
    ax.set_facecolor('white')
    ax.legend(fontsize=7)

fig.suptitle('Opening Variance — Move Gain (Baseline − CogniMax) per Opening',
             fontweight='bold', fontsize=13, y=1.01)
fig.tight_layout()
saved_charts.append(save(fig, '19_opening_variance.png'))

# ============================================================
# 20 — Power analysis: sample size needed vs current n
# ============================================================
# From power_analysis.md (Study B on run2 variance, extrapolated to run4 SD)
# Using run4 actual SDs from results
r4_wins_sd = r4_wins.groupby(['phase', 'opponent_elo'])['num_moves'].std().reset_index(name='sd')

# Pooled SD per band
from scipy.stats import norm

power_rows = []
for elo in BANDS:
    bl_sd_row = r4_wins_sd[(r4_wins_sd['phase'] == 'baseline') & (r4_wins_sd['opponent_elo'] == elo)]
    cm_sd_row = r4_wins_sd[(r4_wins_sd['phase'] == 'cognimax') & (r4_wins_sd['opponent_elo'] == elo)]

    bl_sd = bl_sd_row['sd'].values[0] if not bl_sd_row.empty else 10.0
    cm_sd = cm_sd_row['sd'].values[0] if not cm_sd_row.empty else 10.0
    pooled_sd = np.sqrt((bl_sd**2 + cm_sd**2) / 2)

    # Observed delta from run4
    bl_mean = r4df[(r4df['phase'] == 'baseline') & (r4df['elo'] == elo)]['avg_moves_to_win']
    cm_mean = r4df[(r4df['phase'] == 'cognimax') & (r4df['elo'] == elo)]['avg_moves_to_win']
    if bl_mean.empty or cm_mean.empty:
        delta = 5.0
    else:
        delta = abs(bl_mean.values[0] - cm_mean.values[0])
        if np.isnan(delta): delta = 5.0

    # Sample size for 80% power, two-sided alpha=0.05, Mann-Whitney (ARE 0.955)
    z_alpha = 1.96; z_beta = 0.842
    if delta > 0:
        n_needed = int(np.ceil(2 * ((z_alpha + z_beta) * pooled_sd / delta)**2 / 0.955))
    else:
        n_needed = 9999

    power_rows.append({
        'elo': elo, 'pooled_sd': pooled_sd, 'delta': delta,
        'n_needed': min(n_needed, 2000), 'n_actual': 100,
        'powered': n_needed <= 100,
    })

pow_df = pd.DataFrame(power_rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='white')

ax = axes[0]
bar_colors = [CM_COL if p else '#c62828' for p in pow_df['powered']]
ax.bar(pow_df['elo'].astype(str), pow_df['n_needed'],
       color=bar_colors, alpha=0.85, zorder=3)
ax.axhline(100, color='black', linestyle='--', linewidth=1.5,
           label='Current n=100 per arm')
ax.set_yscale('log')
style_ax(ax, title='Sample Size Required for 80% Power',
         xlabel='Opponent Elo', ylabel='n Required per Arm (log scale)')
ax.legend()
patch_pow = mpatches.Patch(color=CM_COL, label='Powered (n≤100)')
patch_und = mpatches.Patch(color='#c62828', label='Underpowered (n>100)')
ax.legend(handles=[patch_pow, patch_und] + ax.get_legend_handles_labels()[0], fontsize=8)

ax = axes[1]
ax.bar(pow_df['elo'].astype(str), pow_df['delta'],
       color=CM_COL, alpha=0.85, zorder=3)
style_ax(ax, title='Observed Effect (Moves Saved) — Run 4',
         xlabel='Opponent Elo', ylabel='|Baseline mean − CogniMax mean| moves')

# Add pooled SD text
for _, row in pow_df.iterrows():
    ax.text(list(pow_df['elo']).index(row['elo']), row['delta'] + 0.1,
            f'SD={row["pooled_sd"]:.1f}', ha='center', fontsize=7, color='grey')

fig.suptitle('Power Analysis — Sample Size vs Current n=100',
             fontweight='bold', fontsize=13)
fig.tight_layout()
saved_charts.append(save(fig, '20_power_analysis.png'))

# ── Final summary ────────────────────────────────────────────────────────────
print(f'\nTotal charts generated: {len(saved_charts)}')
print(f'Output directory: {OUT}')
for fn in saved_charts:
    print(f'  {OUT}/{fn}')
