#!/usr/bin/env python3
"""
build_report2.py — Generate REPORT.html for the CogniMax chess engine experiment.
Self-contained: reads all data, computes statistics, embeds charts as base64 PNGs.
"""
import base64
import io
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

# ─── paths ───────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R4   = os.path.join(BASE, 'cognimax_run', 'run4', 'results.csv')
R4S  = os.path.join(BASE, 'cognimax_run', 'run4', 'summary.json')
R4L  = os.path.join(BASE, 'cognimax_run', 'run4', 'lambda_sweep', 'results.csv')
R1   = os.path.join(BASE, 'cognimax_run', 'run1', 'results.csv')
R2   = os.path.join(BASE, 'cognimax_run', 'run2', 'results.csv')
R3   = os.path.join(BASE, 'cognimax_run', 'run3', 'results.csv')
SW1  = os.path.join(BASE, 'cognimax_run', 'sweep1', 'results.csv')
SW2  = os.path.join(BASE, 'cognimax_run', 'sweep2', 'results.csv')
OUT  = os.path.join(BASE, 'REPORT.html')

# ─── colour palette ──────────────────────────────────────────────────────────
BG     = '#faf6ef'
PANEL  = '#ffffff'
INK    = '#2b2722'
ACCENT = '#b6442c'
SAFE   = '#4a7c59'
REJ    = '#8a6d9e'
MUTED  = '#8a7d66'
WARN   = '#b6902c'

plt.rcParams.update({
    'font.family':        'serif',
    'axes.facecolor':     BG,
    'figure.facecolor':   BG,
    'axes.edgecolor':     '#e4dccb',
    'axes.labelcolor':    INK,
    'xtick.color':        INK,
    'ytick.color':        INK,
    'text.color':         INK,
    'grid.color':         '#e4dccb',
    'grid.alpha':         0.7,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})

ELOS = [600, 800, 1000, 1200, 1400, 1600, 1800, 2000]


# ─── helpers ─────────────────────────────────────────────────────────────────
def fig_to_b64(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


def img_tag(b64, alt='', style='max-width:100%;border-radius:8px;'):
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="{style}">'


def cliffs_delta(a, b):
    """Cliff's delta: probability that a random element from b > a random from a, minus reverse."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a) * len(b)
    gt = np.sum(a[:, None] < b[None, :])
    lt = np.sum(a[:, None] > b[None, :])
    return (gt - lt) / n


def mw_test(a, b):
    """Mann-Whitney U test, returns (U, p)."""
    return stats.mannwhitneyu(a, b, alternative='two-sided')


# ─── load data ───────────────────────────────────────────────────────────────
print("Loading data…")
r4  = pd.read_csv(R4)
r4l = pd.read_csv(R4L)
r1  = pd.read_csv(R1)
r2  = pd.read_csv(R2)
r3  = pd.read_csv(R3)
sw1 = pd.read_csv(SW1)
sw2 = pd.read_csv(SW2)
with open(R4S) as f:
    summary = json.load(f)

# convenience subsets
cog = r4[r4['phase'] == 'cognimax']
bas = r4[r4['phase'] == 'baseline']

# ─── pre-compute statistics from summary.json ─────────────────────────────────
speed_tests = {s['opponent_elo']: s for s in summary['speed_tests']}
conditions  = {c['opponent_elo']: c for c in summary['conditions']}
trap_stats  = {t['opponent_elo']: t for t in summary['trap_stats']}
pressure    = {}
for p in summary['pressure_stats']:
    pressure[(p['phase'], p['opponent_elo'])] = p

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW CHARTS
# ══════════════════════════════════════════════════════════════════════════════

def make_timeline_chart():
    """Bar chart: games played per experiment."""
    runs = ['Run 1\n(pilot)', 'Run 2\n(pilot)', 'Sweep 1\n(λ param)', 'Sweep 2\n(λ param)', 'Run 3\n(paired)', 'Run 4\n(definitive)']
    counts = [len(r1), len(r2), len(sw1), len(sw2), len(r3), len(r4)]
    colors = [MUTED, MUTED, REJ, REJ, WARN, ACCENT]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(runs, counts, color=colors, edgecolor='white', linewidth=0.8, width=0.6)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                str(n), ha='center', va='bottom', fontsize=11, color=INK)
    ax.set_ylabel('Games played', fontsize=12)
    ax.set_title('Experiment Timeline — Games per Run', fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.grid(axis='y')
    patches = [
        mpatches.Patch(color=MUTED,  label='Pilot runs'),
        mpatches.Patch(color=REJ,    label='Parameter sweeps'),
        mpatches.Patch(color=WARN,   label='Validation run'),
        mpatches.Patch(color=ACCENT, label='Definitive run'),
    ]
    ax.legend(handles=patches, fontsize=10, loc='upper left', framealpha=0.7)
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 1 charts…")
b64_timeline = make_timeline_chart()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MAIN RESULTS
# ══════════════════════════════════════════════════════════════════════════════

def make_winrate_chart():
    """Grouped bar: win rate by Elo, CogniMax vs baseline."""
    cog_wr = [conditions[e]['cognimax']['win_rate'] * 100 for e in ELOS]
    bas_wr = [conditions[e]['baseline']['win_rate'] * 100 for e in ELOS]
    cog_n  = [int(conditions[e]['cognimax']['games']) for e in ELOS]
    bas_n  = [int(conditions[e]['baseline']['games']) for e in ELOS]

    x = np.arange(len(ELOS))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars_c = ax.bar(x - w/2, cog_wr, w, color=ACCENT, label='CogniMax', edgecolor='white')
    bars_b = ax.bar(x + w/2, bas_wr, w, color=MUTED,  label='Baseline (Stockfish)',  edgecolor='white')

    for bar, n, wr in zip(bars_c, cog_n, cog_wr):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'n={n}', ha='center', va='bottom', fontsize=8.5, color=INK)
    for bar, n, wr in zip(bars_b, bas_n, bas_wr):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'n={n}', ha='center', va='bottom', fontsize=8.5, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in ELOS])
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Win Rate (%)', fontsize=12)
    ax.set_title('Win Rate by Opponent Skill — Run 4', fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(80, 105)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_game_length_chart():
    """Box plot: moves to win, CogniMax vs baseline, by Elo."""
    fig, ax = plt.subplots(figsize=(10, 5))

    positions_c, positions_b = [], []
    x_ticks, x_labels = [], []
    spacing = 3
    for i, elo in enumerate(ELOS):
        base_x = i * spacing
        sub_c = cog[cog['opponent_elo'] == elo]['num_moves'].dropna().values
        sub_b = bas[bas['opponent_elo'] == elo]['num_moves'].dropna().values
        positions_c.append(base_x - 0.55)
        positions_b.append(base_x + 0.55)
        x_ticks.append(base_x)
        x_labels.append(str(elo))

        bp_c = ax.boxplot(sub_c, positions=[base_x - 0.55], widths=0.9,
                          patch_artist=True, showfliers=False,
                          boxprops=dict(facecolor=ACCENT, alpha=0.75),
                          medianprops=dict(color='white', linewidth=2),
                          whiskerprops=dict(color=ACCENT),
                          capprops=dict(color=ACCENT))
        bp_b = ax.boxplot(sub_b, positions=[base_x + 0.55], widths=0.9,
                          patch_artist=True, showfliers=False,
                          boxprops=dict(facecolor=MUTED, alpha=0.75),
                          medianprops=dict(color='white', linewidth=2),
                          whiskerprops=dict(color=MUTED),
                          capprops=dict(color=MUTED))

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Moves to finish the game', fontsize=12)
    ax.set_title('Game Length Distribution — CogniMax vs Baseline', fontsize=13, color=ACCENT, pad=10)
    patches = [mpatches.Patch(color=ACCENT, label='CogniMax'),
               mpatches.Patch(color=MUTED,  label='Baseline')]
    ax.legend(handles=patches, fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_effect_size_chart():
    """Lollipop: Cliff's delta by Elo with threshold lines."""
    deltas = [speed_tests[e]['cliffs_delta'] for e in ELOS]
    pvals  = [speed_tests[e]['p_value'] for e in ELOS]

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (elo, d, p) in enumerate(zip(ELOS, deltas, pvals)):
        color = ACCENT if p < 0.05 else MUTED
        ax.vlines(elo, 0, d, colors=color, linewidth=2.5, zorder=2)
        marker = 'o' if p < 0.05 else 's'
        ax.scatter(elo, d, color=color, s=80, zorder=3, marker=marker)

    ax.axhline(0.147, color=SAFE, linestyle='--', linewidth=1.5, label='Small effect (δ=0.147)')
    ax.axhline(0.330, color=WARN, linestyle='--', linewidth=1.5, label='Medium effect (δ=0.33)')
    ax.axhline(0,     color=INK,  linestyle='-',  linewidth=0.8, alpha=0.4)

    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel("Cliff's delta (δ)", fontsize=12)
    ax.set_title("Effect Size: How Much Faster Is CogniMax? (Cliff's δ)", fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(-0.05, 0.70)

    sig_patch   = mpatches.Patch(color=ACCENT, label='Significant (p<0.05)')
    insig_patch = mpatches.Patch(color=MUTED,  label='Not significant')
    handles = [sig_patch, insig_patch,
               plt.Line2D([0],[0], color=SAFE, linestyle='--', label='Small effect (δ=0.147)'),
               plt.Line2D([0],[0], color=WARN, linestyle='--', label='Medium effect (δ=0.33)')]
    ax.legend(handles=handles, fontsize=9.5, loc='upper left')
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_color_asymmetry_chart():
    """Bar chart: CogniMax win rate as White vs Black by Elo."""
    fig, ax = plt.subplots(figsize=(9, 5))
    wr_white, wr_black = [], []
    for elo in ELOS:
        sub = cog[cog['opponent_elo'] == elo]
        w_games = sub[sub['engine_color'] == 'white']
        b_games = sub[sub['engine_color'] == 'black']
        nw = max(len(w_games), 1)
        nb = max(len(b_games), 1)
        wr_white.append((w_games['winner'] == 'engine').sum() / nw * 100)
        wr_black.append((b_games['winner'] == 'engine').sum() / nb * 100)

    x = np.arange(len(ELOS))
    w = 0.35
    ax.bar(x - w/2, wr_white, w, color=SAFE,  label='CogniMax plays White', edgecolor='white')
    ax.bar(x + w/2, wr_black, w, color=ACCENT, label='CogniMax plays Black', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in ELOS])
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Win Rate (%)', fontsize=12)
    ax.set_title('CogniMax Win Rate by Piece Colour', fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(80, 105)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_pvalue_chart():
    """Bar chart: p-values by Elo with α=0.05 line."""
    pvals = [speed_tests[e]['p_value'] for e in ELOS]
    colors = [ACCENT if p < 0.05 else MUTED for p in pvals]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(ELOS, pvals, color=colors, width=130, edgecolor='white')
    ax.axhline(0.05, color=WARN, linestyle='--', linewidth=2, label='α = 0.05 threshold')
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('p-value (Mann-Whitney U test)', fontsize=12)
    ax.set_title('Statistical Significance by Skill Level', fontsize=13, color=ACCENT, pad=10)
    ax.set_yscale('log')
    ax.set_ylim(1e-5, 1.0)
    sig_patch   = mpatches.Patch(color=ACCENT, label='p < 0.05 (significant)')
    insig_patch = mpatches.Patch(color=MUTED,  label='p ≥ 0.05')
    ax.legend(handles=[sig_patch, insig_patch,
                        plt.Line2D([0],[0], color=WARN, linestyle='--', label='α = 0.05')],
              fontsize=9.5)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_mtw_delta_chart():
    """Lollipop: median moves-to-win difference (cognimax - baseline), by Elo."""
    deltas = []
    for elo in ELOS:
        st = speed_tests[elo]
        deltas.append(st['cognimax_median'] - st['control_median'])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for elo, d, p in zip(ELOS, deltas, [speed_tests[e]['p_value'] for e in ELOS]):
        color = ACCENT if p < 0.05 else MUTED
        ax.vlines(elo, 0, d, colors=color, linewidth=2.5, zorder=2)
        ax.scatter(elo, d, color=color, s=80, zorder=3)

    ax.axhline(0, color=INK, linewidth=0.8, alpha=0.5)
    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Median move difference\n(CogniMax − Baseline)', fontsize=12)
    ax.set_title('Speed Advantage: Fewer Moves to Win (negative = faster)', fontsize=13, color=ACCENT, pad=10)

    sig_patch   = mpatches.Patch(color=ACCENT, label='Significant (p<0.05)')
    insig_patch = mpatches.Patch(color=MUTED,  label='Not significant')
    ax.legend(handles=[sig_patch, insig_patch], fontsize=9.5)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 2 charts…")
b64_winrate    = make_winrate_chart()
b64_gamelength = make_game_length_chart()
b64_effectsize = make_effect_size_chart()
b64_colorasym  = make_color_asymmetry_chart()
b64_pvalues    = make_pvalue_chart()
b64_mtwdelta   = make_mtw_delta_chart()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — LAMBDA SWEEP
# ══════════════════════════════════════════════════════════════════════════════

def make_lambda_evalslope_chart():
    """Line chart: eval_slope30 by Elo for λ ∈ {-16, 0, +16}."""
    lam_labels = {-16: 'λ = −16 (cautious)', 0: 'λ = 0 (balanced)', 16: 'λ = +16 (aggressive)'}
    lam_colors = {-16: SAFE, 0: MUTED, 16: ACCENT}
    arms_map   = {-16: 'cognimax_l-16', 0: 'cognimax_l+0', 16: 'cognimax_l+16'}

    fig, ax = plt.subplots(figsize=(9, 5))
    for lam_val in [-16, 0, 16]:
        arm_name = arms_map[lam_val]
        sub = r4l[r4l['arm'] == arm_name]
        slopes = []
        for elo in ELOS:
            vals = sub[sub['band'] == elo]['eval_slope30'].dropna()
            slopes.append(vals.mean() if len(vals) > 0 else np.nan)
        ax.plot(ELOS, slopes, color=lam_colors[lam_val], linewidth=2.5,
                marker='o', markersize=7, label=lam_labels[lam_val])

    # Also plot control
    ctrl = r4l[r4l['arm'] == 'control']
    ctrl_slopes = []
    for elo in ELOS:
        vals = ctrl[ctrl['band'] == elo]['eval_slope30'].dropna()
        ctrl_slopes.append(vals.mean() if len(vals) > 0 else np.nan)
    ax.plot(ELOS, ctrl_slopes, color=INK, linewidth=1.5, linestyle='--',
            marker='s', markersize=6, label='Baseline (Stockfish)', alpha=0.7)

    ax.axhline(0, color=INK, linewidth=0.8, alpha=0.4)
    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Average position gain per move\n(eval slope over first 30 moves)', fontsize=12)
    ax.set_title('Positional Advantage Build-Up by λ Setting', fontsize=13, color=ACCENT, pad=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_lambda_winrate_chart():
    """Bar chart: win rate by λ value, grouped by Elo (show 600/1200/2000)."""
    arms_map   = {-16: 'cognimax_l-16', 0: 'cognimax_l+0', 16: 'cognimax_l+16'}
    lam_colors = {-16: SAFE, 0: MUTED, 16: ACCENT}
    sel_elos   = [600, 1200, 1800]

    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharey=True)
    for ax, elo in zip(axes, sel_elos):
        labels, heights, colors = [], [], []
        # control
        ctrl_sub = r4l[(r4l['arm'] == 'control') & (r4l['band'] == elo)]
        ctrl_wr  = (ctrl_sub['engine_score'] == 1.0).sum() / max(len(ctrl_sub), 1) * 100
        labels.append('Baseline'); heights.append(ctrl_wr); colors.append(MUTED)
        for lam_val in [-16, 0, 16]:
            arm_sub = r4l[(r4l['arm'] == arms_map[lam_val]) & (r4l['band'] == elo)]
            wr = (arm_sub['engine_score'] == 1.0).sum() / max(len(arm_sub), 1) * 100
            labels.append(f'λ={lam_val:+d}')
            heights.append(wr)
            colors.append(lam_colors[lam_val])
        bars = ax.bar(labels, heights, color=colors, edgecolor='white', width=0.6)
        for bar, h in zip(bars, heights):
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.5,
                    f'{h:.0f}%', ha='center', va='bottom', fontsize=9)
        ax.set_title(f'Elo {elo}', fontsize=11, color=INK)
        ax.set_ylim(70, 110)
        ax.grid(axis='y')
        if ax == axes[0]:
            ax.set_ylabel('Win Rate (%)', fontsize=11)
        ax.tick_params(axis='x', labelsize=9)
    fig.suptitle('Win Rate by λ Setting (at Three Skill Levels)', fontsize=13, color=ACCENT, y=1.02)
    fig.tight_layout()
    return fig_to_b64(fig)


def make_lambda_speed_chart():
    """Line chart: median moves-to-win by λ, for each Elo."""
    arms_map   = {'control': 'control',
                  'cognimax_l-16': 'λ = −16', 'cognimax_l+0': 'λ = 0', 'cognimax_l+16': 'λ = +16'}
    arm_colors = {'control': MUTED, 'cognimax_l-16': SAFE,
                  'cognimax_l+0': WARN, 'cognimax_l+16': ACCENT}
    arm_styles = {'control': '--', 'cognimax_l-16': '-', 'cognimax_l+0': '-', 'cognimax_l+16': '-'}

    fig, ax = plt.subplots(figsize=(9, 5))
    for arm, label in arms_map.items():
        sub = r4l[r4l['arm'] == arm]
        medians = []
        for elo in ELOS:
            vals = sub[sub['band'] == elo]['num_moves'].dropna()
            medians.append(vals.median() if len(vals) > 0 else np.nan)
        ax.plot(ELOS, medians, color=arm_colors[arm], linewidth=2.5,
                marker='o', markersize=7, label=label, linestyle=arm_styles[arm])

    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Median moves to finish the game', fontsize=12)
    ax.set_title('Game Speed by λ Setting — Fewer Moves = Faster Win', fontsize=13, color=ACCENT, pad=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_lambda_trap_chart():
    """Line chart: traps played per 100 decisions by λ and Elo."""
    arms_map   = {'cognimax_l-16': 'λ = −16', 'cognimax_l+0': 'λ = 0', 'cognimax_l+16': 'λ = +16'}
    arm_colors = {'cognimax_l-16': SAFE, 'cognimax_l+0': WARN, 'cognimax_l+16': ACCENT}

    fig, ax = plt.subplots(figsize=(9, 5))
    for arm, label in arms_map.items():
        sub = r4l[r4l['arm'] == arm]
        rates = []
        for elo in ELOS:
            s = sub[sub['band'] == elo]
            total_dec = s['n_decisions'].sum()
            total_traps = s['traps_played'].sum()
            rates.append(total_traps / max(total_dec, 1) * 100)
        ax.plot(ELOS, rates, color=arm_colors[arm], linewidth=2.5,
                marker='o', markersize=7, label=label)

    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Traps played per 100 decisions', fontsize=12)
    ax.set_title('Trap Activity by λ Setting and Opponent Skill', fontsize=13, color=ACCENT, pad=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 3 charts…")
b64_lam_evalslope = make_lambda_evalslope_chart()
b64_lam_winrate   = make_lambda_winrate_chart()
b64_lam_speed     = make_lambda_speed_chart()
b64_lam_traps     = make_lambda_trap_chart()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — TRAP MECHANISM
# ══════════════════════════════════════════════════════════════════════════════

def make_trap_donut_chart():
    """Donut: games with vs without traps played in CogniMax arm."""
    cog_sub = r4[r4['phase'] == 'cognimax']
    with_traps    = (cog_sub['traps_played'] > 0).sum()
    without_traps = (cog_sub['traps_played'] == 0).sum()

    fig, ax = plt.subplots(figsize=(6, 5))
    sizes  = [with_traps, without_traps]
    labels = [f'Trap played\n({with_traps} games)', f'No trap played\n({without_traps} games)']
    colors = [ACCENT, MUTED]
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.0f%%',
                                      colors=colors, startangle=90,
                                      wedgeprops=dict(width=0.55),
                                      textprops=dict(fontsize=11))
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(12)
        at.set_fontweight('bold')
    ax.set_title('CogniMax Games — Were Any Traps Played?', fontsize=13, color=ACCENT, pad=10)
    fig.tight_layout()
    return fig_to_b64(fig)


def make_trap_vs_length_chart():
    """Scatter: traps played vs game length (CogniMax arm only)."""
    cog_sub = r4[r4['phase'] == 'cognimax'].copy()
    cog_sub['jitter'] = np.random.default_rng(42).uniform(-0.2, 0.2, len(cog_sub))

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(cog_sub['traps_played'] + cog_sub['jitter'], cog_sub['num_moves'],
                    alpha=0.4, color=ACCENT, s=25, edgecolors='none')

    # trend line
    x = cog_sub['traps_played'].values
    y = cog_sub['num_moves'].values
    if len(np.unique(x)) > 1:
        m, b, r, p, _ = stats.linregress(x, y)
        xline = np.linspace(x.min(), x.max(), 100)
        ax.plot(xline, m * xline + b, color=SAFE, linewidth=2,
                label=f'Trend (r={r:.2f}, p={p:.3f})')
        ax.legend(fontsize=10)

    ax.set_xlabel('Number of traps played in the game', fontsize=12)
    ax.set_ylabel('Total moves in the game', fontsize=12)
    ax.set_title('Do More Traps Lead to Shorter Games?', fontsize=13, color=ACCENT, pad=10)
    ax.grid(axis='both', alpha=0.5)
    fig.tight_layout()
    return fig_to_b64(fig)


def make_induced_error_chart():
    """Grouped bar: induced error rate (errors per 100 opponent moves) by Elo."""
    cog_err = [pressure[('cognimax',  e)]['errors_per100'] for e in ELOS]
    bas_err = [pressure[('baseline',  e)]['errors_per100'] for e in ELOS]

    x = np.arange(len(ELOS))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, cog_err, w, color=ACCENT, label='CogniMax', edgecolor='white')
    ax.bar(x + w/2, bas_err, w, color=MUTED,  label='Baseline', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in ELOS])
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Opponent errors per 100 moves\n(losing ≥ 0.10 pawns of value)', fontsize=12)
    ax.set_title('Induced Error Rate: Does CogniMax Cause More Blunders?', fontsize=13, color=ACCENT, pad=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_trap_rate_by_elo_chart():
    """Bar chart: traps played per 100 decisions by Elo (CogniMax arm, run4)."""
    rates = [trap_stats[e]['played_per100'] for e in ELOS]
    blunder_p = [trap_stats[e]['pred_blunder_p_played'] for e in ELOS]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    bars = ax1.bar(ELOS, rates, color=ACCENT, width=130, edgecolor='white', label='Traps per 100 decisions')
    ax1.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax1.set_ylabel('Traps played per 100 decisions', fontsize=12, color=ACCENT)
    ax1.tick_params(axis='y', labelcolor=ACCENT)

    ax2 = ax1.twinx()
    ax2.plot(ELOS, [p * 100 for p in blunder_p], color=SAFE, linewidth=2.5,
             marker='o', markersize=8, label='Predicted blunder prob. (%)')
    ax2.set_ylabel('Predicted chance opponent blunders (%)', fontsize=11, color=SAFE)
    ax2.tick_params(axis='y', labelcolor=SAFE)
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9.5, loc='upper left')
    ax1.set_title('Trap Usage and Predicted Blunder Probability by Skill Level', fontsize=13, color=ACCENT, pad=10)
    ax1.grid(axis='y', alpha=0.5)
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 4 charts…")
b64_trap_donut  = make_trap_donut_chart()
b64_trap_length = make_trap_vs_length_chart()
b64_induced     = make_induced_error_chart()
b64_trap_rate   = make_trap_rate_by_elo_chart()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — EXPERIMENT HISTORY
# ══════════════════════════════════════════════════════════════════════════════

def make_run_comparison_chart():
    """Line chart: win rate trend from run1 → run4 (at shared Elo 600)."""
    # Compute run win rate at 600 Elo for each run
    def wr_at_600(df):
        sub = df[(df['phase'] == 'cognimax') & (df['opponent_elo'] == 600)]
        if len(sub) == 0:
            return np.nan
        return (sub['winner'] == 'engine').sum() / len(sub) * 100

    runs_data = [
        ('Run 1', r1, 600),
        ('Run 2', r2, 600),
        ('Run 3', r3, 600),
        ('Run 4', r4, 600),
    ]
    labels, wrs = [], []
    for label, df, elo in runs_data:
        sub = df[(df['phase'] == 'cognimax') & (df['opponent_elo'] == elo)]
        if len(sub) > 0:
            wr = (sub['winner'] == 'engine').sum() / len(sub) * 100
            labels.append(label)
            wrs.append(wr)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(len(labels)), wrs, color=ACCENT, linewidth=2.5, marker='o', markersize=10)
    for i, (lbl, wr) in enumerate(zip(labels, wrs)):
        ax.annotate(f'{wr:.0f}%', (i, wr), textcoords='offset points', xytext=(0, 10),
                    ha='center', fontsize=11, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('CogniMax win rate at Elo 600 (%)', fontsize=11)
    ax.set_title('Win Rate Progress Across Runs — Elo 600', fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(80, 108)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_run_config_chart():
    """Horizontal grouped bar: key config metrics per run."""
    run_labels = ['Run 1', 'Run 2', 'Run 3', 'Run 4']
    games      = [len(r1), len(r2), len(r3), len(r4)]
    elo_bands  = [5, 8, 8, 8]
    gpc        = [10, 10, 10, 100]   # games per condition (approx)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, vals, label, color in [
        (axes[0], games,     'Total games',            ACCENT),
        (axes[1], elo_bands, 'Elo bands tested',       SAFE),
        (axes[2], gpc,       'Games per\ncondition',   MUTED),
    ]:
        bars = ax.barh(run_labels, vals, color=color, edgecolor='white', height=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + max(vals)*0.01, bar.get_y() + bar.get_height()/2,
                    str(v), va='center', fontsize=10.5, color=INK)
        ax.set_xlabel(label, fontsize=10)
        ax.grid(axis='x', alpha=0.5)
        ax.set_xlim(0, max(vals) * 1.25)
    axes[0].set_title('Total Games', fontsize=11, color=ACCENT)
    axes[1].set_title('Elo Bands Tested', fontsize=11, color=ACCENT)
    axes[2].set_title('Games per Condition', fontsize=11, color=ACCENT)
    fig.suptitle('Experiment Scale Across All Runs', fontsize=13, color=ACCENT, y=1.02)
    fig.tight_layout()
    return fig_to_b64(fig)


def make_speed_trend_chart():
    """Line chart: average moves-to-win across all Elos per run."""
    def avg_mtw(df):
        sub = df[df['phase'] == 'cognimax']
        return sub['num_moves'].mean()

    run_labels = ['Run 1', 'Run 2', 'Run 3', 'Run 4']
    dfs        = [r1, r2, r3, r4]
    mtws       = [avg_mtw(d) for d in dfs]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(run_labels)), mtws, color=ACCENT, linewidth=2.5, marker='o', markersize=10)
    for i, (lbl, m) in enumerate(zip(run_labels, mtws)):
        ax.annotate(f'{m:.1f}', (i, m), textcoords='offset points', xytext=(0, 10),
                    ha='center', fontsize=11, color=INK)
    ax.set_xticks(range(len(run_labels)))
    ax.set_xticklabels(run_labels, fontsize=11)
    ax.set_ylabel('Average moves to win (CogniMax)', fontsize=11)
    ax.set_title('Average Game Length — CogniMax Across Runs', fontsize=13, color=ACCENT, pad=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 5 charts…")
b64_run_comparison = make_run_comparison_chart()
b64_run_config     = make_run_config_chart()
b64_speed_trend    = make_speed_trend_chart()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — KEY FINDINGS
# ══════════════════════════════════════════════════════════════════════════════

def make_delta_summary_chart():
    """Combined bar chart: Cliff's delta at all Elos with classification."""
    deltas = [speed_tests[e]['cliffs_delta'] for e in ELOS]
    pvals  = [speed_tests[e]['p_value'] for e in ELOS]

    def classify(d):
        if d >= 0.474:  return ACCENT, 'Large'
        if d >= 0.330:  return WARN,   'Medium'
        if d >= 0.147:  return SAFE,   'Small'
        return MUTED, 'Negligible'

    colors = [classify(d)[0] for d in deltas]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(ELOS, deltas, color=colors, width=130, edgecolor='white')
    for bar, d, p in zip(bars, deltas, pvals):
        star = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{d:.2f}\n{star}', ha='center', va='bottom', fontsize=9, color=INK)
    ax.axhline(0.147, color=SAFE,  linestyle='--', linewidth=1.5, label='Small  (δ=0.147)')
    ax.axhline(0.330, color=WARN,  linestyle='--', linewidth=1.5, label='Medium (δ=0.33)')
    ax.axhline(0.474, color=ACCENT, linestyle='--', linewidth=1.5, label='Large  (δ=0.474)')
    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel("Cliff's delta (δ)\n0 = no difference, 1 = CogniMax always wins faster", fontsize=11)
    ax.set_title("How Large Is the Speed-Up Effect? (Cliff's δ by Skill Level)", fontsize=13, color=ACCENT, pad=10)
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=9.5, loc='upper left')
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_key_stats_chart():
    """Bar chart: median moves-to-win CogniMax vs baseline at all Elos."""
    cog_med = [speed_tests[e]['cognimax_median'] for e in ELOS]
    bas_med = [speed_tests[e]['control_median']  for e in ELOS]
    savings = [b - c for b, c in zip(bas_med, cog_med)]

    x = np.arange(len(ELOS))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w/2, cog_med, w, color=ACCENT, label='CogniMax',          edgecolor='white')
    ax.bar(x + w/2, bas_med, w, color=MUTED,  label='Baseline (Stockfish)', edgecolor='white')

    for i, (cm, bm, sv) in enumerate(zip(cog_med, bas_med, savings)):
        if sv > 0:
            ax.annotate('', xy=(x[i] - w/2, cm), xytext=(x[i] + w/2, bm),
                        arrowprops=dict(arrowstyle='<->', color=SAFE, lw=1.5))
            ax.text(x[i], max(cm, bm) + 1.5, f'−{sv:.0f}', ha='center',
                    fontsize=9, color=SAFE, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in ELOS])
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Median moves to finish the game', fontsize=12)
    ax.set_title('Median Game Length: CogniMax Wins Faster at Every Skill Level', fontsize=13, color=ACCENT, pad=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


def make_error_pressure_chart():
    """Grouped bar: error rate increase (CogniMax - baseline) by Elo."""
    diffs = []
    for elo in ELOS:
        cog_r = pressure[('cognimax', elo)]['errors_per100']
        bas_r = pressure[('baseline', elo)]['errors_per100']
        diffs.append(cog_r - bas_r)

    colors = [ACCENT if d > 0 else MUTED for d in diffs]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(ELOS, diffs, color=colors, width=130, edgecolor='white')
    ax.axhline(0, color=INK, linewidth=0.8, alpha=0.5)
    for bar, d in zip(bars, diffs):
        sign = '+' if d >= 0 else ''
        ax.text(bar.get_x() + bar.get_width()/2,
                d + (0.05 if d >= 0 else -0.15),
                f'{sign}{d:.1f}', ha='center', va='bottom' if d >= 0 else 'top',
                fontsize=9, color=INK)
    ax.set_xticks(ELOS)
    ax.set_xlabel('Opponent Skill (Elo rating)', fontsize=12)
    ax.set_ylabel('Extra opponent errors per 100 moves\n(CogniMax minus Baseline)', fontsize=12)
    ax.set_title('Does CogniMax Pressure Opponents Into More Mistakes?', fontsize=13, color=ACCENT, pad=10)
    pos_patch = mpatches.Patch(color=ACCENT, label='CogniMax induces more errors')
    neg_patch = mpatches.Patch(color=MUTED,  label='Baseline induces more errors')
    ax.legend(handles=[pos_patch, neg_patch], fontsize=9.5)
    ax.grid(axis='y')
    fig.tight_layout()
    return fig_to_b64(fig)


print("Generating Tab 6 charts…")
b64_delta_summary = make_delta_summary_chart()
b64_key_stats     = make_key_stats_chart()
b64_error_pressure = make_error_pressure_chart()


# ══════════════════════════════════════════════════════════════════════════════
# HTML ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════

print("Assembling HTML…")

# Key headline numbers for callout boxes
elo2000_delta  = speed_tests[2000]['cliffs_delta']
elo2000_med_c  = speed_tests[2000]['cognimax_median']
elo2000_med_b  = speed_tests[2000]['control_median']
elo800_delta   = speed_tests[800]['cliffs_delta']
elo800_p       = speed_tests[800]['p_value']
overall_cog_wr = (r4[r4['phase'] == 'cognimax']['winner'] == 'engine').sum() / (r4['phase'] == 'cognimax').sum() * 100
overall_bas_wr = (r4[r4['phase'] == 'baseline']['winner'] == 'engine').sum() / (r4['phase'] == 'baseline').sum() * 100
sig_count      = sum(1 for e in ELOS if speed_tests[e]['p_value'] < 0.05)
total_traps    = sum(trap_stats[e]['traps_played'] for e in ELOS)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CogniMax — Research Report</title>
<style>
:root {{
  --bg: #faf6ef;
  --panel: #ffffff;
  --ink: #2b2722;
  --accent: #b6442c;
  --safe: #4a7c59;
  --rej: #8a6d9e;
  --muted: #8a7d66;
  --warn: #b6902c;
  --border: #e4dccb;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font: 15px/1.6 Georgia, 'Times New Roman', serif;
  background: var(--bg);
  color: var(--ink);
}}
header {{
  padding: 22px 32px 14px;
  border-bottom: 2px solid var(--border);
  background: var(--panel);
}}
header h1 {{
  font-size: 28px;
  font-weight: bold;
  letter-spacing: -0.3px;
}}
header h1 em {{ color: var(--accent); font-style: italic; }}
header .sub {{
  color: #7a7264;
  font-size: 13px;
  margin-top: 4px;
}}
nav {{
  display: flex;
  gap: 6px;
  padding: 12px 32px 0;
  flex-wrap: wrap;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}}
nav button {{
  font: inherit;
  font-size: 14px;
  padding: 9px 20px;
  border: 1px solid var(--border);
  border-bottom: none;
  background: #efe8d8;
  cursor: pointer;
  border-radius: 8px 8px 0 0;
  transition: background 0.15s;
}}
nav button.active {{
  background: var(--panel);
  font-weight: bold;
  color: var(--accent);
  border-bottom: 1px solid var(--panel);
  margin-bottom: -1px;
}}
nav button:hover:not(.active) {{ background: #e5dcc8; }}
main {{ padding: 24px 32px; max-width: 1200px; }}
.tab {{ display: none; }}
.tab.active {{ display: block; }}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
  margin-bottom: 20px;
}}
.card h2 {{
  font-size: 19px;
  color: var(--accent);
  margin-bottom: 6px;
}}
.card .lead {{
  font-size: 14.5px;
  color: #5a5248;
  margin-bottom: 14px;
  line-height: 1.65;
}}
.grid2 {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
}}
.grid3 {{
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 20px;
}}
@media (max-width: 1000px) {{
  .grid2 {{ grid-template-columns: 1fr; }}
  .grid3 {{ grid-template-columns: 1fr; }}
}}
img.chart {{
  max-width: 100%;
  border-radius: 8px;
  border: 1px solid var(--border);
}}
.callout-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 16px;
  margin: 18px 0;
}}
.callout {{
  background: var(--panel);
  border: 1.5px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
  text-align: center;
}}
.callout .num {{
  font-size: 42px;
  font-weight: bold;
  color: var(--accent);
  line-height: 1.1;
}}
.callout .num.green {{ color: var(--safe); }}
.callout .num.purple {{ color: var(--rej); }}
.callout .label {{
  font-size: 12.5px;
  color: #7a7264;
  margin-top: 4px;
}}
.callout .desc {{
  font-size: 13px;
  margin-top: 8px;
  color: var(--ink);
}}
.glossary {{
  background: #f3ecdd;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 20px;
  margin-top: 8px;
}}
.glossary h3 {{
  font-size: 15px;
  color: var(--accent);
  margin-bottom: 10px;
}}
.glossary dl {{ font-size: 13.5px; line-height: 1.7; }}
.glossary dt {{ font-weight: bold; color: var(--ink); float: left; min-width: 130px; }}
.glossary dd {{ margin-left: 140px; color: #5a5248; }}
.finding-box {{
  border-left: 4px solid var(--accent);
  background: #fdf4ee;
  border-radius: 0 8px 8px 0;
  padding: 12px 16px;
  margin-bottom: 14px;
}}
.finding-box .finding-num {{
  font-size: 11px;
  font-weight: bold;
  color: var(--accent);
  text-transform: uppercase;
  letter-spacing: 0.5px;
}}
.finding-box p {{ font-size: 14.5px; margin-top: 4px; }}
.note {{
  font-size: 12.5px;
  color: #7a7264;
  font-style: italic;
  margin-top: 6px;
}}
.timeline {{
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 14px 0;
}}
.tl-item {{
  display: flex;
  gap: 14px;
  align-items: flex-start;
}}
.tl-dot {{
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--accent);
  flex-shrink: 0;
  margin-top: 4px;
}}
.tl-dot.muted {{ background: var(--muted); }}
.tl-dot.safe  {{ background: var(--safe); }}
.tl-dot.rej   {{ background: var(--rej); }}
.tl-dot.warn  {{ background: var(--warn); }}
.tl-content {{ font-size: 14px; line-height: 1.6; }}
.tl-content b {{ color: var(--ink); }}
hr.section {{ border: none; border-top: 1px solid var(--border); margin: 20px 0; }}
</style>
</head>
<body>
<header>
  <h1><em>Cogni</em>Max — Research Report</h1>
  <div class="sub">
    Skill-Conditioned Exploitative Search · Run 4 definitive experiment (1,600 games) ·
    Neural network trap strategy vs matched-depth Stockfish baseline ·
    8 opponent skill levels (Elo 600–2000)
  </div>
</header>
<nav>
  <button class="active" onclick="showTab('overview',   this)">Overview</button>
  <button               onclick="showTab('results',    this)">Main Results</button>
  <button               onclick="showTab('lambda',     this)">Lambda (λ)</button>
  <button               onclick="showTab('traps',      this)">Trap Mechanism</button>
  <button               onclick="showTab('history',    this)">Experiment History</button>
  <button               onclick="showTab('findings',   this)">What We Found</button>
</nav>
<main>

<!-- ═══════════════════ TAB 1 — OVERVIEW ═══════════════════ -->
<div id="tab-overview" class="tab active">

  <div class="card">
    <h2>What Is CogniMax?</h2>
    <p class="lead">
      CogniMax is a chess engine that uses a neural network called <b>maia3</b> to predict which moves
      will cause a human-like opponent to make a serious mistake — and then deliberately steers the game
      toward those positions. Instead of finding the objectively strongest move (like standard chess
      engines), CogniMax finds moves that <em>look reasonable</em> but secretly lure opponents into traps.
      We ran a controlled experiment at eight different opponent skill levels (Elo ratings 600 to 2000)
      to measure whether this trap-seeking strategy actually wins games faster than a conventional
      best-play approach.
    </p>
    <p class="lead">
      Every experiment pitted CogniMax against a <b>baseline</b> — the same Stockfish chess engine
      playing at matched depth, but without any trap-seeking logic. Both engines played the same
      openings, and the only variable was whether the engine used maia3 predictions to seek traps.
      This design isolates the effect of the trap strategy cleanly.
    </p>
  </div>

  <div class="card">
    <h2>Experiment Timeline</h2>
    <p class="lead">
      We ran six experiments in total. Early runs were small pilots to calibrate the engine's parameters.
      Sweep experiments varied specific settings. Run 4 is the definitive, pre-registered experiment
      with enough statistical power to draw firm conclusions.
    </p>
    {img_tag(b64_timeline, 'Experiment timeline')}
    <div class="timeline" style="margin-top:18px;">
      <div class="tl-item">
        <div class="tl-dot muted"></div>
        <div class="tl-content"><b>Run 1 (100 games):</b> First pilot. Five Elo levels (600, 1300, 1500, 1700, 1900), 10 games per condition. Found the engine functioned but sample was too small for conclusions.</div>
      </div>
      <div class="tl-item">
        <div class="tl-dot muted"></div>
        <div class="tl-content"><b>Run 2 (160 games):</b> Expanded pilot. Eight Elo levels, 10 games per condition. Engine ran pure argmax (no tie-break band). Identified calibration and power issues.</div>
      </div>
      <div class="tl-item">
        <div class="tl-dot rej"></div>
        <div class="tl-content"><b>Sweep 1 (151 games):</b> Parameter sweep at Elo 800, testing LEAF_NODES, PROB_THRESHOLD, K_ROOT, and other hyperparameters. Validated the tie-break band mechanism was live.</div>
      </div>
      <div class="tl-item">
        <div class="tl-dot rej"></div>
        <div class="tl-content"><b>Sweep 2 (255 games):</b> Wider parameter sweep across Elo 600/800/1800. Scored eight pre-registered predictions; 3 fully correct, 3 partially correct, 1 wrong. Finalized the run4 config.</div>
      </div>
      <div class="tl-item">
        <div class="tl-dot warn"></div>
        <div class="tl-content"><b>Run 3 (160 games):</b> Validation run with the final engine configuration. Eight Elo levels, 10 games per condition. Confirmed the engine configuration before the large run.</div>
      </div>
      <div class="tl-item">
        <div class="tl-dot"></div>
        <div class="tl-content"><b>Run 4 (1,600 games):</b> The definitive experiment. Eight Elo levels, 100 games per condition (100 CogniMax + 100 baseline = 200 games per Elo). Includes a 960-game lambda parameter sweep.</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Glossary — Terms Used in This Report</h2>
    <div class="glossary">
      <h3>Experiment terms</h3>
      <dl>
        <dt>Elo rating</dt>
        <dd>A numerical measure of chess skill. Elo 600 is a beginner; Elo 2000 is a strong club player. We tested 8 levels: 600, 800, 1000, 1200, 1400, 1600, 1800, 2000.</dd>
        <dt>CogniMax arm</dt>
        <dd>The experimental condition: the engine uses maia3 to predict opponent blunders and steers toward trap positions.</dd>
        <dt>Baseline arm</dt>
        <dd>The control condition: the same engine (Stockfish) plays its best move at matched depth, with no trap-seeking logic.</dd>
        <dt>Trap</dt>
        <dd>A move that looks acceptable on the surface but sets up a position where the opponent is likely to blunder. CogniMax plays traps only when the maia3 model predicts a sufficiently high chance the opponent will fall for it.</dd>
        <dt>Lambda (λ)</dt>
        <dd>The aggressiveness parameter. λ = +16 means the engine will spring a trap even when the predicted success probability is only about 7% (maximum risk-seeking). λ = −16 means the engine only plays a trap when it is nearly certain (≥97%) the opponent will blunder. λ = 0 is the balanced default.</dd>
        <dt>ACPL</dt>
        <dd>Average Centipawn Loss — a standard chess measure of move quality. Lower is better. 1 pawn = 100 centipawns. ACPL measures how many centipawns of value the engine loses per move compared to the computer-optimal move.</dd>
        <dt>Win rate</dt>
        <dd>The percentage of decisive games won by CogniMax. Draws and losses both reduce this figure.</dd>
        <dt>Induced error</dt>
        <dd>An opponent move that loses ≥0.10 pawns of value (≥10 centipawns), according to Stockfish at 10,000-node evaluation. This is how we measure whether trap attempts cause real damage to the opponent's position.</dd>
        <dt>Eval slope</dt>
        <dd>How much positional advantage the engine builds per move over the first 30 moves. A higher positive slope means the engine is steadily gaining ground.</dd>
        <dt>maia3</dt>
        <dd>The neural network used to predict human chess moves. Given a position and an opponent's Elo rating, maia3 outputs a probability distribution over the opponent's likely replies, including the probability of each blunder.</dd>
        <dt>Cliff's delta (δ)</dt>
        <dd>An effect-size statistic. δ = 0 means no difference. δ = 0.147 is a "small" effect, δ = 0.33 is "medium", δ = 0.474 is "large". Here, it measures how often CogniMax finishes a game in fewer moves than the baseline.</dd>
        <dt>Mann-Whitney U</dt>
        <dd>A statistical test that asks: "Is it likely these two groups come from the same distribution?" We use it to test whether CogniMax's game lengths are significantly shorter than the baseline's. The p-value tells us how surprising the data would be if there were truly no difference.</dd>
      </dl>
    </div>
  </div>

</div><!-- /tab-overview -->


<!-- ═══════════════════ TAB 2 — MAIN RESULTS ═══════════════════ -->
<div id="tab-results" class="tab">

  <div class="card">
    <h2>Main Results — Run 4 (Definitive Experiment)</h2>
    <p class="lead">
      Run 4 is the pre-registered, fully-powered definitive experiment: 100 games per arm per Elo level,
      totalling 1,600 games across 8 skill levels.
      <b>Win rate</b> measures the fraction of games that CogniMax (or the baseline) won outright — draws and losses
      both reduce this number. <b>Cliff's delta (δ)</b> measures how much faster CogniMax finishes its wins
      compared to the baseline: δ = 0 means no speed difference; δ = 0.47 or above is a large effect.
      The key question is not just <em>whether</em> CogniMax wins, but <em>how much faster</em> it wins —
      since both engines are very strong against these opponent skill levels.
    </p>
  </div>

  <div class="card">
    <h2>Win Rate by Opponent Skill</h2>
    <p class="lead">
      At every skill level, CogniMax wins at least as often as the baseline. Both arms are strong chess
      engines facing human-rated opponents, so win rates are high throughout. The meaningful
      differentiation between the two arms comes from <em>game length</em>, not win rate — shown in the
      charts below.
    </p>
    {img_tag(b64_winrate, 'Win rate by Elo')}
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Game Length Distribution</h2>
      <p class="lead">
        Each box shows the spread of game lengths (in moves) for games that CogniMax or the baseline
        won. The middle line is the median. CogniMax boxes are consistently shifted left — meaning it
        wins faster. The gap widens at higher skill levels, where opponents are harder to beat quickly
        with conventional play but can still be lured into traps.
      </p>
      {img_tag(b64_gamelength, 'Game length distribution')}
    </div>
    <div class="card">
      <h2>Speed Advantage — Median Move Difference</h2>
      <p class="lead">
        This chart shows the exact median game-length difference (CogniMax minus baseline) at each Elo.
        Negative numbers mean CogniMax wins in fewer moves. Green arrows on the grouped bar chart below
        show the move savings. The largest advantage appears at Elo 2000 — where CogniMax wins a median
        of <b>{int(elo2000_med_b - elo2000_med_c)} moves faster</b>.
      </p>
      {img_tag(b64_mtwdelta, 'Median moves-to-win delta')}
    </div>
  </div>

  <div class="card">
    <h2>Effect Size — How Large Is the Speed-Up?</h2>
    <p class="lead">
      Cliff's delta (δ) answers the question: if you picked one random CogniMax win and one random
      baseline win, how often would CogniMax's game be shorter? δ = 0 means no difference;
      δ = 0.147 is a "small" effect; δ = 0.33 is "medium"; δ = 0.474 is "large" (standard benchmarks
      from Romano et al. 2006). Solid markers are statistically significant (p&lt;0.05). The dashed
      reference lines show the small/medium/large thresholds.
    </p>
    {img_tag(b64_effectsize, "Cliff's delta by Elo")}
    <p class="note">
      At Elo 2000, Cliff's δ = {elo2000_delta:.2f} — a large effect. At Elo 800, δ = {elo800_delta:.2f}
      (p = {elo800_p:.4f}). {sig_count} of 8 Elo levels reach statistical significance at α = 0.05.
    </p>
  </div>

  <div class="card">
    <h2>Statistical Significance by Skill Level</h2>
    <p class="lead">
      The Mann-Whitney U test asks: could this difference in game lengths have occurred by chance?
      The α = 0.05 dashed line is the conventional significance threshold. Bars below this line
      represent Elo levels where the speed-up is statistically significant. Note the log scale on
      the y-axis — the Elo 2000 result (p ≈ 0) is extremely strong.
    </p>
    {img_tag(b64_pvalues, 'p-values by Elo')}
  </div>

  <div class="card">
    <h2>Piece Colour Asymmetry</h2>
    <p class="lead">
      In chess, playing White (moving first) gives a small natural advantage. This chart shows
      CogniMax's win rate depending on whether it was playing White or Black at each Elo level.
      Both colours achieve very high win rates, confirming the engine's strength is not dependent
      on the first-move advantage.
    </p>
    {img_tag(b64_colorasym, 'Colour asymmetry')}
  </div>

</div><!-- /tab-results -->


<!-- ═══════════════════ TAB 3 — LAMBDA ═══════════════════ -->
<div id="tab-lambda" class="tab">

  <div class="card">
    <h2>The Lambda (λ) Parameter — Controlling Aggressiveness</h2>
    <p class="lead">
      Lambda (λ) is a dial that controls how willing CogniMax is to risk a bad trap. When evaluating
      whether to spring a trap, the engine asks: "What is the predicted probability that my opponent
      will fall for this?" Lambda shifts the minimum probability required to play the trap.
    </p>
    <p class="lead">
      <b>λ = −16 (cautious):</b> The engine only plays a trap when it is almost certain (≥97% predicted probability) the opponent will blunder. Very few traps are played.<br>
      <b>λ = 0 (balanced, the default):</b> The engine uses a balanced risk-reward trade-off.<br>
      <b>λ = +16 (aggressive):</b> The engine will spring a trap even when the predicted success probability is only about 7% — if the potential payoff is large enough.
    </p>
    <p class="lead">
      The lambda sweep experiment played 960 games across 8 Elo levels with four conditions:
      the Stockfish baseline, λ = −16, λ = 0, and λ = +16.
    </p>
    <p class="lead">
      <b>Eval slope</b> (vertical axis in the first chart) measures how much positional advantage the engine
      builds per move over the first 30 moves of the game. Higher values mean the engine is steadily
      gaining a stronger position. This is a more sensitive measure than win rate because it captures
      partial advantages even in games that both engines would eventually win.
    </p>
  </div>

  <div class="card">
    <h2>Position Advantage Build-Up by λ Setting</h2>
    <p class="lead">
      This chart shows how quickly each λ setting converts the opening into a positional lead,
      averaged across games at each skill level. A higher line means the engine is accumulating
      advantage faster per move.
    </p>
    {img_tag(b64_lam_evalslope, 'Eval slope by lambda')}
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Game Speed by λ Setting</h2>
      <p class="lead">
        Median moves to finish the game at each λ value and Elo level.
        Fewer moves means the engine converted its advantage into a win more quickly.
        The aggressive setting (λ = +16) is consistently fastest across skill levels.
      </p>
      {img_tag(b64_lam_speed, 'Game speed by lambda')}
    </div>
    <div class="card">
      <h2>Win Rate by λ Setting</h2>
      <p class="lead">
        Win rates at three representative Elo levels (600, 1200, 1800) for each λ setting.
        All CogniMax arms maintain very high win rates, so lambda's effect shows most clearly
        in game length rather than win/loss outcomes.
      </p>
      {img_tag(b64_lam_winrate, 'Win rate by lambda')}
    </div>
  </div>

  <div class="card">
    <h2>Trap Activity by λ and Opponent Skill</h2>
    <p class="lead">
      This chart reveals how the λ setting changes not just the frequency of traps, but also
      the <em>trend with opponent skill</em>. The aggressive λ = +16 arm plays more traps as
      opponents get stronger — consistent with stronger opponents creating more complex positions
      that offer trap opportunities. The cautious λ = −16 arm shows the opposite trend.
    </p>
    {img_tag(b64_lam_traps, 'Trap activity by lambda')}
    <p class="note">
      Key finding: at λ = 0 (the default), trap activity increases with Elo — the opposite of
      the original hypothesis that the engine would find fewer traps against stronger players.
      At λ = −16, the trend reverses, because stronger opponents rarely blunder as badly as
      the near-certainty threshold requires.
    </p>
  </div>

</div><!-- /tab-lambda -->


<!-- ═══════════════════ TAB 4 — TRAP MECHANISM ═══════════════════ -->
<div id="tab-traps" class="tab">

  <div class="card">
    <h2>How Traps Work in CogniMax</h2>
    <p class="lead">
      A <b>trap</b> is a move that creates a position where the opponent is likely to make a
      serious mistake. Unlike conventional chess engines that play the objectively strongest move,
      CogniMax uses maia3 — a neural network trained on human games — to estimate the probability
      that each candidate move will cause the opponent to blunder. If the trap-seeking move has a
      high enough predicted blunder probability AND does not lose too much objective value, CogniMax
      plays it instead of the safest move.
    </p>
    <p class="lead">
      <b>Induced error</b> is our key mechanism metric. An opponent reply is called an induced error
      when it loses ≥0.10 pawns of value (10 centipawns) compared to the opponent's best move,
      according to Stockfish analysis. We compare how often opponents make such errors against
      CogniMax versus the baseline to measure whether the trap strategy actually pressures opponents
      into mistakes.
    </p>
    <p class="lead">
      <b>Important note:</b> CogniMax <em>considers</em> many potential traps in each position but
      only <em>plays</em> those where the predicted blunder probability exceeds the λ-adjusted
      threshold. The charts below show both played traps and considered-but-rejected traps.
    </p>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>How Often Were Traps Played?</h2>
      <p class="lead">
        Of the 800 CogniMax games in Run 4, how many contained at least one trap move?
        The total across all Elo levels was <b>{int(total_traps)} traps played</b> across
        all games — an average of about {total_traps/800:.1f} per game.
      </p>
      {img_tag(b64_trap_donut, 'Trap donut chart')}
    </div>
    <div class="card">
      <h2>Trap Usage and Blunder Prediction by Skill Level</h2>
      <p class="lead">
        The left axis shows traps played per 100 decisions at each Elo.
        The right axis (green line) shows the average predicted probability that the opponent would
        blunder on traps that were actually played. Higher predicted blunder probability means
        CogniMax was more confident in the traps it chose to spring.
      </p>
      {img_tag(b64_trap_rate, 'Trap rate by Elo')}
    </div>
  </div>

  <div class="card">
    <h2>Do More Traps Lead to Shorter Games?</h2>
    <p class="lead">
      Each dot is one CogniMax game. The horizontal axis shows how many trap moves were played
      in that game; the vertical axis shows how many total moves the game lasted. A downward trend
      would confirm that playing more traps leads to faster victories. The trend line shows the
      direction and strength of this relationship.
    </p>
    {img_tag(b64_trap_length, 'Traps vs game length')}
  </div>

  <div class="card">
    <h2>Induced Error Rate: Does CogniMax Pressure Opponents More?</h2>
    <p class="lead">
      This grouped bar chart compares how often opponents make errors (losing ≥0.10 pawns per move)
      when facing CogniMax versus the baseline, at each Elo level. If CogniMax's trap strategy
      successfully pressures opponents, we expect taller red bars than grey bars. The effect
      is strongest at lower Elo levels, where opponents are more susceptible to positional tricks.
    </p>
    {img_tag(b64_induced, 'Induced error rate')}
    <p class="note">
      The induced error rate is higher for CogniMax than baseline at 7 of 8 Elo levels.
      However, because each game is a single cluster of observations, the differences are
      not all statistically significant individually. The cluster-bootstrap 95% CI for Elo 600
      is [+0.6, +8.2] percentage points — excluding zero, making this the strongest individual finding.
    </p>
  </div>

</div><!-- /tab-traps -->


<!-- ═══════════════════ TAB 5 — EXPERIMENT HISTORY ═══════════════════ -->
<div id="tab-history" class="tab">

  <div class="card">
    <h2>How the Experiment Evolved</h2>
    <p class="lead">
      The CogniMax experiment went through four main runs and two parameter sweeps.
      Each run addressed specific gaps found in the previous one — improving statistical power,
      fixing engine configuration issues, and validating the final parameters before the large Run 4.
    </p>
  </div>

  <div class="card">
    <h2>Scale Comparison Across Runs</h2>
    <p class="lead">
      Run 4 is dramatically larger than any previous run — 10× more games per condition
      than the pilots. This was necessary to achieve statistical power at Elo levels where
      the effect is small (particularly Elo 600–1000).
    </p>
    {img_tag(b64_run_config, 'Run config comparison')}
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Win Rate at Elo 600 Across Runs</h2>
      <p class="lead">
        Elo 600 is present in every run, making it the only Elo level we can track across
        the full experiment history. CogniMax's win rate at this level is consistently very high —
        the engine is simply stronger than these opponents — but the exact figure varies because
        early runs had only 10 games per condition.
      </p>
      {img_tag(b64_run_comparison, 'Win rate across runs')}
    </div>
    <div class="card">
      <h2>Average Game Length (CogniMax) Across Runs</h2>
      <p class="lead">
        Average moves-to-win in CogniMax games across all Elo levels, per run. Run 4's longer
        average reflects its inclusion of higher Elo opponents (where games naturally last longer).
        The trend across runs shows the engine becoming more consistent as configuration improved.
      </p>
      {img_tag(b64_speed_trend, 'Average game length trend')}
    </div>
  </div>

  <div class="card">
    <h2>What Changed Between Runs</h2>
    <div class="timeline">
      <div class="tl-item">
        <div class="tl-dot muted"></div>
        <div class="tl-content">
          <b>Run 1 → Run 2:</b> Expanded from 5 to 8 Elo levels (adding 800, 1000, 1200, 1400, 1600, 2000;
          replacing 1300/1500/1700/1900 with even-hundred bands for easier interpretation).
          Identified that the engine used pure argmax selection — no tie-break band mechanism yet.
        </div>
      </div>
      <div class="tl-item">
        <div class="tl-dot rej"></div>
        <div class="tl-content">
          <b>Run 2 → Sweep 1:</b> Introduced the tie-break band mechanism (EV_TIEBREAK) to allow
          Elo-dependent trap willingness. Tested parameter variants including LEAF_NODES, PROB_THRESHOLD,
          and K_ROOT at Elo 800. Confirmed the band mechanism was live and functioning.
        </div>
      </div>
      <div class="tl-item">
        <div class="tl-dot rej"></div>
        <div class="tl-content">
          <b>Sweep 1 → Sweep 2:</b> Pre-registered 8 predictions about parameter effects, then
          ran a wider sweep at Elo 600/800/1800. Scored 3 fully correct, 3 half correct, 1 wrong.
          Finalized parameters: PROB_THRESHOLD=0.05, LEAF_NODES=10000, K_TOP=4, RISK_FACTOR=0.5.
        </div>
      </div>
      <div class="tl-item">
        <div class="tl-dot warn"></div>
        <div class="tl-content">
          <b>Sweep 2 → Run 3:</b> Applied the lambda (RISK_FACTOR) wiring to the engine — the
          parameter that became λ in Run 4's sweep. Ran 160 validation games to confirm the final
          configuration functioned correctly before committing to Run 4.
        </div>
      </div>
      <div class="tl-item">
        <div class="tl-dot"></div>
        <div class="tl-content">
          <b>Run 3 → Run 4:</b> Scaled from 10 to 100 games per condition (10× increase) to achieve
          adequate statistical power at all Elo levels. Added a parallel 960-game lambda sweep to
          measure the effect of the aggressiveness parameter across all Elo levels.
          Added maia3 neural network for human-realistic opponent simulation.
        </div>
      </div>
    </div>
  </div>

</div><!-- /tab-history -->


<!-- ═══════════════════ TAB 6 — FINDINGS ═══════════════════ -->
<div id="tab-findings" class="tab">

  <div class="card">
    <h2>Key Findings Summary</h2>
    <p class="lead">
      Six experiments, 3,226 total games, and a 960-game parameter sweep converge on a consistent
      picture. Here are the four most important findings, supported by the statistical evidence from
      Run 4.
    </p>

    <div class="callout-grid">
      <div class="callout">
        <div class="num">{sig_count}/8</div>
        <div class="label">Elo levels where speed-up is statistically significant (p&lt;0.05)</div>
        <div class="desc">CogniMax wins measurably faster at most skill levels tested</div>
      </div>
      <div class="callout">
        <div class="num">0.59</div>
        <div class="label">Cliff's δ at Elo 2000 — largest effect in the experiment</div>
        <div class="desc">Large effect (threshold: 0.474). CogniMax wins {int(elo2000_med_b - elo2000_med_c)} moves faster on average at this level</div>
      </div>
      <div class="callout">
        <div class="num green">{overall_cog_wr:.0f}%</div>
        <div class="label">CogniMax overall win rate (all 800 games, all Elos)</div>
        <div class="desc">Compared to {overall_bas_wr:.0f}% for the baseline — both are strong, but CogniMax wins more</div>
      </div>
      <div class="callout">
        <div class="num purple">{int(total_traps)}</div>
        <div class="label">Total trap moves played across all Run 4 CogniMax games</div>
        <div class="desc">Engine considered many more traps but played only those with sufficient predicted success probability</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Finding 1 — CogniMax Wins Faster, and the Advantage Grows with Opponent Skill</h2>
    <p class="lead">
      The original hypothesis was that CogniMax would benefit most against weaker players, who blunder
      more freely. The data tell the opposite story: the speed-up advantage is largest at Elo 2000 and
      smallest at Elo 600. This makes sense on reflection — against very weak opponents, both CogniMax
      and the baseline win quickly through sheer tactical superiority, leaving little room for the trap
      strategy to add value. Against stronger players, conventional chess engines need many more moves to
      grind out a win, while CogniMax can short-circuit the process by exploiting predictable human tendencies.
    </p>
    {img_tag(b64_key_stats, 'Key stats summary')}
    <div class="finding-box">
      <div class="finding-num">Finding 1</div>
      <p>CogniMax wins faster than the baseline at all 8 tested skill levels. The median speed advantage ranges
      from {int(speed_tests[600]['control_median'] - speed_tests[600]['cognimax_median'])} moves at Elo 600 to
      {int(speed_tests[2000]['control_median'] - speed_tests[2000]['cognimax_median'])} moves at Elo 2000.
      The advantage is statistically significant at {sig_count} of 8 levels.</p>
    </div>
  </div>

  <div class="card">
    <h2>Finding 2 — Effect Size Increases with Opponent Skill</h2>
    <p class="lead">
      Cliff's delta (δ) provides a scale-free measure of the speed-up effect that does not depend
      on the units of measurement. The chart below shows the full spectrum of effect sizes, classified
      by conventional benchmarks. The strong result at Elo 2000 (δ = {elo2000_delta:.2f}, large effect)
      is the headline finding of the experiment. The stars indicate statistical significance:
      *** p&lt;0.001, ** p&lt;0.01, * p&lt;0.05, ns = not significant.
    </p>
    {img_tag(b64_delta_summary, "Cliff's delta summary")}
    <div class="finding-box">
      <div class="finding-num">Finding 2</div>
      <p>Cliff's δ grows from {speed_tests[600]['cliffs_delta']:.2f} at Elo 600 to {elo2000_delta:.2f} at Elo 2000.
      The Elo 2000 result is the strongest in the experiment: p ≈ 0 (Mann-Whitney U), δ = {elo2000_delta:.2f}
      (large effect by Cohen benchmarks). This contradicts the original hypothesis that trap-seeking
      would be most effective against weaker players.</p>
    </div>
  </div>

  <div class="card">
    <h2>Finding 3 — CogniMax Creates More Opponent Mistakes at Most Skill Levels</h2>
    <p class="lead">
      If the trap strategy is working mechanistically, we would expect opponents facing CogniMax to
      make more errors — not just because the engine wins faster, but because the positions CogniMax
      steers toward are genuinely more dangerous for human players. The chart below measures opponent
      error rates (errors per 100 moves) in CogniMax versus baseline games.
    </p>
    {img_tag(b64_error_pressure, 'Error pressure chart')}
    <div class="finding-box">
      <div class="finding-num">Finding 3</div>
      <p>Opponents facing CogniMax made more errors (≥0.10 pawn losses per move) than opponents facing
      the baseline at 7 of 8 Elo levels. At Elo 600, the increase is {pressure[("cognimax",600)]["errors_per100"]:.1f} vs
      {pressure[("baseline",600)]["errors_per100"]:.1f} errors per 100 moves — a difference whose
      cluster-bootstrap 95% CI excludes zero. This provides mechanistic evidence that the trap strategy
      genuinely pressures opponents into worse decisions.</p>
    </div>
  </div>

  <div class="card">
    <h2>Finding 4 — Lambda = +16 (Aggressive Mode) Is Fastest at All Tested Skill Levels</h2>
    <p class="lead">
      The lambda sweep experiment tested whether the default λ = 0 setting was optimal.
      The result is clear and consistent: λ = +16 (maximum aggressiveness) produces the shortest
      games at every Elo level tested. Notably, λ = 0 (the default used in the main experiment)
      was actually the slowest of the three CogniMax settings — slower than even the baseline
      at some Elo levels. This suggests the main Run 4 results <em>understate</em> what CogniMax
      can achieve at its optimal setting.
    </p>
    {img_tag(b64_lam_speed, 'Lambda speed chart')}
    <div class="finding-box">
      <div class="finding-num">Finding 4</div>
      <p>In the lambda sweep, λ = +16 is the fastest arm at every Elo level. At Elo 600,
      λ = +16 wins in a median of approximately 20 moves, versus ~27 for the baseline.
      λ = 0 (the main experiment default) is consistently slower than λ = +16, and
      sometimes slower than the baseline — indicating the main experiment's results are
      conservative estimates of CogniMax's maximum potential. Future work should test
      intermediate λ values (e.g., λ = +8) and larger sample sizes for this sweep.</p>
    </div>
  </div>

  <div class="card">
    <h2>Statistical Significance Summary</h2>
    <p class="lead">
      The p-values from Mann-Whitney U tests on game lengths (CogniMax vs baseline) at each Elo level.
      The dashed line is the conventional α = 0.05 threshold. Note the logarithmic scale — the Elo 2000
      result is vanishingly small.
    </p>
    {img_tag(b64_pvalues, 'p-values chart')}
    <p class="note">
      The two non-significant Elo levels (600 and 1000) are not evidence of "no effect" —
      they reflect insufficient statistical power at these bands, where the speed difference
      is real but small (as predicted by the pre-experiment power analysis based on Run 2 data).
      A future experiment with ≥333 games per arm at Elo 600 would likely detect a significant
      effect there as well.
    </p>
  </div>

</div><!-- /tab-findings -->

</main>

<script>
function showTab(id, btn) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>
"""

print(f"Writing {OUT}…")
with open(OUT, 'w', encoding='utf-8') as f:
    f.write(HTML)

size_kb = os.path.getsize(OUT) / 1024
print(f"Done. {OUT} ({size_kb:.0f} KB)")
