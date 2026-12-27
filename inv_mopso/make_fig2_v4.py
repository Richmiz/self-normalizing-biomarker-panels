"""Generate redesigned publication-grade Figure 2 strictly from verified V3r and V4 CSVs:
  a: Full-profile synthetic regime profile across 4 shift regimes + Null (V3r, 80 signal + 12 null)
  b: V3r paired ΔAUROC (Inv-MOPSO minus comparator, 95% CI, Holm-verified; all 10 feature-selection comparators)
  c: V4 platform-shifted true k<=16 self-normalizing paired ΔAUROC (SN-Inv-MOPSO minus comparator, 95% CI, Holm-verified)

Exports: figures/fig2_stageB.{png,pdf,svg}
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

V3R_DIR = Path('results/full_profile')
V4_DIR = Path('results/panel')
OUT_DIR = Path('results/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_A_ARMS = [
    'inv_mopso_v3',
    'nsga2_ens',
    'mopso_std_ens',
    'nsga2_inv',
    'vlpso',
    'signed_prune',
    'stab_sel',
    'lasso_loco',
]

PANEL_B_COMPS = [
    'nsga2_ens',
    'mopso_std_ens',
    'inv_mopso_v3_single',
    'mopso_std',
    'nsga2_inv',
    'vlpso',
    'local_worst_corr',
    'signed_prune',
    'stab_sel',
    'lasso_loco',
]

PANEL_C_COMPS = [
    'sn_greedy',
    'sn_vlpso',
    'sn_nsga2',
    'sn_lasso',
    'sn_stab',
    'sn_bal',
    'sn_signed',
]

V3_NAMES = {
    'inv_mopso_v3': 'Inv-MOPSO (ours)',
    'nsga2_ens': 'NSGA-II-Ens',
    'mopso_std_ens': 'MOPSO-Std-Ens',
    'inv_mopso_v3_single': 'Inv-MOPSO (single)',
    'mopso_std': 'MOPSO-Std',
    'nsga2_inv': 'NSGA-II',
    'vlpso': 'VLPSO',
    'local_worst_corr': 'Local Worst+Corr',
    'signed_prune': 'Signed Rank',
    'stab_sel': 'Stability Sel.',
    'lasso_loco': 'LASSO-LOCO',
}

V4_NAMES = {
    'sn_greedy': 'SN-Greedy',
    'sn_vlpso': 'SN-VLPSO',
    'sn_nsga2': 'SN-NSGA-II',
    'sn_lasso': 'SN-LASSO',
    'sn_stab': 'SN-StabSel',
    'sn_bal': 'SN-Balanced',
    'sn_signed': 'SN-Signed',
}

SCENARIOS = [
    ('reversing_redundant', 'Reversing'),
    ('suppressors_shift', 'Suppressors'),
    ('heterogeneous_mix', 'Heterog.'),
    ('compositional_shift', 'Composit.'),
]


def load_csv(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    v3_blocks = [r for r in load_csv(V3R_DIR / 'block_scores.csv') if r['domain'] == 'synthetic']
    v3_comps = [r for r in load_csv(V3R_DIR / 'comparisons.csv') if r['benchmark'] == 'signal' and r['model'] == 'mixed']
    v4_comps = [r for r in load_csv(V4_DIR / 'comparisons.csv') if r['benchmark'] == 'signal' and r['model'] == 'mixed']

    v3_cmap = {r['arm']: r for r in v3_comps}
    v4_cmap = {r['arm']: r for r in v4_comps}

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
        'font.size': 8.8,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.2,
        'ytick.labelsize': 8.2,
        'axes.edgecolor': '#222222',
        'axes.linewidth': 0.85,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 3.5,
        'ytick.major.size': 3.5,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })

    fig = plt.figure(figsize=(11.4, 4.15), dpi=300, facecolor='white')
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.35, 1.05, 0.95], wspace=0.44,
        left=0.055, right=0.985, top=0.88, bottom=0.255
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # Okabe-Ito colorblind-safe styles
    styles = {
        'inv_mopso_v3':  ('#0072B2', 2.2, '-',  'o', 5.2, 1.00, 10),
        'nsga2_ens':     ('#009E73', 1.4, '-',  '^', 4.2, 0.92, 6),
        'mopso_std_ens': ('#56B4E9', 1.4, '--', 's', 4.0, 0.92, 6),
        'nsga2_inv':     ('#009E73', 1.1, ':',  'v', 3.7, 0.78, 4),
        'vlpso':         ('#E69F00', 1.3, '-',  'D', 3.8, 0.88, 5),
        'signed_prune':  ('#D55E00', 1.4, '--', 'o', 3.9, 0.90, 5),
        'stab_sel':      ('#4D4D4D', 1.2, '-.', 's', 3.6, 0.82, 3),
        'lasso_loco':    ('#999999', 1.1, ':',  '^', 3.6, 0.80, 2),
    }

    # --- Panel a: Regime profile across 4 shift regimes + Null (Verified V3r) ---
    x_sig = np.arange(4, dtype=np.float64)
    x_null = 4.55

    ax_a.axvline(3.75, color='#CCCCCC', linestyle=':', linewidth=0.9, zorder=1)
    ax_a.axhline(0.50, color='#888888', linestyle='--', linewidth=0.8, zorder=1)

    for arm in reversed(PANEL_A_ARMS):
        col, lw, ls, mk, ms, alp, zo = styles[arm]
        means, ses = [], []
        for sc_key, _ in SCENARIOS:
            vals = np.array([float(r['auroc']) for r in v3_blocks if r['arm'] == arm and r['scenario'] == sc_key])
            means.append(float(vals.mean()))
            ses.append(float(vals.std(ddof=1) / np.sqrt(len(vals))))
        means, ses = np.array(means), np.array(ses)
        nm = float(np.mean([float(r['auroc']) for r in v3_blocks if r['arm'] == arm and r['scenario'] == 'null_control']))

        if arm == 'inv_mopso_v3':
            ax_a.fill_between(x_sig, means - ses, means + ses, color=col, alpha=0.14, zorder=zo - 1)
        ax_a.plot(
            x_sig, means, color=col, linewidth=lw, linestyle=ls,
            marker=mk, markersize=ms, alpha=alp, zorder=zo,
            markeredgecolor='white', markeredgewidth=0.5, label=V3_NAMES[arm]
        )
        ax_a.scatter(
            [x_null], [nm], color=col, marker=mk, s=(ms ** 2) * 1.1,
            alpha=alp, zorder=zo, edgecolors='white', linewidths=0.5
        )

    ax_a.set_xticks(list(x_sig) + [x_null])
    ax_a.set_xticklabels([lbl for _, lbl in SCENARIOS] + ['Null'])
    ax_a.set_xlim(-0.25, 4.90)
    ax_a.set_ylim(0.45, 1.03)
    ax_a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_ylabel('Unseen-target AUROC')
    ax_a.set_title('Full-profile synthetic regimes', fontsize=9.0, pad=8)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.grid(axis='y', color='#EEEEEE', linewidth=0.6, zorder=0)

    # --- Helper for Panels b & c (Paired ΔAUROC forest plots with 95% CI & Holm fill) ---
    def draw_forest(ax, comp_keys, cmap, name_map, title_str, xlabel_str):
        y = np.arange(len(comp_keys))
        ax.axvline(0.0, color='#666666', linestyle='--', linewidth=0.85, zorder=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color='#F0F0F0', linewidth=0.6, zorder=0)
        ax.set_ylim(-0.6, len(comp_keys) - 0.4)
        ax.invert_yaxis()

        for i, comp in enumerate(comp_keys):
            r = cmap[comp]
            d = float(r['delta'])
            lo, hi = float(r['lower']), float(r['upper'])
            sig_h = (r['holm'] != '' and float(r['holm']) < 0.05)
            col = '#0072B2' if sig_h else '#666666'
            fc = '#0072B2' if sig_h else 'white'
            ax.plot([lo, hi], [i, i], color=col, linewidth=1.6, zorder=3)
            ax.scatter([d], [i], facecolor=fc, edgecolor=col, marker='o', s=30, linewidths=1.1, zorder=4)

        ax.set_yticks(y)
        ax.set_yticklabels([name_map[c] for c in comp_keys])
        ax.set_xlim(-0.012, 0.128)
        ax.set_xticks([0.0, 0.04, 0.08, 0.12])
        ax.set_xlabel(xlabel_str)
        ax.set_title(title_str, fontsize=9.0, pad=8)

    draw_forest(ax_b, PANEL_B_COMPS, v3_cmap, V3_NAMES,
                'Full-profile (V3r)', '$\\Delta$AUROC (Inv-MOPSO $-$ base)')
    draw_forest(ax_c, PANEL_C_COMPS, v4_cmap, V4_NAMES,
                'Self-normalizing $k\\leq 16$ (V4)', '$\\Delta$AUROC (SN-Inv-MOPSO $-$ base)')

    # Lowercase bold panel letters
    ax_a.text(-0.13, 1.07, 'a', transform=ax_a.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.34, 1.07, 'b', transform=ax_b.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_c.text(-0.28, 1.07, 'c', transform=ax_c.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

    # Unified horizontal bottom legend for Panel a + Holm marker key for Panels b/c
    handles, labels = ax_a.get_legend_handles_labels()
    handles, labels = handles[::-1], labels[::-1]
    h_sig = plt.Line2D([], [], color='#0072B2', marker='o', markersize=5.2, linewidth=1.5,
                       markerfacecolor='#0072B2', markeredgecolor='#0072B2', label='Holm $p < 0.05$ (b, c)')
    h_ns = plt.Line2D([], [], color='#666666', marker='o', markersize=5.2, linewidth=1.5,
                      markerfacecolor='white', markeredgecolor='#666666', label='Holm n.s. (b, c)')
    handles += [h_sig, h_ns]
    labels += ['Holm $p < 0.05$ (b, c)', 'Holm n.s. (b, c)']

    fig.legend(
        handles, labels, loc='lower center', bbox_to_anchor=(0.51, 0.012),
        ncol=5, frameon=False, fontsize=8.0, handlelength=2.0, columnspacing=1.35, labelspacing=0.45
    )

    for ext in ('png', 'pdf', 'svg'):
        p = OUT_DIR / f'fig2_stageB.{ext}'
        fig.savefig(p, dpi=300 if ext == 'png' else None, facecolor='white')
        print(f'Saved {p}')
    plt.close(fig)


if __name__ == '__main__':
    main()
