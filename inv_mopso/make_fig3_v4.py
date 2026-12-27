"""Generate publication-grade Figure 3 strictly from verified V4 prospective CSVs:
  a: Per-domain prospective AUROC (hinge_ridge) across 4 unseen clinical benchmarks (19 cohorts, 3 modalities)
  b: Per-domain prospective AUROC (logreg) across the same 4 unseen benchmarks (shared y-axis)
  c: Pooled 19-cohort prospective AUROC ranking for all 8 k<=16 self-normalizing methods
     (both hinge_ridge and logreg) relative to the unconstrained full-profile sequencing oracle.

Exports: figures/fig3_prospective.{png,pdf,svg}
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

V4_DIR = Path('results/panel')
OUT_DIR = Path('results/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    ('blood_tb_tx', 'TB Blood\n(7, RNA+MA)'),
    ('siamcat_uc_wgs', 'UC\n(3, WGS)'),
    ('mhd_ibd_16s', 'IBD\n(4, 16S)'),
    ('mhd_crc_16s', 'CRC\n(5, 16S)'),
]

PROFILE_ARMS = [
    'full_all_oracle',
    'sn_lasso',
    'sn_bal',
    'sn_greedy',
    'sn_inv_mopso_v4',
    'sn_nsga2',
    'sn_vlpso',
    'sn_signed',
]

POOL_ORDER = [
    'sn_lasso',
    'sn_bal',
    'sn_greedy',
    'sn_stab',
    'sn_inv_mopso_v4',
    'sn_nsga2',
    'sn_vlpso',
    'sn_signed',
]

NAMES = {
    'full_all_oracle': 'Full-profile oracle',
    'sn_lasso': 'SN-LASSO',
    'sn_bal': 'SN-Balanced',
    'sn_greedy': 'SN-Greedy',
    'sn_stab': 'SN-StabSel',
    'sn_inv_mopso_v4': 'SN-Inv-MOPSO (ours)',
    'sn_nsga2': 'SN-NSGA-II',
    'sn_vlpso': 'SN-VLPSO',
    'sn_signed': 'SN-Signed',
}


def load_csv(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    comps = load_csv(V4_DIR / 'comparisons.csv')
    blocks = load_csv(V4_DIR / 'block_scores.csv')
    cmap = {(r['benchmark'], r['model'], r['arm']): r for r in comps}

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
        'font.size': 8.8,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.1,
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
    outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.85, 1.05], wspace=0.34,
        left=0.055, right=0.985, top=0.88, bottom=0.265
    )
    gs_ab = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.12)
    ax_a = fig.add_subplot(gs_ab[0])
    ax_b = fig.add_subplot(gs_ab[1], sharey=ax_a)
    ax_c = fig.add_subplot(outer[1])

    # Consistent Okabe-Ito palette matching Figure 2
    styles = {
        'full_all_oracle': ('#222222', 1.4, '--', 'P', 5.0, 0.85, 7),
        'sn_lasso':        ('#009E73', 2.0, '-',  '^', 5.0, 0.98, 9),
        'sn_inv_mopso_v4': ('#0072B2', 2.1, '-',  'o', 5.2, 1.00, 10),
        'sn_bal':          ('#56B4E9', 1.3, '-',  's', 4.0, 0.90, 6),
        'sn_greedy':       ('#CC79A7', 1.3, ':',  'v', 4.1, 0.88, 5),
        'sn_nsga2':        ('#666666', 1.1, '-.', 's', 3.6, 0.78, 4),
        'sn_vlpso':        ('#E69F00', 1.2, '-',  'D', 3.7, 0.85, 4),
        'sn_signed':       ('#D55E00', 1.5, '--', 'o', 4.1, 0.92, 6),
    }

    x = np.arange(len(DOMAINS), dtype=np.float64)

    for ax, mdl, title in ((ax_a, 'hinge_ridge', 'Hinge ridge'), (ax_b, 'logreg', 'L2 logistic')):
        for arm in reversed(PROFILE_ARMS):
            col, lw, ls, mk, ms, alp, zo = styles[arm]
            vals = np.array([float(cmap[(d, mdl, arm)]['auroc']) for d, _ in DOMAINS])
            ax.plot(
                x, vals, color=col, linewidth=lw, linestyle=ls,
                marker=mk, markersize=ms, alpha=alp, zorder=zo,
                markeredgecolor='white', markeredgewidth=0.5,
                label=NAMES[arm] if ax is ax_a else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in DOMAINS])
        ax.set_xlim(-0.28, len(DOMAINS) - 0.72)
        ax.set_ylim(0.58, 0.90)
        ax.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
        ax.set_title(title, fontsize=9.0, pad=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', color='#EEEEEE', linewidth=0.6, zorder=0)

    ax_a.set_ylabel('Unseen-cohort AUROC')
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(axis='y', length=0)

    # --- Panel c: Pooled 19-cohort prospective AUROC (hinge vs logreg) + Oracle reference ---
    y = np.arange(len(POOL_ORDER))
    ora_h = float(cmap[('prospective19', 'hinge_ridge', 'full_all_oracle')]['auroc'])
    ora_l = float(cmap[('prospective19', 'logreg', 'full_all_oracle')]['auroc'])
    ax_c.axvline(ora_h, color='#222222', linestyle='--', linewidth=1.0, zorder=1)
    ax_c.axvline(ora_l, color='#222222', linestyle=':', linewidth=1.0, zorder=1)

    for i, arm in enumerate(POOL_ORDER):
        vh = float(cmap[('prospective19', 'hinge_ridge', arm)]['auroc'])
        vl = float(cmap[('prospective19', 'logreg', arm)]['auroc'])
        # Compute paired SE across the 19 prospective blocks
        if arm == 'sn_inv_mopso_v4':
            col = '#0072B2'
        elif arm == 'sn_lasso':
            col = '#009E73'
        elif arm == 'sn_signed':
            col = '#D55E00'
        else:
            col = '#555555'
        ax_c.plot([min(vh, vl), max(vh, vl)], [i, i], color=col, linewidth=1.5, alpha=0.65, zorder=2)
        ax_c.scatter([vh], [i - 0.13], facecolor=col, edgecolor=col, marker='o', s=32, linewidths=1.0, zorder=4)
        ax_c.scatter([vl], [i + 0.13], facecolor='white', edgecolor=col, marker='s', s=28, linewidths=1.1, zorder=4)

    ax_c.set_yticks(y)
    ax_c.set_yticklabels([NAMES[a] for a in POOL_ORDER])
    ax_c.invert_yaxis()
    ax_c.set_ylim(len(POOL_ORDER) - 0.4, -0.6)
    ax_c.set_xlim(0.715, 0.808)
    ax_c.set_xticks([0.72, 0.74, 0.76, 0.78, 0.80])
    ax_c.set_xlabel('Pooled 19-cohort AUROC')
    ax_c.set_title('Prospective 19-cohort pooled', fontsize=9.0, pad=8)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.grid(axis='y', color='#F0F0F0', linewidth=0.6, zorder=0)

    # Subtle inline label for oracle vertical lines at bottom-right of Panel c
    ax_c.text(ora_h - 0.002, len(POOL_ORDER) - 0.65, 'Oracle', ha='right', va='bottom', fontsize=7.6, color='#222222')

    # Panel letters
    ax_a.text(-0.15, 1.07, 'a', transform=ax_a.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.04, 1.07, 'b', transform=ax_b.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_c.text(-0.34, 1.07, 'c', transform=ax_c.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

    # Unified horizontal bottom legend
    handles, labels = ax_a.get_legend_handles_labels()
    handles, labels = handles[::-1], labels[::-1]
    h_hinge = plt.Line2D([], [], color='#444444', marker='o', markersize=5.2, linestyle='None',
                         markerfacecolor='#444444', markeredgecolor='#444444', label='Hinge ridge (c)')
    h_log = plt.Line2D([], [], color='#444444', marker='s', markersize=5.0, linestyle='None',
                       markerfacecolor='white', markeredgecolor='#444444', label='L2 logistic (c)')
    handles += [h_hinge, h_log]
    labels += ['Hinge ridge (c)', 'L2 logistic (c)']

    fig.legend(
        handles, labels, loc='lower center', bbox_to_anchor=(0.51, 0.012),
        ncol=5, frameon=False, fontsize=8.0, handlelength=2.0, columnspacing=1.3, labelspacing=0.45
    )

    for ext in ('png', 'pdf', 'svg'):
        p = OUT_DIR / f'fig3_prospective.{ext}'
        fig.savefig(p, dpi=300 if ext == 'png' else None, facecolor='white')
        print(f'Saved {p}')
    plt.close(fig)


if __name__ == '__main__':
    main()
