"""Generate publication-grade Figure 4 strictly from verified V3r and V4 artifacts:
  a: Full-profile CLR (V3r) -> True k<=16 self-normalizing sub-CLR (V4) shift on Crohn's & CRC WGS
     (shows Signed Rank's -0.16 to -0.24 compositional collapse on Crohn's vs SN-Inv-MOPSO & SN-LASSO stability)
  b: 5-seed Inner-CV vs Outer-Test AUROC generalization gap across all 4 V3r real domains
     (computed directly from sealed runs/inv_mopso_v3_corrected seed files)
  c: Measured test-time features (log10 k) vs Pooled 19-Cohort Prospective AUROC (V4)
     (demonstrating ~97% assay reduction with near-oracle discrimination)

Exports: figures/fig4_mechanism.{png,pdf,svg}
"""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

V3R_DIR = Path('results/full_profile')
V4_DIR = Path('results/panel')
V3R_RUNS = Path('runs/inv_mopso_v3_corrected')
OUT_DIR = Path('results/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def compute_v3r_inner_outer():
    """Compute exact 5-seed domain-averaged inner LOCO vs outer test AUROC for V3 ensemble."""
    doms = [
        ('siamcat_cd', "Crohn's\n(5, WGS)"),
        ('crc_wgs', 'CRC\n(7, WGS)'),
        ('icb_full', 'Full RNA\n(11, ICB)'),
        ('icb_melanoma', 'Melanoma\n(5, ICB)'),
    ]
    out = []
    for dom, label in doms:
        entry = {'dom': dom, 'label': label}
        for mdl in ('hinge_ridge', 'logreg'):
            cohorts = sorted({p.name.split('__')[1] for p in V3R_RUNS.glob(f'{dom}__*__{mdl}__*.json.gz')})
            c_in, c_out = [], []
            for coh in cohorts:
                s_in, s_out = [], []
                for s in range(5):
                    r = json.load(gzip.open(V3R_RUNS / f'{dom}__{coh}__{mdl}__{s}.json.gz'))
                    hist = {tuple(e[0]): e[1] for e in r['history']['inv_mopso_v3']}
                    pe = r['arms']['inv_mopso_v3']['panels']
                    s_in.append(np.mean([1.0 - hist[tuple(sorted(p))][0] for p in pe]))
                    s_out.append(r['arms']['inv_mopso_v3']['auroc'])
                c_in.append(float(np.mean(s_in)))
                c_out.append(float(np.mean(s_out)))
            entry[mdl] = (float(np.mean(c_in)), float(np.mean(c_out)))
        out.append(entry)
    return out


def main():
    v3c = {(r['benchmark'], r['model'], r['arm']): r for r in load_csv(V3R_DIR / 'comparisons.csv')}
    v4c = {(r['benchmark'], r['model'], r['arm']): r for r in load_csv(V4_DIR / 'comparisons.csv')}
    gaps = compute_v3r_inner_outer()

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
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.12, 1.12, 1.12], wspace=0.36,
        left=0.055, right=0.985, top=0.88, bottom=0.255
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # --- Panel a: Compositional collapse (Delta AUROC: True k<=16 SN minus Full-Profile CLR) ---
    pairs = [
        ("Crohn's\n(hinge)", 'siamcat_cd', 'hinge_ridge'),
        ("Crohn's\n(logreg)", 'siamcat_cd', 'logreg'),
        ('CRC\n(hinge)', 'crc_wgs', 'hinge_ridge'),
        ('CRC\n(logreg)', 'crc_wgs', 'logreg'),
    ]
    methods_a = [
        ('Inv-MOPSO → SN-Inv-MOPSO', 'inv_mopso_v3', 'sn_inv_mopso_v4', '#0072B2'),
        ('LASSO → SN-LASSO', 'lasso_loco', 'sn_lasso', '#009E73'),
        ('Signed → SN-Signed', 'signed_prune', 'sn_signed', '#D55E00'),
    ]
    x_a = np.arange(len(pairs), dtype=np.float64)
    bw = 0.25
    ax_a.axhline(0.0, color='#555555', linestyle='--', linewidth=0.85, zorder=1)
    for mi, (lbl, a3, a4, col) in enumerate(methods_a):
        deltas = [float(v4c[(d, m, a4)]['auroc']) - float(v3c[(d, m, a3)]['auroc']) for _, d, m in pairs]
        ax_a.bar(x_a + (mi - 1) * bw, deltas, width=bw * 0.90, color=col, alpha=0.90,
                 edgecolor='white', linewidth=0.5, label=lbl, zorder=3)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([p[0] for p in pairs])
    ax_a.set_ylim(-0.27, 0.055)
    ax_a.set_yticks([-0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05])
    ax_a.set_ylabel('$\\Delta$AUROC (SN $k\\leq 16$ $-$ full-profile)')
    ax_a.set_title('Compositional collapse on deployment', fontsize=9.0, pad=8)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.grid(axis='y', color='#EEEEEE', linewidth=0.6, zorder=0)

    # --- Panel b: 5-seed Inner-CV vs Outer-Test AUROC gap (V3r) ---
    y_b = np.arange(len(gaps), dtype=np.float64)
    ax_b.axvline(0.50, color='#888888', linestyle='--', linewidth=0.8, zorder=1)
    for i, g in enumerate(gaps):
        for off, mdl, col, mk in ((-0.15, 'hinge_ridge', '#0072B2', 'o'), (0.15, 'logreg', '#CC79A7', 's')):
            v_in, v_out = g[mdl]
            ax_b.plot([v_out, v_in], [i + off, i + off], color=col, linewidth=1.7, alpha=0.85, zorder=2)
            ax_b.scatter([v_in], [i + off], facecolor='white', edgecolor=col, marker=mk, s=34, linewidths=1.2, zorder=4)
            ax_b.scatter([v_out], [i + off], facecolor=col, edgecolor=col, marker=mk, s=34, linewidths=1.0, zorder=4)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([g['label'] for g in gaps])
    ax_b.invert_yaxis()
    ax_b.set_ylim(len(gaps) - 0.45, -0.55)
    ax_b.set_xlim(0.40, 0.99)
    ax_b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax_b.set_xlabel('AUROC (open: inner CV, filled: unseen test)')
    ax_b.set_title('Inner-to-outer overfitting gap (V3r)', fontsize=9.0, pad=8)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.grid(axis='x', color='#EEEEEE', linewidth=0.6, zorder=0)

    # --- Panel c: Measured features (log10 k) vs Prospective 19-Cohort AUROC (avg of hinge & logreg) ---
    arm_specs = [
        ('full_all_oracle', 'Full-profile\noracle', '#222222', 'P', 52, (-38, -14)),
        ('sn_lasso',        'SN-LASSO',             '#009E73', '^', 48, (7, 2)),
        ('sn_bal',          'SN-Balanced',          '#56B4E9', 's', 38, (7, -2)),
        ('sn_greedy',       'SN-Greedy',            '#CC79A7', 'v', 38, (7, -11)),
        ('sn_stab',         'SN-StabSel',           '#666666', 's', 34, (-54, 4)),
        ('sn_inv_mopso_v4', 'SN-Inv-MOPSO',         '#0072B2', 'o', 50, (9, -3)),
        ('sn_nsga2',        'SN-NSGA-II',           '#888888', 'D', 32, (9, -2)),
        ('sn_vlpso',        'SN-VLPSO',             '#E69F00', 'D', 36, (9, -4)),
        ('sn_signed',       'SN-Signed',            '#D55E00', 'o', 42, (7, -3)),
    ]
    # Shade the k<=16 targeted-assay zone
    ax_c.axvspan(8, 18, color='#F4F8FB', zorder=0)
    ax_c.axvline(16.0, color='#B0C4D8', linestyle=':', linewidth=0.9, zorder=1)

    for arm, lbl, col, mk, sz, (dx, dy) in arm_specs:
        kh = float(v4c[('prospective19', 'hinge_ridge', arm)]['k'])
        kl = float(v4c[('prospective19', 'logreg', arm)]['k'])
        ah = float(v4c[('prospective19', 'hinge_ridge', arm)]['auroc'])
        al = float(v4c[('prospective19', 'logreg', arm)]['auroc'])
        km, am = 0.5 * (kh + kl), 0.5 * (ah + al)
        ax_c.scatter([km], [am], color=col, marker=mk, s=sz, edgecolors='white', linewidths=0.5, zorder=4)
        # Only label key landmark points cleanly to avoid any crowding
        if arm in ('full_all_oracle', 'sn_lasso', 'sn_bal', 'sn_inv_mopso_v4', 'sn_vlpso', 'sn_signed'):
            ax_c.annotate(
                lbl, (km, am), xytext=(dx, dy), textcoords='offset points',
                fontsize=7.6, color=col, fontweight='bold' if arm in ('sn_lasso', 'sn_inv_mopso_v4') else 'normal',
                va='center', ha='left', zorder=5
            )

    ax_c.set_xscale('log')
    ax_c.set_xlim(7.5, 950)
    ax_c.set_xticks([10, 16, 100, 576])
    ax_c.set_xticklabels(['10', '16', '100', '576'])
    ax_c.set_ylim(0.725, 0.806)
    ax_c.set_yticks([0.73, 0.75, 0.77, 0.79])
    ax_c.set_xlabel('Measured features at test time (log scale)')
    ax_c.set_ylabel('Prospective 19-cohort AUROC')
    ax_c.set_title('Assay cost vs. prospective AUROC', fontsize=9.0, pad=8)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    ax_c.grid(axis='y', color='#EEEEEE', linewidth=0.6, zorder=0)

    # Lowercase bold panel letters
    ax_a.text(-0.18, 1.07, 'a', transform=ax_a.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_b.text(-0.22, 1.07, 'b', transform=ax_b.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')
    ax_c.text(-0.18, 1.07, 'c', transform=ax_c.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

    # Clean unified bottom legend
    h_a, l_a = ax_a.get_legend_handles_labels()
    h_b1 = plt.Line2D([], [], color='#0072B2', marker='o', markersize=5.0, linewidth=1.6,
                      markerfacecolor='#0072B2', label='Hinge ridge (b)')
    h_b2 = plt.Line2D([], [], color='#CC79A7', marker='s', markersize=4.8, linewidth=1.6,
                      markerfacecolor='#CC79A7', label='L2 logistic (b)')
    h_in = plt.Line2D([], [], color='#444444', marker='o', markersize=5.0, linestyle='None',
                      markerfacecolor='white', markeredgecolor='#444444', label='Inner CV (b)')
    h_out = plt.Line2D([], [], color='#444444', marker='o', markersize=5.0, linestyle='None',
                       markerfacecolor='#444444', markeredgecolor='#444444', label='Unseen test (b)')
    handles = h_a + [h_b1, h_b2, h_in, h_out]
    labels = l_a + ['Hinge ridge (b)', 'L2 logistic (b)', 'Inner CV (b)', 'Unseen test (b)']

    fig.legend(
        handles, labels, loc='lower center', bbox_to_anchor=(0.51, 0.012),
        ncol=4, frameon=False, fontsize=8.0, handlelength=2.0, columnspacing=1.4, labelspacing=0.45
    )

    for ext in ('png', 'pdf', 'svg'):
        p = OUT_DIR / f'fig4_mechanism.{ext}'
        fig.savefig(p, dpi=300 if ext == 'png' else None, facecolor='white')
        print(f'Saved {p}')
    plt.close(fig)


if __name__ == '__main__':
    main()
