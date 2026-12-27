"""Independent replay verification and statistical summary for Inv-MOPSO v4."""
import csv
import gzip
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scipy.stats import t as td
import v4_run as R4
import v4_engine as V4
import v3r_engine as V3
import stageB_study as SB

P = 'sn_inv_mopso_v4'
FIELDS = ('auroc', 'bal_acc', 'acc', 'k')
OUT_DIR = Path('results/panel')


def csvout(name, rows):
    s = io.StringIO(newline='')
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    (OUT_DIR / name).write_text(s.getvalue(), encoding='utf-8')


def contrast(d):
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    h = td.ppf(0.975, n - 1) * se if n > 1 else 0.0
    p = 2.0 * td.sf(abs(d.mean()) / se, n - 1) if se > 0 else float(abs(d.mean()) < 1e-12)
    return dict(
        delta=float(d.mean()), lower=float(d.mean() - h), upper=float(d.mean() + h),
        wins=int(sum(d > 1e-12)), losses=int(sum(d < -1e-12)), p=float(p), holm='',
    )


def verify_and_collect():
    token, groups, modes = R4.freeze()
    block_rows = []
    audit_rows = []
    manifest = {}
    max_err = 0.0
    auc_changes = 0
    total_replays = 0

    for job in R4.jobs(groups, modes):
        dom, b, model, mode, salt = job
        prep, outer = R4.prepare(job)
        by_arm = defaultdict(list)
        j_err = 0.0
        j_replays = 0
        for s in R4.seeds(job):
            rec = R4.read_seed(job, s, token)
            p_file = R4.path_seed(job, s)
            manifest[str(p_file)] = R4.sha(p_file)
            assert np.array_equal(prep['feat_mask'], rec['mask'])
            for arm, res in rec['arms'].items():
                # Independent replay of predictions from saved panel (testing strict assay-level sparsity!)
                if arm == 'full_all_oracle':
                    rep = V4.evaluate_full_all_oracle(prep, outer)
                else:
                    assert 4 <= res['k'] <= 16 and len(res['panel']) == res['k']
                    rep = V4.evaluate_sn_panel_outer(prep, outer, res['panel'])
                for sg_a, sg_b in zip(res['subgroups'], rep['subgroups'], strict=True):
                    err = float(np.max(np.abs(np.array(sg_a['score']) - np.array(sg_b['score']))))
                    j_err = max(j_err, err)
                    assert err < 1e-9, (job, arm, err)
                    j_replays += 1
                if abs(res['auroc'] - rep['auroc']) > 1e-9:
                    auc_changes += 1
                by_arm[arm].append(res)

        max_err = max(max_err, j_err)
        total_replays += j_replays
        audit_rows.append(dict(
            domain=dom, cohort=b, model=model, seeds=len(R4.seeds(job)),
            replays=j_replays, max_error=j_err, eligible=int(prep['p_eff']),
        ))
        sc = SB.dataset_plan()[int(b)][1] if dom == 'synthetic' else ''
        for arm in R4.ALL_ARMS:
            vals = by_arm[arm]
            assert len(vals) == (1 if arm in R4.STATIC_ARMS else len(R4.seeds(job)))
            block_rows.append(dict(
                domain=dom, cohort=b, model=model, scenario=sc, arm=arm,
                **{f: float(np.mean([v[f] for v in vals])) for f in FIELDS},
            ))

    return token, block_rows, audit_rows, manifest, max_err, auc_changes, total_replays


def summarize(data):
    table = []
    holm_groups = defaultdict(list)
    benchmarks = (
        'prospective19', 'dev12',
        *R4.PROSPECTIVE_DOMS, *R4.DEV_DOMS,
        'signal', 'null_control',
        'compositional_shift', 'reversing_redundant', 'suppressors_shift', 'heterogeneous_mix',
    )
    for bm in benchmarks:
        synth = bm in ('signal', 'null_control', 'compositional_shift', 'reversing_redundant', 'suppressors_shift', 'heterogeneous_mix')
        mdls = ('mixed', 'hinge_ridge', 'logreg') if synth else R4.MODELS
        for mdl in mdls:
            def inc(r):
                if mdl != 'mixed' and r['model'] != mdl:
                    return False
                if bm == 'prospective19':
                    return r['domain'] in R4.PROSPECTIVE_DOMS
                if bm == 'dev12':
                    return r['domain'] in R4.DEV_DOMS
                if not synth:
                    return r['domain'] == bm
                if r['domain'] != 'synthetic':
                    return False
                return r['scenario'] == bm or (bm == 'signal' and r['scenario'] != 'null_control')

            sub = [r for r in data if inc(r)]
            def arr(arm, f='auroc'):
                return np.array([r[f] for r in sub if r['arm'] == arm], dtype=np.float64)

            ordered = sorted(R4.K16_ARMS, key=lambda a: -arr(a).mean()) + ['full_all_oracle']
            for arm in ordered:
                au = arr(arm)
                row = dict(
                    benchmark=bm, model=mdl, n=len(au), arm=arm,
                    **{f: float(arr(arm, f).mean()) for f in FIELDS},
                    worst=float(au.min()),
                    **contrast(arr(P) - au),
                )
                table.append(row)
                if arm in R4.K16_ARMS and arm != P:
                    if bm in ('prospective19', 'dev12'):
                        holm_groups[bm].append(row)
                    elif bm == 'signal' and mdl == 'mixed':
                        holm_groups['signal'].append(row)

    for grp, rows in holm_groups.items():
        h = 0.0
        for i, r in enumerate(sorted(rows, key=lambda x: x['p'])):
            h = min(1.0, max(h, r['p'] * (len(rows) - i)))
            r['holm'] = h
    return table


def main():
    token, block_rows, audit_rows, manifest, max_err, auc_changes, total_replays = verify_and_collect()
    table = summarize(block_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csvout('block_scores.csv', block_rows)
    csvout('comparisons.csv', table)
    csvout('verification.csv', audit_rows)

    receipt = dict(
        freeze=token,
        jobs=len(audit_rows),
        seeds=sum(r['seeds'] for r in audit_rows),
        replays=total_replays,
        auc_changes=auc_changes,
        max_error=max_err,
        files=manifest,
    )
    digest = R4.seal(R4.ROOT / 'verification.json', receipt)
    print(f'Verified {len(audit_rows)} jobs, {receipt["seeds"]} seeds, {total_replays} replays, max_err={max_err:.2e}, auc_changes={auc_changes}')
    print(f'Receipt SHA-256: {digest}\n')

    for bm, mdl in (
        ('signal', 'mixed'), ('null_control', 'mixed'),
        ('prospective19', 'hinge_ridge'), ('prospective19', 'logreg'),
        ('blood_tb_tx', 'hinge_ridge'), ('blood_tb_tx', 'logreg'),
        ('mhd_ibd_16s', 'hinge_ridge'), ('mhd_ibd_16s', 'logreg'),
        ('mhd_crc_16s', 'hinge_ridge'), ('mhd_crc_16s', 'logreg'),
        ('siamcat_uc_wgs', 'hinge_ridge'), ('siamcat_uc_wgs', 'logreg'),
        ('dev12', 'hinge_ridge'), ('dev12', 'logreg'),
    ):
        rows = [r for r in table if r['benchmark'] == bm and r['model'] == mdl]
        k16 = [r for r in rows if r['arm'] != 'full_all_oracle']
        v4 = [r for r in k16 if r['arm'] == P][0]
        rk = [i + 1 for i, r in enumerate(k16) if r['arm'] == P][0]
        best_o = [r for r in k16 if r['arm'] != P][0]
        ora = [r for r in rows if r['arm'] == 'full_all_oracle'][0]
        print(
            f"{bm:15s} {mdl:11s} (n={v4['n']:2d}) | V4={v4['auroc']:.4f} (#{rk}, bal={v4['bal_acc']:.3f}, acc={v4['acc']:.3f}, k={v4['k']:4.1f}) "
            f"| best_k16={best_o['arm']:10s} {best_o['auroc']:.4f} (d={best_o['delta']:+.4f}, p={best_o['p']:.4g}, holm={best_o['holm']}) "
            f"| full_all={ora['auroc']:.4f}"
        )


if __name__ == '__main__':
    main()
