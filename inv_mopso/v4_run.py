"""Panel selection with one held-out study at a time."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import functools
from importlib.metadata import version
import gzip
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v4_engine as V4
import v4_data as D4
import v3r_engine as V3
import stageB_study as SB

clock = time.perf_counter
ROOT = Path('runs/inv_mopso_v4_prospective')

PROSPECTIVE_DOMS = ('blood_tb_tx', 'mhd_ibd_16s', 'mhd_crc_16s', 'siamcat_uc_wgs')
DEV_DOMS = ('crc_wgs', 'siamcat_cd')
ALL_REAL_DOMS = PROSPECTIVE_DOMS + DEV_DOMS
MODELS = ('hinge_ridge', 'logreg')

STATIC_ARMS = ('full_all_oracle', 'sn_signed', 'sn_bal', 'sn_lasso', 'sn_greedy')
SEEDED_ARMS = ('sn_stab', 'sn_vlpso', 'sn_nsga2', 'sn_inv_mopso_v4')
ALL_ARMS = STATIC_ARMS + SEEDED_ARMS
K16_ARMS = ('sn_signed', 'sn_bal', 'sn_lasso', 'sn_stab', 'sn_greedy', 'sn_vlpso', 'sn_nsga2', 'sn_inv_mopso_v4')
SEARCH_ARMS = ('sn_vlpso', 'sn_nsga2', 'sn_inv_mopso_v4')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def seal(p, obj):
    raw = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()
    if p.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=2, mtime=0)
    tmp = p.with_suffix('.partial')
    with tmp.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    return sha(p)


def sources():
    files = [
        Path('inv_mopso/stageB_study.py'), Path('inv_mopso/v3r_engine.py'),
        Path('inv_mopso/v4_data.py'),
        Path('inv_mopso/v4_engine.py'),
        Path('inv_mopso/v4_tests.py'),
        Path('inv_mopso/v4_run.py'),
        Path('configs/sources.json'),
        Path('runs/inv_mopso_v3_corrected/freeze.json'),
    ]
    return dict(
        hashes={str(f): sha(f) for f in files},
        dependencies={n: version(n) for n in ('scipy','scikit-learn','pyarrow','threadpoolctl','joblib')},
        python=platform.python_version(),
        numpy=np.__version__,
    )


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    p = ROOT / 'freeze.json'
    from v3r_run import freeze as check_reference
    check_reference()
    spec = sources()
    for entry in json.loads(Path('configs/sources.json').read_text()):
        if sha(Path(entry['path'])) != entry['sha256']:
            raise ValueError('Input checksum mismatch: ' + entry['path'])
    if p.exists():
        f = json.loads(p.read_text())
        if spec != f['spec']:
            raise ValueError('Frozen V4 configuration changed!')
        for n, v in f['cache'].items():
            if sha(ROOT / n) != v:
                raise ValueError(f'Cache digest mismatch: {n}')
        return sha(p), f['groups'], f['modes']

    groups, modes, cache = {}, {}, {}
    loaders = {
        'blood_tb_tx': D4.load_blood_tb_tx,
        'mhd_ibd_16s': D4.load_mhd_ibd_16s,
        'mhd_crc_16s': D4.load_mhd_crc_16s,
        'siamcat_uc_wgs': D4.load_siamcat_uc_wgs,
        'crc_wgs': lambda: D4.load_dev_wgs('crc_wgs'),
        'siamcat_cd': lambda: D4.load_dev_wgs('siamcat_cd'),
    }
    for dom in ALL_REAL_DOMS:
        blocks, names, mode = loaders[dom]()
        groups[dom] = sorted(blocks)
        modes[dom] = mode
        tags, xs, ys = [], [], []
        for b in sorted(blocks):
            for sn, z, l in blocks[b]:
                tags.append([b, sn, len(l)])
                xs.append(z); ys.append(l)
        for k, v in [('x', np.concatenate(xs)), ('y', np.concatenate(ys)), ('tags', np.array(tags)), ('names', names)]:
            f = ROOT / f'{dom}_{k}.npy'
            np.save(f, v, allow_pickle=False)
            cache[f.name] = sha(f)
        print(f'Frozen {dom:16s}: {len(blocks)} cohorts, {sum(map(len, ys))} samples, {len(names)} features ({mode})', flush=True)

    return seal(p, dict(spec=spec, groups=groups, modes=modes, cache=cache)), groups, modes


@functools.lru_cache(None)
def load_cached(dom):
    x, y, tags = [np.load(ROOT / f'{dom}_{k}.npy', mmap_mode='r') for k in ('x', 'y', 'tags')]
    blocks = {}
    i = 0
    for b, s, n in tags:
        j = i + int(n)
        blocks.setdefault(str(b), []).append((str(s), x[i:j], y[i:j]))
        i = j
    return blocks


def jobs(groups, modes):
    for mi, model in enumerate(MODELS):
        for di, dom in enumerate(ALL_REAL_DOMS):
            for bi, b in enumerate(groups[dom]):
                yield dom, b, model, modes[dom], di * 1000 + mi * 100 + bi
    for idx, sc, rep, _ in SB.dataset_plan():
        yield 'synthetic', str(idx), MODELS[rep % 2], 'synth_sn', 50000 + idx


def seeds(job):
    return range(1 if job[0] == 'synthetic' else 5)


def path_seed(job, seed):
    return ROOT / f'{job[0]}__{job[1]}__{job[2]}__{seed}.json.gz'


def prepare(job):
    dom, b, model, mode, salt = job
    if dom == 'synthetic':
        idx, sc, rep, _ = SB.dataset_plan()[int(b)]
        src, (z, l), _ = SB.generate(sc, rep)
        rng_sh = np.random.default_rng([999123, idx])
        blocks = {f'C{j}': [(f'C{j}', x + rng_sh.normal(0.0, 2.0, size=(len(x), 1)), y)] for j, (x, y) in enumerate(src)}
        outer = [('TARGET', z + rng_sh.normal(3.0, 2.0, size=(len(z), 1)), l)]
        tr_names = sorted(blocks)
    else:
        blocks = load_cached(dom)
        outer = blocks[b]
        tr_names = [a for a in sorted(blocks) if a != b]
    prep = V4.prepare_v4_split(blocks, tr_names, model, mode)
    return prep, outer


def run_one_seed(prep, outer, salt, seed):
    arms = {}
    if seed == 0:
        arms['full_all_oracle'] = V4.evaluate_full_all_oracle(prep, outer)
        sp_p = V3.static_prune(prep['ranks'], prep['corr'], k=min(16, prep['p_eff']))
        arms['sn_signed'] = V4.evaluate_sn_panel_outer(prep, outer, sp_p)
        bal_p = V4.balanced_signed_panel(prep, k=min(16, prep['p_eff']))
        arms['sn_bal'] = V4.evaluate_sn_panel_outer(prep, outer, bal_p)
        ls_p = V4.run_sn_lasso(prep)
        arms['sn_lasso'] = V4.evaluate_sn_panel_outer(prep, outer, ls_p)
        gr_p = V4.run_sn_greedy(prep)
        arms['sn_greedy'] = V4.evaluate_sn_panel_outer(prep, outer, gr_p)

    ss_p = V4.run_sn_stab_sel(prep, np.random.default_rng([412002, salt, seed]))
    arms['sn_stab'] = V4.evaluate_sn_panel_outer(prep, outer, ss_p)

    init_panels = V4.build_sn_init(prep, np.random.default_rng([411001, salt, seed]))

    tr_vl, vl_p = V4.run_sn_vlpso(prep, init_panels, np.random.default_rng([414004, salt, seed]))
    arms['sn_vlpso'] = V4.evaluate_sn_panel_outer(prep, outer, vl_p)

    tr_ns = V4.run_sn_nsga2(prep, init_panels, np.random.default_rng([415005, salt, seed]))
    ns_p, _ = V4.select_knee_v4(tr_ns.archive, use_fwc=False)
    arms['sn_nsga2'] = V4.evaluate_sn_panel_outer(prep, outer, ns_p)

    tr_v4 = V4.run_sn_inv_mopso_v4(prep, init_panels, np.random.default_rng([417007, salt, seed]))
    v4_p, _ = V4.select_knee_v4(tr_v4.archive, use_fwc=True)
    arms['sn_inv_mopso_v4'] = V4.evaluate_sn_panel_outer(prep, outer, v4_p)

    eval_counts = {}
    for name, tr in zip(SEARCH_ARMS, (tr_vl, tr_ns, tr_v4)):
        assert tr.evals == len(tr.cache) == V4.BUDGET, (name, tr.evals)
        eval_counts[name] = tr.evals
    return dict(arms=arms, eval_counts=eval_counts)


def read_seed(job, seed, token):
    p = path_seed(job, seed)
    if sha(p) != p.with_suffix('.sha256').read_text():
        raise IOError(str(p))
    rec = json.loads(gzip.decompress(p.read_bytes()))
    assert rec['freeze'] == token and rec['job'] == list(job) and rec['seed'] == seed
    return rec


def work(job, token):
    t0 = clock()
    prep = None
    for s in seeds(job):
        p = path_seed(job, s)
        if p.with_suffix('.sha256').exists():
            read_seed(job, s, token)
            continue
        if prep is None:
            prep, outer = prepare(job)
        res = run_one_seed(prep, outer, job[4], s)
        res.update(
            job=list(job), seed=s, freeze=token,
            mask=prep['feat_mask'].tolist(),
            fill=None if prep['fill'] is None else prep['fill'].tolist(),
        )
        dig = seal(p, res)
        p.with_suffix('.sha256').write_text(dig)
        read_seed(job, s, token)
    return job[:3], round(clock() - t0, 1)


def main():
    token, groups, modes = freeze()
    plan = list(jobs(groups, modes))
    print(f'V4 Freeze SHA-256: {token} | Jobs: {len(plan)}', flush=True)
    if 'run' in sys.argv:
        t0 = clock()
        with ProcessPoolExecutor(max_workers=int(os.environ.get('STUDY_WORKERS', '2'))) as pool:
            todo = [pool.submit(work, j, token) for j in plan]
            for i, fut in enumerate(as_completed(todo), 1):
                info = fut.result()
                if i % 10 == 0 or i == len(plan):
                    print(f'  [{i}/{len(plan)}] {info} (elapsed {clock()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
