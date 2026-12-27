import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3r_engine as V3
import stageC_crc as CRC
import stageC2_run as C2
import stageB_study as SB
import sota_comparators as SOTA

clock = time.perf_counter
V3_ARMS = (
    'all_features', 'signed_prune', 'lasso_loco', 'stab_sel',
    'local_worst_corr', 'vlpso', 'nsga2_inv', 'nsga2_ens',
    'mopso_std', 'mopso_std_ens', 'inv_mopso_v3_single', 'inv_mopso_v3',
)
MELANOMA_COHORTS = ('Gide', 'Hugo', 'Nathanson', 'Riaz', 'Van_Allen')

import csv,hashlib,zipfile,gzip,platform,functools
from concurrent.futures import ProcessPoolExecutor,as_completed
from importlib.metadata import version
ROOT=Path('runs/inv_mopso_v3_corrected')
DOMS=('crc_wgs','siamcat_cd','icb_melanoma','icb_full')
MODELS=('hinge_ridge','logreg')
COMPACT='v3_cap16'
SEARCH=['local_worst_corr','vlpso','nsga2_inv','mopso_std','inv_mopso_v3']
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def seal(p,obj):
    raw=json.dumps(obj,allow_nan=False,separators=(',',':')).encode()
    if p.suffix=='.gz':raw=gzip.compress(raw,compresslevel=2,mtime=0)
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if tmp.read_bytes()!=raw:raise IOError(tmp)
    tmp.replace(p)
    return sha(p)
def sources():
    files=[Path('inv_mopso')/n for n in ['v3r_run.py','v3r_engine.py','stageC_crc.py','stageC2_run.py','stageB_study.py','sota_comparators.py']]
    files += [Path('configs/sources.json'),Path('inv_mopso/v3r_recover.py')]
    files += [Path('data')/n for n in ['Relab.all.samples.tsv','audit/review.csv','stageC2/siamcat_cd/metadata.zip','stageC2/siamcat_cd/motus.zip','stageC2/icb_rnaseq/merged_metadata.tsv','stageC2/icb_rnaseq/merged_expr.tsv']]
    return dict(hashes={str(f):sha(f) for f in files},python=platform.python_version(),numpy=np.__version__,dependencies={n:version(n) for n in ['scikit-learn','scipy','threadpoolctl','joblib','narwhals','cloudpickle']})
def load_icb_rnaseq():
    meta_path = Path('data/stageC2/icb_rnaseq/merged_metadata.tsv')
    expr_path = Path('data/stageC2/icb_rnaseq/merged_expr.tsv')
    lines = meta_path.read_text(encoding='utf-8', errors='replace').splitlines()
    hdr = ['sample_key'] + [h.strip('"') for h in lines[0].split('\t')]
    meta_by_study = {}
    for l in lines[1:]:
        parts = [p.strip('"') for p in l.split('\t')]
        r = dict(zip(hdr, parts))
        if r['response'] not in ('R', 'NR') or r['rna'] in ('NA', ''):
            continue
        st = r['study']
        blk = 'Limagne' if st in ('Limagne1', 'Limagne2') else st
        meta_by_study.setdefault(blk, []).append((r['sample_key'], st, 1.0 if r['response'] == 'R' else -1.0))

    # Reuse the previously identified study list and response count eligibility.
    full_tx_studies = {
        'Braun', 'Gide', 'Hugo', 'Jung', 'Kim', 'Limagne',
        'Miao1', 'Nathanson', 'Riaz', 'VanDenEnde', 'Van_Allen',
    }
    eligible = {}
    for blk, items in sorted(meta_by_study.items()):
        if blk not in full_tx_studies:
            continue
        n_pos = sum(1 for _, _, y in items if y > 0)
        n_neg = sum(1 for _, _, y in items if y < 0)
        if n_pos >= 8 and n_neg >= 8:
            eligible[blk] = items

    wanted = {sk: (blk, st, y) for blk, items in eligible.items() for sk, st, y in items}
    with expr_path.open('r', encoding='utf-8', errors='replace') as f:
        ehdr = [h.strip('"') for h in f.readline().rstrip('\n').split('\t')]
        # Detect if row-name header is missing (len(parts) == len(ehdr) + 1)
        pos_after_hdr = f.tell()
        first_parts = f.readline().rstrip('\n').split('\t')
        offset = 1 if len(first_parts) == len(ehdr) + 1 else 0
        f.seek(pos_after_hdr)

        sample_names = ehdr if offset == 1 else ehdr[1:]
        kept_pos = [(i, sn) for i, sn in enumerate(sample_names) if sn in wanted]
        kept_cols = [i + 1 for i, _ in kept_pos]
        kept_ids = [sn for _, sn in kept_pos]

        genes = []
        mat_rows = []
        for line in f:
            parts = line.rstrip('\n').split('\t')
            g = parts[0].strip('"')
            row_vals = []
            genes.append(g)
            mat_rows.append([float(parts[c]) if parts[c] not in ('NA','','NaN','nan','-Inf','Inf') else np.nan for c in kept_cols])
    assert len(kept_ids)==len(wanted)==len(set(kept_ids))==509
    mat=np.array(mat_rows,dtype=float).T
    # Keep the supplied log expression scale. No global eligibility or scale decisions.
    blocks = {}
    for blk in sorted(eligible.keys()):
        sub_names = sorted({wanted[sid][1] for sid in kept_ids if wanted[sid][0] == blk})
        subs = []
        for sn in sub_names:
            idxs = [i for i, sid in enumerate(kept_ids) if wanted[sid][0] == blk and wanted[sid][1] == sn]
            if len(idxs) > 0:
                y = np.array([wanted[kept_ids[i]][2] for i in idxs], dtype=np.float64)
                if (y > 0).sum() >= 3 and (y < 0).sum() >= 3:
                    subs.append((sn, mat[idxs], y))
        if subs:
            blocks[blk] = subs

    return blocks, np.array(genes), 'rnaseq'


def run_split_v3(prep, outer_subs, seed_salt, seed):
    p_eff = prep['p_eff']
    res_by_arm = {a: [] for a in V3_ARMS}

    if seed == 0:
        af = V3.evaluate_panel_ensemble(prep, outer_subs, [np.arange(p_eff, dtype=np.int32)])
        res_by_arm['all_features'].append(af)

        sp_p = V3.static_prune(prep['ranks'], prep['corr'], k=min(16, p_eff))
        res_by_arm['signed_prune'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [sp_p]))

        ls_p, _ = V3.run_lasso_loco_v3(prep, clock())
        res_by_arm['lasso_loco'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [ls_p]))

    if seed>=0:
        init_panels = V3.build_initial_panels(prep, np.random.default_rng([311001, seed_salt, seed]))

        ss_p, _ = V3.run_stab_sel_v3(prep, np.random.default_rng([312002, seed_salt, seed]), clock())
        res_by_arm['stab_sel'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [ss_p]))

        tr_lw = V3.run_local_worst_corr_v3(prep, init_panels, np.random.default_rng([313003, seed_salt, seed]), clock())
        res_by_arm['local_worst_corr'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [tr_lw.best_worst[1]]))

        tr_vl, vl_p = SOTA.run_vlpso(V3, prep, init_panels, np.random.default_rng([314004, seed_salt, seed]), clock())
        res_by_arm['vlpso'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [vl_p]))

        tr_ns = V3.run_nsga2_v3(prep, init_panels, np.random.default_rng([315005, seed_salt, seed]), clock())
        ns_p, _ = tr_ns.archive.select_knee(use_fwc=False)
        ns_ens = tr_ns.archive.select_diverse_ensemble(e_size=V3.E_ENS, use_fwc=False)
        res_by_arm['nsga2_inv'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [ns_p]))
        res_by_arm['nsga2_ens'].append(V3.evaluate_panel_ensemble(prep, outer_subs, ns_ens))

        tr_ms = V3.run_mopso_v3(prep, init_panels, np.random.default_rng([316006, seed_salt, seed]), use_fwc=False, use_corr=False, start_time=clock())
        ms_p, _ = tr_ms.archive.select_knee(use_fwc=False)
        ms_ens = tr_ms.archive.select_diverse_ensemble(e_size=V3.E_ENS, use_fwc=False)
        res_by_arm['mopso_std'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [ms_p]))
        res_by_arm['mopso_std_ens'].append(V3.evaluate_panel_ensemble(prep, outer_subs, ms_ens))

        tr_v3 = V3.run_mopso_v3(prep, init_panels, np.random.default_rng([317007, seed_salt, seed]), use_fwc=True, use_corr=True, start_time=clock())
        v3_p, _ = tr_v3.archive.select_knee(use_fwc=True)
        v3_ens = tr_v3.archive.select_diverse_ensemble(e_size=V3.E_ENS, use_fwc=True)
        res_by_arm['inv_mopso_v3_single'].append(V3.evaluate_panel_ensemble(prep, outer_subs, [v3_p]))
        res_by_arm['inv_mopso_v3'].append(V3.evaluate_panel_ensemble(prep, outer_subs, v3_ens))

    # Same search archive, one training-selected panel with at most 16 inputs.
    dist,arr=tr_v3.archive._knee_scores(True)
    eligible=[i for i in np.lexsort((arr[:,2],arr[:,0],arr[:,1],dist)) if arr[i,2]<=16]
    cap=tr_v3.archive.panels[eligible[0]] if eligible else V3.static_prune(prep['ranks'],prep['corr'],16)
    arms={a:v[0] for a,v in res_by_arm.items() if v}
    arms[COMPACT]=V3.evaluate_panel_ensemble(prep,outer_subs,[cap])
    history={}
    for arm,tr in zip(SEARCH,[tr_lw,tr_vl,tr_ns,tr_ms,tr_v3]):
        assert tr.evals==len(tr.cache)==600,(arm,tr.evals)
        history[arm]=[[np.frombuffer(k,np.int32).tolist(),obj.tolist(),auc.tolist(),stab.tolist()] for k,(obj,auc,stab) in tr.cache.items()]
    return dict(arms=arms,history=history,compact_fallback=not eligible)

def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    p=ROOT/'freeze.json'
    spec=sources()
    if p.exists():
        f=json.loads(p.read_text())
        if spec!=f['spec']:raise ValueError('Configuration changed')
        for n,v in f['cache'].items():
            if sha(ROOT/n)!=v:raise ValueError(n)
        return sha(p),f['groups']
    groups={}; cache={}
    for dom in ['crc_wgs','siamcat_cd','icb_full']:
        if dom=='crc_wgs':blocks,names=CRC.load_crc_blocks()
        elif dom=='siamcat_cd':blocks,names,_=C2.load_siamcat_cd()
        else:blocks,names,_=load_icb_rnaseq()
        groups[dom]=sorted(blocks)
        tags=[]; x=[]; y=[]
        for b in sorted(blocks):
            for sn,z,l in blocks[b]:
                tags.append([b,sn,len(l)])
                x.append(z); y.append(l)
        assert sum(map(len,y))=={'crc_wgs':1175,'siamcat_cd':669,'icb_full':509}[dom]
        for k,v in [('x',np.concatenate(x)),('y',np.concatenate(y)),('tags',np.array(tags)),('names',names)]:
            file=ROOT/(dom+'_'+k+'.npy')
            np.save(file,v,allow_pickle=False)
            assert np.array_equal(np.load(file),v,equal_nan=True) if k=='x' else np.array_equal(np.load(file),v)
            cache[file.name]=sha(file)
    groups['icb_melanoma']=sorted(MELANOMA_COHORTS)
    assert [len(groups[d]) for d in DOMS]==[7,5,5,11]
    return seal(p,dict(spec=spec,groups=groups,cache=cache)),groups

@functools.lru_cache(None)
def load(dom):
    prefix='icb_full' if dom.startswith('icb') else dom
    x,y,tags=[np.load(ROOT/(prefix+'_'+k+'.npy'),mmap_mode='r') for k in ('x','y','tags')]
    blocks={};i=0
    for b,s,n in tags:
        j=i+int(n)
        if dom!='icb_melanoma' or b in MELANOMA_COHORTS:
            blocks.setdefault(str(b),[]).append((str(s),x[i:j],y[i:j]))
        i=j
    return blocks

def jobs(groups):
    for mi,model in enumerate(MODELS):
        for dom in DOMS:
            for bi,b in enumerate(groups[dom]):
                yield dom,b,model,DOMS.index(dom)*1000+mi*100+bi
    for i,sc,rep,_ in SB.dataset_plan():
        yield 'synthetic',str(i),MODELS[rep%2],50000+i

def prepare(job):
    dom,b,model,salt=job
    if dom=='synthetic':
        i,sc,rep,_=SB.dataset_plan()[int(b)]
        src,(z,l),_=SB.generate(sc,rep)
        blocks={f'C{j}':[(f'C{j}',x,y)] for j,(x,y) in enumerate(src)}
        outer=[('TARGET',z,l)]
        mode='synthetic'
    else:
        blocks=load(dom); outer=blocks[b]
        mode='rnaseq_znorm' if dom.startswith('icb') else 'microbiome_clr'
    prep=V3.prepare_split(blocks,[a for a in blocks if a!=b],model,mode)
    return prep,outer

def path(job,seed):
    return ROOT/('__'.join(job[:3])+f'__{seed}.json.gz')
def seeds(job):return range(1 if job[0]=='synthetic' else 5)
def read(job,seed,token):
    p=path(job,seed)
    if sha(p)!=p.with_suffix('.sha256').read_text():raise IOError(str(p))
    rec=json.loads(gzip.decompress(p.read_bytes()))
    assert rec['freeze']==token and rec['job']==list(job) and rec['seed']==seed
    assert set(rec['arms'])==set(V3_ARMS[3 if seed else 0:])|{COMPACT}
    assert set(rec['history'])==set(SEARCH) and all(len(a)==600 for a in rec['history'].values())
    return rec
def work(job,token):
    start=clock()
    prep=None
    for seed in seeds(job):
        p=path(job,seed)
        if p.with_suffix('.sha256').exists():
            read(job,seed,token)
            continue
        if prep is None:prep,outer=prepare(job)
        result=run_split_v3(prep,outer,job[3],seed)
        result.update(job=job,seed=seed,freeze=token,mask=prep['feat_mask'].tolist(),
                      fill=None if prep['fill'] is None else prep['fill'].tolist(),
                      missing=[int((~np.isfinite(x[:,prep['feat_mask']])).sum()) for _,x,y in outer])
        digest=seal(p,result)
        p.with_suffix('.sha256').write_text(digest)
        read(job,seed,token)
    return job,round(clock()-start,1)
if __name__=='__main__':
    token,groups=freeze()
    plan=list(jobs(groups))
    print(token,len(plan),flush=True)
    if 'run' in sys.argv:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('STUDY_WORKERS', '2'))) as pool:
            todo=[pool.submit(work,j,token) for j in plan]
            for i,f in enumerate(as_completed(todo)):
                print(i+1,f.result(),flush=True)
