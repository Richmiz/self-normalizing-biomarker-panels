from v3r_verify import *
from scipy.stats import t as td
from collections import defaultdict
import io
P='inv_mopso_v3'
fields=('auroc','bal_acc','acc','union_k','mean_k')
report=Path('results/full_profile')
def csvout(name,rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    (report/name).write_text(stream.getvalue(),encoding='utf8')
def contrast(d):
    n=len(d)
    se=d.std(ddof=1)/np.sqrt(n)
    h=td.ppf(.975,n-1)*se
    p=2*td.sf(abs(d.mean())/se,n-1) if se>0 else float(abs(d.mean())<1e-12)
    return dict(delta=d.mean(),lower=d.mean()-h,upper=d.mean()+h,wins=int(sum(d>1e-12)),losses=int(sum(d< -1e-12)),p=p,holm='')
def summarize(data):
    table=[];groups=defaultdict(list)
    for ds in ('original17','breadth23','crc_wgs','siamcat_cd','icb_melanoma','icb_full','signal','null_control','compositional_shift','reversing_redundant','suppressors_shift','heterogeneous_mix'):
        synth=ds not in DOMS and ds not in ('original17','breadth23')
        for model in (['mixed','logreg','hinge_ridge'] if synth else MODELS):
            def included(r):
                if model!='mixed' and model!=r['model']:return False
                if ds=='original17':return r['domain'] in DOMS[:3]
                if ds=='breadth23':return r['domain'] in [DOMS[0],DOMS[1],DOMS[3]]
                if not synth:return ds==r['domain']
                if r['domain']!='synthetic':return False
                return r['scenario']==ds or (ds=='signal' and r['scenario']!='null_control')
            subset=[r for r in data if included(r)]
            def arr(arm,f='auroc'):return np.array([r[f] for r in subset if r['arm']==arm])
            for arm in [*sorted(V3_ARMS,key=lambda a:-arr(a).mean()),COMPACT]:
                au=arr(arm)
                row=dict(benchmark=ds,model=model,n=len(au),arm=arm,**{f:arr(arm,f).mean() for f in fields},worst=min(au),**contrast(arr(P)-au))
                table.append(row)
                if arm not in (P,COMPACT) and (ds in ('original17','breadth23') or (ds=='signal' and model=='mixed')):
                    groups[ds].append(row)
    for ds,vs in groups.items():
        assert len(vs)==(11 if ds=='signal' else 22)
        h=0
        for i,r in enumerate(sorted(vs,key=lambda r:r['p'])):
            h=min(1,max(h,r['p']*(len(vs)-i)))
            r['holm']=h
    return table
def main():
    token,g=freeze()
    data=[];audit=[];manifest={};fallback=0;recovery=[]
    for job in jobs(g):
        dom,b,model,salt=job
        verify(job,token)
        p=OUT/('__'.join(job[:3])+'.json.gz')
        v=json.load(gzip.open(p))
        manifest[str(p)]=sha(p)
        assert v['verifier']==sha(Path('inv_mopso/v3r_verify.py'))
        for s,d in zip(seeds(job),v['digests'],strict=True):
            q=path(job,s)
            assert q.with_suffix('.sha256').read_text()==d==sha(q)
            manifest[str(q)]=d
            rec=json.load(gzip.open(q))
            if 'recovery' in rec:
                details=rec['recovery']
                assert details['addendum']==sha(Path('inv_mopso/v3r_recover.py'))
                recovery.append(dict(file=str(q),**details))
        audit.append(dict(domain=dom,cohort=b,model=model,seeds=len(v['digests']),panels_refitted=len(v['coefs']),prediction_groups=v['replays'],auc_changes=v['auc_changes'],max_error=v['max_refit_error'],missing=v['missing'],eligible=len(v['mask'])))
        fallback+=sum(r['fallback'] for r in v['rows'])
        for a in [*V3_ARMS,COMPACT]:
            rows=[r for r in v['rows'] if a==r['arm']]
            assert len(rows)==(1 if a in V3_ARMS[:3] else len(seeds(job)))
            data.append(dict(domain=dom,cohort=b,model=model,scenario=SB.dataset_plan()[int(b)][1] if dom=='synthetic' else '',arm=a,**{f:np.mean([r[f] for r in rows]) for f in fields}))
    assert len(data)==148*13 and len(manifest)==520
    table=summarize(data)
    report.mkdir(exist_ok=True,parents=True)
    csvout('block_scores.csv',data)
    csvout('comparisons.csv',table)
    csvout('verification.csv',audit)
    for p in [*report.glob('*.csv'),Path(__file__),ROOT/'freeze.json',Path('inv_mopso/v3r_tests.py'),Path('inv_mopso/v3r_isolation.py'),Path('inv_mopso/v3r_recover.py')]:
        manifest[str(p)]=sha(p)
    receipt=dict(freeze=token,recovery=recovery,files=manifest,compact_fallback=fallback,seeds=sum(r['seeds'] for r in audit),predictions=sum(r['prediction_groups'] for r in audit),refits=sum(r['panels_refitted'] for r in audit),auc_changes=sum(r['auc_changes'] for r in audit),max_error=max(r['max_error'] for r in audit))
    manifest_file=ROOT/'verification.json'
    digest=seal(manifest_file,receipt)
    assert sha(manifest_file)==digest and json.loads(manifest_file.read_text())==receipt
    assert all(sha(Path(k))==v for k,v in manifest.items())
    print({k:v for k,v in receipt.items() if k!='files'})
    print('Receipt',digest)
    for r in table:
        if r['arm']==P and r['benchmark'] in (*DOMS,'original17','breadth23','signal','null_control'):
            print(r['benchmark'],r['model'],*[round(r[k],5) for k in fields])
if __name__=='__main__':main()
