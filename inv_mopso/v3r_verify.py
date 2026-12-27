"""Independent readback, panel refits and private model records for the V3 correction."""
from v3r_run import *
OUT=ROOT/'verified_models'
def metrics(z,y):
    pos=z[y>0];neg=z[y<0]
    return [.5+.5*np.mean(np.sign(pos[:,None]-neg[None,:])),.5*((pos>=0).mean()+(neg<0).mean()),np.mean((z>=0)==(y>0))]
def extract(job):
    dom,b,model,salt=job
    if dom=='synthetic':
        i,sc,rep,_=SB.dataset_plan()[int(b)]
        train,(z,l),_=SB.generate(sc,rep)
        test=[('TARGET',z,l)]
    else:
        blocks=load(dom)
        test=blocks[b]
        train=[(x,y) for a in sorted(blocks) if a!=b for _,x,y in blocks[a]]
    x,y=[np.concatenate(a) for a in zip(*train)]
    fill=None
    if dom.startswith('icb'):
        v=np.where(np.isfinite(x).all(axis=0))[0]
        mask=np.sort(v[x[:,v].std(0).argsort()[-1000:]])
        fill=np.median(x[:,mask],axis=0)
        def transform(t):
            t=np.where(np.isfinite(t),t,fill)
            sd=t.std(1,keepdims=True)
            return (t-t.mean(1,keepdims=True))/np.where(sd>1e-8,sd,1.)
    elif dom=='synthetic':
        mask=np.arange(x.shape[1])
        transform=lambda t:t
    else:
        mask=np.where(((x>0).mean(0)>=.05)&(x.std(0)>1e-12))[0]
        def transform(t):
            t=np.log(np.maximum(t,0)+1.e-6)
            return t-t.mean(1,keepdims=True)
    a=transform(x[:,mask])
    mu=a.mean(0);sd=a.std(0);sd[sd<=1e-12]=1.
    return (a-mu)/sd,y,[(n,(transform(t[:,mask])-mu)/sd,l) for n,t,l in test],mask,fill,mu,sd

def fit(x,y,model):
    if model=='hinge_ridge':
        a=np.column_stack([np.ones(len(y)),np.maximum(x,0),np.minimum(x,0)])
        d=np.eye(a.shape[1])*(.25*len(y));d[0,0]=0.
        return np.linalg.solve(a.T@a+d,a.T@y)
    a=np.column_stack([np.ones(len(y)),x])
    penalty=np.full(a.shape[1],.2*len(y));penalty[0]=0
    w=np.zeros(len(penalty))
    for i in range(35):
        p=1/(1+np.exp(-np.clip(a@w,-20,20)))
        gradient=a.T@(p-(y>0))+penalty*w
        if max(abs(gradient))<1e-10*len(y):return w
        w-=np.linalg.solve((a.T*(p*(1-p)))@a+np.diag(penalty),gradient)
    raise ValueError('Logistic verification did not converge')

def verify(job,token):
    dest=OUT/('__'.join(job[:3])+'.json.gz')
    digests=[sha(path(job,s)) for s in seeds(job)]
    receipt=dest.with_suffix('.sha256')
    if receipt.exists():
        assert sha(dest)==receipt.read_text()
        rec=json.load(gzip.open(dest))
        assert rec['run']==token and rec['digests']==digests and rec['verifier']==sha(Path(__file__))
        return
    x,y,test,mask,fill,mu,sd=extract(job)
    coefs={};rows=[];worst=0.;mismatches=0;replays=0
    for seed in seeds(job):
        r=read(job,seed,token)
        assert np.array_equal(mask,r['mask']) and np.array_equal(fill,r['fill'])
        init=None
        for arm,h in r['history'].items():
            keys={tuple(e[0]) for e in h}
            assert len(keys)==600 and all(4<=len(k)<=32 and tuple(sorted(set(k)))==k and 0<=k[0]<=k[-1]<len(mask) for k in keys)
            if init is None:init=h[:24]
            assert init==h[:24]
            for p,obj,a,st in h:
                assert len(st)==obj[2]==len(p) and abs(obj[1]-(1-min(a)))<1.e-10
            associated={'inv_mopso_v3':['inv_mopso_v3_single'],'nsga2_inv':['nsga2_ens'],'mopso_std':['mopso_std_ens']}
            for variant in [arm]+associated.get(arm,[]):
                assert all(tuple(sorted(k)) in keys for k in r['arms'][variant]['panels'])
        for arm,a in r['arms'].items():
            panels=a['panels']
            assert 1<=len(panels)<=7 and len(set().union(*map(set,panels)))==a['union_k']
            if arm==COMPACT:assert a['union_k']<=16
            keys=[]
            for k in panels:
                key=','.join(map(str,k))
                if key not in coefs:coefs[key]=fit(x[:,k],y,job[2]).tolist()
                keys.append(key)
            vals=[]
            for (name,t,l),sub in zip(test,a['subgroups'],strict=True):
                assert sub['name']==name and np.array_equal(sub['y'],l)
                scores=np.array(sub['score'])
                vals.append(metrics(scores,l))
                pred=[]
                for k,key in zip(panels,keys):
                    w=np.array(coefs[key])
                    z=t[:,k]
                    if job[2]=='hinge_ridge':
                        pred.append(np.column_stack([np.maximum(z,0),np.minimum(z,0)])@w[1:]+w[0])
                    else:pred.append(1/(1+np.exp(-np.clip(z@w[1:]+w[0],-20,20)))-.5)
                avg=np.mean(pred,axis=0)
                err=np.max(abs(avg-scores))
                worst=max(worst,float(err))
                assert err<1.e-5,(job,arm,err)
                mismatches+=int(abs(metrics(avg,l)[0]-vals[-1][0])>1e-9)
                replays+=1
            assert np.allclose(np.mean(vals,0),[a[k] for k in ('auroc','bal_acc','acc')],rtol=0,atol=1.e-12)
            rows.append(dict(seed=seed,arm=arm,keys=keys,**{k:a[k] for k in ('auroc','bal_acc','acc','union_k','mean_k')},fallback=int(arm==COMPACT and r['compact_fallback'])))
    item=dict(run=token,verifier=sha(Path(__file__)),job=list(job),digests=digests,rows=rows,coefs=coefs,mask=mask.tolist(),fill=r['fill'],mean=mu.tolist(),sd=sd.tolist(),missing=sum(r['missing']),max_refit_error=worst,replays=replays,auc_changes=mismatches)
    receipt.write_text(seal(dest,item))
    assert sha(dest)==receipt.read_text() and json.load(gzip.open(dest))==item

if __name__=='__main__':
    token,groups=freeze()
    OUT.mkdir(exist_ok=True)
    plan=list(jobs(groups))
    while plan:
        for job in list(plan):
            if all(path(job,s).with_suffix('.sha256').exists() for s in seeds(job)):
                verify(job,token)
                plan.remove(job)
                print('Verified',job,len(plan),'remaining',flush=True)
        if 'watch' not in sys.argv:break
        if plan:time.sleep(12)
