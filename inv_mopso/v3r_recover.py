"""Recovery addendum. Apply only to an interrupted fold after the original worker has exited.
Only retry convergence warnings with an increased iteration ceiling and identical tolerance.
Record the original input freeze and the exact additional source hash for affected seeds.
"""
from v3r_run import *
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path
import warnings
original=V3.solve_path
events=[]
def retry(x,y,alphas):
    try:return original(x,y,alphas)
    except ConvergenceWarning as failure:
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            _,w,gap,iterations=lasso_path(np.asfortranarray(x),y,alphas=alphas,
                precompute=False,max_iter=2000000,tol=1e-7,return_n_iter=True)
        assert np.isfinite(w).all() and np.max(gap)<=1e-6
        events.append(dict(reason=str(failure),max_iterations=int(max(iterations)),max_gap=float(max(gap))))
        return w.T
def recover(job,token):
    V3.solve_path=retry
    prep,outer=prepare(job)
    for seed in seeds(job):
        p=path(job,seed)
        if p.with_suffix('.sha256').exists():
            read(job,seed,token)
            continue
        events.clear()
        result=run_split_v3(prep,outer,job[3],seed)
        result.update(job=job,seed=seed,freeze=token,mask=prep['feat_mask'].tolist(),
                      fill=None if prep['fill'] is None else prep['fill'].tolist(),
                      missing=[int((~np.isfinite(x[:,prep['feat_mask']])).sum()) for _,x,y in outer],
                      recovery=dict(addendum=sha(Path(__file__)),retries=events.copy()))
        digest=seal(p,result)
        p.with_suffix('.sha256').write_text(digest)
        read(job,seed,token)
        print('recovered',job,seed,events,flush=True)
if __name__=='__main__':
    token,groups=freeze()
    for job in jobs(groups):
        if '__'.join(job[:3]) in sys.argv[1:]:
            recover(job,token)
