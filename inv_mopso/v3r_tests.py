from v3r_run import V3,np
rng=np.random.default_rng(61)
for k in [4,7,16,32,64]:
 x=rng.normal(size=(39,k)); x[1::2]=x[0]
 w=rng.normal(size=k); idx=rng.permutation(len(x))
 z=V3.rowdot(x,w)
 assert np.all(z[1::2]==z[0]) and np.array_equal(z[idx],V3.rowdot(x[idx],w))
 assert V3.auc_1d(z[1::2],np.arange(19)-9.5)==0.5
x=rng.normal(size=(160,25))*np.linspace(.2,3,25)
x-=x.mean(0)
y=rng.normal(size=160);y-=y.mean()
for a,w in zip([.1,.02],V3.solve_path(x,y,np.array([.1,.02]))):
 g=x.T@(y-x@w)/len(y)
 nz=w!=0
 assert np.max(abs(g))<a+1e-6 and np.allclose(g[nz],a*np.sign(w[nz]),atol=1e-6)
blocks={str(i):[(str(i),rng.normal(size=(20,1010)),np.tile([-1.,1.],10))] for i in range(4)}
blocks['0'][0][1][0,3]=np.nan
p=V3.prepare_split(blocks,['0','1','2'],'logreg','rnaseq_znorm')
blocks['3'][0][1][:]=np.nan
q=V3.prepare_split(blocks,['0','1','2'],'logreg','rnaseq_znorm')
assert 3 not in p['feat_mask'] and np.array_equal(p['feat_mask'],q['feat_mask'])
assert np.array_equal(p['x_all'],q['x_all']) and np.array_equal(p['fill'],q['fill'])
assert np.isfinite(q['xform'](blocks['3'][0][1][:,q['feat_mask']])).all()
print('PASS duplicate scores, row order, LASSO optimality, RNA mask and imputation',flush=True)
