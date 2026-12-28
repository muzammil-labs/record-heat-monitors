
import os, sys, pickle, time, numpy as np
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import pilot2_lib as L
def run_cut(panel,ba,Y,steps=3000):
    out=wd+f'/.cache/robust3000_cut/{ba}_{Y}.pkl'
    if os.path.exists(out): return
    os.makedirs(wd+'/.cache/robust3000_cut',exist_ok=True)
    d=L.build(panel,ba); tr=d[(d.year>=Y-3)&(d.year<=Y-1)]; te=d[(d.year==Y)&d.month.between(5,9)]; tmax=tr.temp.max()
    res={'meta':dict(ba=ba,Y=Y,tmax=float(tmax),steps=steps,seed=0),'cut':{}}; t0=time.time()
    for k in (1,2,3,4,5):
        c=tmax-k; trc=tr[tr.dmax<=c]; mk=((te.temp>c)&(te.temp<=tmax)).values; ps=te[mk]
        sub=tr.sample(len(trc),random_state=k); R={'mask':mk,'c':float(c),'demand':ps.demand.values,'delta':ps.temp.values-c,'date':ps.date.values}
        if len(ps):
            for nm,fn in [('mlp',L.fit_mlp),('eng',L.fit_eng)]:
                R[(nm,'cut')]=np.asarray(fn(trc,0,steps)(ps)); R[(nm,'ctrl')]=np.asarray(fn(sub,0,steps)(ps))
        res['cut'][k]=R; print(ba,Y,'cut',k,round(time.time()-t0),'s',flush=True)
    pickle.dump(res,open(out,'wb'))
