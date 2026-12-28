import os, sys, pickle, time, numpy as np, pandas as pd
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import pilot2_lib as L
DRY=os.environ.get('DRY')=='1'
STEPS=30 if DRY else 3000
SFX='_dry' if DRY else ''

def run(panel,ba,Y,s):
    out=f'{wd}/.cache/robust3000_cut_s{s}{SFX}/{ba}_{Y}.pkl'
    if os.path.exists(out): return
    os.makedirs(os.path.dirname(out),exist_ok=True)
    d=L.build(panel,ba); tr=d[(d.year>=Y-3)&(d.year<=Y-1)]; te=d[(d.year==Y)&d.month.between(5,9)]; tmax=tr.temp.max()
    res={'meta':dict(ba=ba,Y=Y,tmax=float(tmax),steps=STEPS,seed=s),'cut':{}}; t0=time.time()
    for k in (2,3,4,5):
        c=tmax-k; trc=tr[tr.dmax<=c]; mk=((te.temp>c)&(te.temp<=tmax)).values; ps=te[mk]
        sub=tr.sample(len(trc),random_state=k); R={'mask':mk,'c':float(c),'demand':ps.demand.values,'delta':ps.temp.values-c,'date':ps.date.values}
        if len(ps):
            for nm,fn in [('mlp',L.fit_mlp),('eng',L.fit_eng)]:
                R[(nm,'cut')]=np.asarray(fn(trc,s,STEPS)(ps)); R[(nm,'ctrl')]=np.asarray(fn(sub,s,STEPS)(ps))
        res['cut'][k]=R; print('S',s,ba,Y,k,round(time.time()-t0),'s',flush=True)
    pickle.dump(res,open(out,'wb'))
if __name__=='__main__':
    shard,n=int(sys.argv[1]),int(sys.argv[2])
    jobs=[(ba,Y,s) for (ba,Y) in L.OPYEARS for s in (1,2)]
    if DRY: jobs=[('PNM',2021,1),('PNM',2021,2)]
    panel=L.load_panel()
    for i,(ba,Y,s) in enumerate(jobs):
        if i%n==shard: run(panel,ba,Y,s)
    print('S shard',shard,'done',flush=True)
