import os, sys, pickle, time, numpy as np, pandas as pd
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import pilot2_lib as L
DRY=os.environ.get('DRY')=='1'
STEPS=30 if DRY else 3000
SFX='_dry' if DRY else ''

FE=list(L.FEATS)
def run_real(panel,ba,Y):
    out=f'{wd}/.cache/cold{SFX}/real_{ba}_{Y}.pkl'
    if os.path.exists(out): return
    os.makedirs(os.path.dirname(out),exist_ok=True)
    d=L.build(panel,ba); tr=d[(d.year>=Y-3)&(d.year<=Y-1)]; te=d[(d.year==Y)&d.month.isin([1,2,12])]
    res={'meta':dict(ba=ba,Y=Y,rmin=float(tr.temp.min()),steps=STEPS,seeds=[0,1,2,3,4]),'te':te[['temp','demand','fcst','date']].copy(),'pred':{}}
    t0=time.time()
    for s in range(5):
        res['pred'][('mlp',s)]=np.asarray(L.fit_mlp(tr,s,STEPS)(te)); res['pred'][('eng',s)]=np.asarray(L.fit_eng(tr,s,STEPS)(te))
    for nm,fn in [('lgbm',L.fit_lgbm),('lgbm_lin',L.fit_lgbm_lin),('cdd',L.fit_cdd)]:
        res['pred'][(nm,0)]=np.asarray(fn(tr)(te))
    pickle.dump(res,open(out,'wb')); print('real',ba,Y,round(time.time()-t0),'s',flush=True)
def run_cut(panel,ba,Y):
    out=f'{wd}/.cache/cold{SFX}/cut_{ba}_{Y}.pkl'
    if os.path.exists(out): return
    os.makedirs(os.path.dirname(out),exist_ok=True)
    d=L.build(panel,ba); d['dmin']=d.groupby('date').temp.transform('min')
    tr=d[(d.year>=Y-3)&(d.year<=Y-1)]; te=d[(d.year==Y)&d.month.isin([1,2,12])]; rmin=tr.temp.min()
    res={'meta':dict(ba=ba,Y=Y,rmin=float(rmin),steps=STEPS,seed=0),'cut':{}}; t0=time.time()
    for k in (1,2,3,4,5):
        c=rmin+k; trc=tr[tr.dmin>=c]; mk=((te.temp>=rmin)&(te.temp<c)).values; ps=te[mk]
        sub=tr.sample(len(trc),random_state=k)
        R={'mask':mk,'c':float(c),'demand':ps.demand.values,'delta':c-ps.temp.values,'date':ps.date.values,'ntrain':len(trc)}
        if len(ps)>0:
            for nm,fn in [('mlp',L.fit_mlp),('eng',L.fit_eng)]:
                R[(nm,'cut')]=np.asarray(fn(trc,0,STEPS)(ps)); R[(nm,'ctrl')]=np.asarray(fn(sub,0,STEPS)(ps))
            for nm,fn in [('lgbm',L.fit_lgbm),('lgbm_lin',L.fit_lgbm_lin),('cdd',L.fit_cdd)]:
                R[(nm,'cut')]=np.asarray(fn(trc)(ps)); R[(nm,'ctrl')]=np.asarray(fn(sub)(ps))
        res['cut'][k]=R; print('cut',ba,Y,k,len(ps),round(time.time()-t0),'s',flush=True)
    pickle.dump(res,open(out,'wb'))
if __name__=='__main__':
    shard,n=int(sys.argv[1]),int(sys.argv[2])
    cand=pd.read_csv(wd+'/.cache/cold_candidates.csv')
    jobs=[('real',r.BA,int(r.Y)) for r in cand.itertuples()]+[('cut',r.BA,int(r.Y)) for r in cand.itertuples() if r.cold_hours>=5]
    if DRY: jobs=[j for j in jobs if (j[1],j[2])==('PNM',2021)]
    panel=L.load_panel()
    for i,(kind,ba,Y) in enumerate(jobs):
        if i%n==shard: (run_real if kind=='real' else run_cut)(panel,ba,Y)
    print('cold shard',shard,'done',flush=True)
