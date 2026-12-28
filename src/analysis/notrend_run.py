import os, sys, pickle, time, numpy as np, pandas as pd
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import pilot2_lib as L
DRY=os.environ.get('DRY')=='1'
STEPS=30 if DRY else 3000
SFX='_dry' if DRY else ''

class CDDnt(L.CDD):
    def design(s,d,T0):
        hot=np.maximum(d.temp.values-T0,0); cold=np.maximum(T0-d.temp.values,0); dhot=np.maximum(d.dmax.values-T0,0)
        hw=(d.hour.values*2+(d.dow.values>=5)).astype(int)
        H=np.eye(48)[hw][:,1:]; M=np.eye(13)[d.month.values.astype(int)][:,2:]
        l48=d.dem48.fillna(s.m48).values; l168=d.dem168.fillna(s.m168).values
        return np.column_stack([np.ones(len(d)),hot,cold,dhot,d.rh.values*hot/100,d.hol.values,l48,l168,H,M])
def fit_cdd_nt(tr,seed=0): return CDDnt().fit(tr).predict
FE=[f for f in L.FEATS if f!='trend']
def run(panel,ba,Y):
    out=f'{wd}/.cache/notrend{SFX}/{ba}_{Y}.pkl'
    if os.path.exists(out): return
    os.makedirs(os.path.dirname(out),exist_ok=True)
    L.FEATS[:]=FE
    d=L.build(panel,ba); tr=d[(d.year>=Y-3)&(d.year<=Y-1)]; te=d[(d.year==Y)&d.month.between(5,9)]
    res={'meta':dict(ba=ba,Y=Y,tmax=float(tr.temp.max()),steps=STEPS,seeds=[0,1,2,3,4],feats=list(L.FEATS)),'te':te[['temp','demand','fcst','date']].copy(),'pred':{}}
    t0=time.time()
    for s in range(5):
        res['pred'][('mlp',s)]=np.asarray(L.fit_mlp(tr,s,STEPS)(te)); res['pred'][('eng',s)]=np.asarray(L.fit_eng(tr,s,STEPS)(te))
    for nm,fn in [('lgbm',L.fit_lgbm),('lgbm_lin',L.fit_lgbm_lin),('cdd',fit_cdd_nt)]:
        res['pred'][(nm,0)]=np.asarray(fn(tr)(te))
    pickle.dump(res,open(out,'wb')); print('T',ba,Y,round(time.time()-t0),'s',flush=True)
if __name__=='__main__':
    shard,n=int(sys.argv[1]),int(sys.argv[2])
    jobs=list(L.OPYEARS)
    if DRY: jobs=[('PNM',2021)]
    panel=L.load_panel()
    for i,(ba,Y) in enumerate(jobs):
        if i%n==shard: run(panel,ba,Y)
    print('T shard',shard,'done',flush=True)
