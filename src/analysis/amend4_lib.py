
import os,glob,pickle,numpy as np,pandas as pd
from scipy.stats import spearmanr
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))
M5=['lgbm','lgbm_lin','cdd','mlp','eng']; M4=['lgbm_lin','cdd','mlp','eng']
NEU=['mlp','eng']
def perr(p,d): return np.abs(np.asarray(p)-np.asarray(d))/np.asarray(d)*100
def pseudo_rows_neural(files_by_seed, kmin=2, key='cut'):
    """long table: BA,Y,k,date,delta, <m>_cut,<m>_ctrl (seed-averaged abs % error) for neural models"""
    rows=[]
    for ba_y in sorted(files_by_seed[0]):
        rs=[pickle.load(open(fs[ba_y],'rb')) for fs in files_by_seed if ba_y in fs]
        r0=rs[0]
        for k,R in r0['cut'].items():
            if k<kmin or len(R['delta'])==0: continue
            df=pd.DataFrame({'BA':r0['meta']['ba'],'Y':r0['meta']['Y'],'k':k,'date':R['date'],'delta':R['delta']})
            for nm in NEU:
                for v in ('cut','ctrl'):
                    df[f'{nm}_{v}']=np.mean([perr(r['cut'][k][(nm,v)],R['demand']) for r in rs],axis=0)
            rows.append(df)
    return pd.concat(rows,ignore_index=True)
def within_rho(a,b):
    if np.nanstd(a)==0 or np.nanstd(b)==0: return np.nan
    return spearmanr(a,b)[0]

from scipy.stats import rankdata
def rho_axis(X,Y):
    """Spearman along last axis for arrays (...,m); NaN if constant"""
    rx=rankdata(X,axis=-1); ry=rankdata(Y,axis=-1)
    rx=rx-rx.mean(-1,keepdims=True); ry=ry-ry.mean(-1,keepdims=True)
    den=np.sqrt((rx**2).sum(-1)*(ry**2).sum(-1))
    with np.errstate(all='ignore'): return (rx*ry).sum(-1)/den
def wmean_mat(codes,ncode,vals,w):
    """per-code weighted mean of vals (n,m) with weights w (B,n) -> (B,ncode,m)"""
    B=w.shape[0]; out=np.zeros((B,ncode,vals.shape[1])); den=np.zeros((B,ncode))
    for c in range(ncode):
        idx=np.where(codes==c)[0]
        if len(idx)==0: out[:,c]=np.nan; den[:,c]=0; continue
        ww=w[:,idx]; s=ww.sum(1)
        with np.errstate(all='ignore'): out[:,c]=(ww@vals[idx])/s[:,None]
        out[s==0,c]=np.nan
    return out
def boot_weights(group_ids,B,rng,within=None):
    """multinomial resampling weights per row: resample unique groups (within each stratum) with replacement.
    group_ids: array of hashable group labels per row; within: stratum label per row or None (resample among all groups)"""
    g=pd.factorize(group_ids)[0]; ng=g.max()+1
    if within is None:
        cnt=rng.multinomial(ng,np.ones(ng)/ng,size=B)
    else:
        st=pd.factorize(within)[0]; gst=np.zeros(ng,int); gst[g]=st
        cnt=np.zeros((B,ng))
        for s in np.unique(st):
            ids=np.where(gst==s)[0]
            cnt[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=B)
    return cnt[:,g]
def transfer_boot(real,pseudo,inr,models,B=2000,seed=0,joint=True,pair2=False):
    """real/pseudo/inr: DataFrames with columns opy, grp (event for real; day for pseudo/inr) and one column per model with errors.
    returns dict of arrays (B,) of mean within-opyear rho for pseudo raw vs real raw, in-range vs real raw."""
    rng=np.random.default_rng(seed)
    opys=sorted(set(real.opy)); oi={o:i for i,o in enumerate(opys)}
    rc=real.opy.map(oi).values; pc=pseudo.opy.map(oi).values; ic=inr.opy.map(oi).values
    wr=boot_weights(real.grp.values,B,rng)   # events resampled across all rows
    if joint:
        wp=boot_weights(pseudo.grp.values,B,rng,within=pseudo.opy.values); wi=boot_weights(inr.grp.values,B,rng,within=inr.opy.values)
    else:
        wp=np.ones((B,len(pseudo))); wi=np.ones((B,len(inr)))
    R=wmean_mat(rc,len(opys),real[models].values,wr); P=wmean_mat(pc,len(opys),pseudo[models].values,wp); I=wmean_mat(ic,len(opys),inr[models].values,wi)
    r1=rho_axis(P,R); r2=rho_axis(I,R)
    return dict(pseudo=np.nanmean(r1,axis=1),inr=np.nanmean(r2,axis=1),diff=np.nanmean(r1-r2,axis=1))
def ci(x): return float(np.nanpercentile(x,2.5)),float(np.nanpercentile(x,97.5))

REGION={'BPAT':'PNW','PGE':'PNW','PACW':'PNW','SCL':'PNW','AZPS':'DSW','SRP':'DSW','NEVP':'DSW','PNM':'DSW','CISO':'CA','ERCO':'TX','DUK':'SE','FPL':'SE'}
EXCL=[('ERCO',pd.Timestamp('2021-02-15').date(),pd.Timestamp('2021-02-18').date()),('DUK',pd.Timestamp('2022-12-24').date(),pd.Timestamp('2022-12-24').date())]
def excluded(ba,dates):
    m=np.zeros(len(dates),bool)
    for b,a,z in EXCL:
        if b==ba: m|=np.array([(a<=d<=z) for d in dates])
    return m
def load_cold_real(cdir,excl):
    rows=[]
    for p in sorted(glob.glob(cdir+'/real_*.pkl')):
        r=pickle.load(open(p,'rb')); m=r['meta']; te=r['te']; d=te.demand.values; rmin=m['rmin']
        e={'op':perr(te.fcst.values,d)}
        for nm in NEU: e[nm]=np.mean([perr(r['pred'][(nm,s)],d) for s in m['seeds']],axis=0)
        for nm in ['lgbm','lgbm_lin','cdd']: e[nm]=perr(r['pred'][(nm,0)],d)
        df=pd.DataFrame(e); df['BA']=m['ba']; df['Y']=m['Y']; df['date']=te.date.values; df['temp']=te.temp.values; df['rmin']=rmin
        df['delta']=rmin-df.temp
        if excl: df=df[~excluded(m['ba'],df.date.values)]
        df=df[df.fcst.notna()] if 'fcst' in df else df
        rows.append(df)
    return pd.concat(rows,ignore_index=True)
def cold_events(rec):
    """event id for record hours: cluster by region, days<=2 apart"""
    rec=rec.copy(); rec['reg']=rec.BA.map(REGION); rec['dd']=pd.to_datetime(rec.date)
    ev=np.zeros(len(rec),int); nxt=0
    for reg,g in rec.groupby('reg'):
        days=pd.DatetimeIndex(np.sort(g.dd.unique())); lab={}; cur=nxt
        for i,dday in enumerate(days):
            if i>0 and (dday-days[i-1]).days>2: cur+=1
            lab[dday]=cur
        nxt=cur+1
        ev[rec.index.get_indexer(g.index)]=g.dd.map(lab).values
    rec['ev']=ev; return rec
def load_cold_pseudo(cdir,excl):
    rows=[]
    for p in sorted(glob.glob(cdir+'/cut_*.pkl')):
        r=pickle.load(open(p,'rb')); m=r['meta']
        for k,R in r['cut'].items():
            if k<2 or len(R['delta'])==0: continue
            df=pd.DataFrame({'BA':m['ba'],'Y':m['Y'],'k':k,'date':R['date'],'delta':R['delta']})
            for nm in NEU+['lgbm','lgbm_lin','cdd']:
                for v in ('cut','ctrl'): df[f'{nm}_{v}']=perr(R[(nm,v)],R['demand'])
            if excl: df=df[~excluded(m['ba'],df.date.values)]
            rows.append(df)
    return pd.concat(rows,ignore_index=True)

def load_heat_full(ddir):
    """real-record and in-range hot hour errors from full-data fits (May-Sep test year)"""
    R=[];I=[]
    for p in sorted(glob.glob(ddir+'/*.pkl')):
        r=pickle.load(open(p,'rb')); m=r['meta']; te=r['te']; d=te.demand.values; tmax=m['tmax']
        e={'op':perr(te.fcst.values,d)}
        for nm in NEU: e[nm]=np.mean([perr(r['pred'][(nm,s)],d) for s in m['seeds']],axis=0)
        for nm in ['lgbm','lgbm_lin','cdd']: e[nm]=perr(r['pred'][(nm,0)],d)
        df=pd.DataFrame(e); df['BA']=m['ba']; df['Y']=m['Y']; df['date']=te.date.values; df['temp']=te.temp.values; df['tmax']=tmax
        df['delta']=df.temp-tmax
        R.append(df[df.delta>0]); I.append(df[(df.delta<=0)&(df.delta>-5)])
    return pd.concat(R,ignore_index=True),pd.concat(I,ignore_index=True)
def table2(R,I,models=('lgbm','lgbm_lin','cdd','mlp','eng','op')):
    rows=[]
    for m in models:
        r=np.nanmean(R[m]); i=np.nanmean(I[m]); rows.append(dict(model=m,real=r,inrange=i,ratio=r/i))
    return pd.DataFrame(rows)

def cold_transfer(cdir,excl,models=M5,B=4000,seed=0,minrec=5):
    CR=load_cold_real(cdir,excl); PSU=load_cold_pseudo(cdir,excl)
    rec=CR[CR.delta>0].reset_index(drop=True); rec=cold_events(rec)
    n=rec.groupby(['BA','Y']).size(); keep=set(n[n>=minrec].index)
    sel=lambda df: df[[ (b,y) in keep for b,y in zip(df.BA,df.Y)]].reset_index(drop=True)
    rec=sel(rec); inr=sel(CR[(CR.delta<=0)&(CR.delta>-5)]); P=sel(PSU); P=P[P.delta.round(6)>=2].reset_index(drop=True)
    for df in (rec,inr,P): df['opy']=df.BA+df.Y.astype(str)
    inr['grp']=inr.opy+inr.date.astype(str); P['grp']=P.opy+P.date.astype(str); rec['grp']=rec.ev
    psr=P.copy()
    for m in models: psr[m]=psr[m+'_cut']
    return rec,inr,P,psr,sorted(keep)
def point_rhos(rec,inr,P,models):
    rows=[]
    for opy,g in P.groupby('opy'):
        re=rec[rec.opy==opy]; ir=inr[inr.opy==opy]
        for m in models: rows.append(dict(opy=opy,m=m,praw=g[m+'_cut'].mean(),pex=(g[m+'_cut']-g[m+'_ctrl']).mean(),rraw=np.nanmean(re[m]),inr=np.nanmean(ir[m]),npseudo=len(g)))
    T=pd.DataFrame(rows); T['ratio']=T.rraw/T.inr
    def wr(x,y,mods):
        r=[within_rho(g[x].values,g[y].values) for _,g in T[T.m.isin(mods)].groupby('opy')]; return np.array(r)
    return T,wr
