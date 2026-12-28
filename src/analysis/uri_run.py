import os,sys,glob,pickle,datetime as dt,numpy as np,pandas as pd
from scipy.stats import spearmanr
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import amend4_lib as A
M5=A.M5; MOD=['lgbm','lgbm_lin','cdd','mlp','eng','op']
est=pd.read_pickle(wd+'/.cache/ercot_est.pkl'); shed=pd.read_pickle(wd+'/.cache/ercot_shed.pkl')
SENT=dt.date(1999,1,1)
src=wd+'/.cache/cold'; dst=wd+'/.cache/cold_uri'
for p in glob.glob(src+'/*.pkl'):
    q=dst+'/'+os.path.basename(p)
    if 'ERCO_2021' in p: continue
    if not os.path.exists(q): os.symlink(p,q)
d0,d1=dt.date(2021,2,15),dt.date(2021,2,18)
real=pickle.load(open(src+'/real_ERCO_2021.pkl','rb')); te=real['te'].copy()
inwin=((te.date>=d0)&(te.date<=d1)).values
loc=te.index-pd.Timedelta(hours=6)             # hour-ending UTC -> hour-ending Central (CST)
e=est.reindex(loc).values                       # ERCOT estimate aligned to each row
cov=inwin & ~np.isnan(e); unc=inwin & np.isnan(e)
# hourly mean shed, hour-ending local
sh=shed.copy(); sh.index=sh.index+pd.Timedelta(minutes=0)
he=sh.resample('1h',closed='right',label='right').mean().reindex(loc).values
ratio=np.nanmedian(e[cov]/(te.demand.values[cov]+he[cov]))
print('window rows',inwin.sum(),'replaced',cov.sum(),'uncovered (stay excluded)',unc.sum(),'median est/(EIA+shed)',round(ratio,3))
old=te.demand.values.copy(); newd=old.copy(); newd[cov]=e[cov]
te['demand']=newd; te.loc[unc,'date']=SENT
real['te']=te; pickle.dump(real,open(dst+'/real_ERCO_2021.pkl','wb'))
cut=pickle.load(open(src+'/cut_ERCO_2021.pkl','rb'))
for k,R in cut['cut'].items():
    mk=R['mask']
    if mk.sum()==0: continue
    R['demand']=newd[mk]; dd=np.array(R['date'],dtype=object); dd[unc[mk]]=SENT; R['date']=dd
pickle.dump(cut,open(dst+'/cut_ERCO_2021.pkl','wb'))
# exclusion: DUK window stays; ERCO only the uncovered sentinel
A.EXCL=[('ERCO',SENT,SENT),A.EXCL[1]]
w=wd
def c1(cdir,B=4000,seed=0):
    CR=A.load_cold_real(cdir,True)
    rec=CR[CR.delta>0].reset_index(drop=True); inr=CR[(CR.delta<=0)&(CR.delta>-5)]
    rec=A.cold_events(rec); rng=np.random.default_rng(seed); wts=A.boot_weights(rec.ev.values,B,rng); out={}
    for m in MOD:
        v=rec[m].values; ok=~np.isnan(v); pt=np.nanmean(v); bs=(wts[:,ok]@v[ok])/wts[:,ok].sum(1)
        out[m]=(pt,np.nanmean(inr[m]),pt/np.nanmean(inr[m]),A.ci(bs),A.ci(bs/np.nanmean(inr[m])),bs)
    d=out['mlp'][5]-out['lgbm'][5]
    return CR,rec,inr,out,(out['mlp'][0]-out['lgbm'][0],A.ci(d),(d<0).mean())
def perhour_boot(rec,inr,models,B=4000,seed=0):
    rec=rec.reset_index(drop=True); im=inr.groupby(['BA','Y'])[models].mean()
    rng=np.random.default_rng(seed); wts=A.boot_weights(rec.ev.values,B,rng); out={}
    for m in models:
        r=rec[m].values/np.array([im.loc[(b,y),m] for b,y in zip(rec.BA,rec.Y)]); ok=~np.isnan(r)
        bs=(wts[:,ok]@r[ok])/wts[:,ok].sum(1); out[m]=(np.nanmean(r),)+A.ci(bs)
    return out
def cold_c23(cdir,B=4000,seed=0):
    rec,inr,P,psr,keep=A.cold_transfer(cdir,True)
    out={'opys':keep,'n_rec':rec.groupby('opy').size().to_dict()}
    for tag,mods in (('5',M5),('4',['lgbm_lin','cdd','mlp','eng'])):
        T,wr=A.point_rhos(rec,inr,P,mods)
        r1=wr('praw','rraw',mods); r2=wr('pex','ratio',mods); rb=wr('inr','rraw',mods)
        sel=T[T.m.isin(mods)]; pooled1=spearmanr(sel.praw,sel.rraw)[0]; pooled2=spearmanr(sel.pex,sel.ratio)[0]
        res={}
        for joint in (False,True):
            o=A.transfer_boot(rec,psr,inr,mods,B=B,seed=seed,joint=joint); res['joint' if joint else 'fixed']={k:A.ci(v) for k,v in o.items()}
        opys=sorted(set(rec.opy)); oi={o:i for i,o in enumerate(opys)}
        rng=np.random.default_rng(seed+1); wr_=A.boot_weights(rec.grp.values,B,rng)
        R=A.wmean_mat(rec.opy.map(oi).values,len(opys),rec[mods].values,wr_)
        inrm=np.array([[np.nanmean(inr[inr.opy==o][m]) for m in mods] for o in opys])
        EX=np.array([[(P[P.opy==o][m+'_cut']-P[P.opy==o][m+'_ctrl']).mean() for m in mods] for o in opys])
        r2b=np.nanmean(A.rho_axis(np.broadcast_to(EX,R.shape),R/inrm[None]),axis=1)
        rng=np.random.default_rng(seed); wr0=A.boot_weights(rec.grp.values,B,rng)
        R0=A.wmean_mat(rec.opy.map(oi).values,len(opys),rec[mods].values,wr0)
        PM=np.array([[P[P.opy==o][m+'_cut'].mean() for m in mods] for o in opys])
        r1b=np.nanmean(A.rho_axis(np.broadcast_to(PM,R0.shape),R0),axis=1); r2c=np.nanmean(A.rho_axis(np.broadcast_to(EX,R0.shape),R0/inrm[None]),axis=1)
        out[tag]=dict(p1=np.nanmean(r1),p1_each=dict(zip(sorted(set(T.opy)),np.round(r1,2))),p2=np.nanmean(r2),inr=np.nanmean(rb),n_ge07=int((r1>=.7).sum()),pooled1=pooled1,pooled2=pooled2,
                      ci=res,p2_ci=A.ci(r2b),diff12=np.nanmean(r1)-np.nanmean(r2),diff12_ci=A.ci(r1b-r2c),diffbase=np.nanmean(r1)-np.nanmean(rb))
    return out
ROWS=[]
def add(sec,item,model,value,lo=np.nan,hi=np.nan,n=np.nan,note=''): ROWS.append(dict(section=sec,item=item,model=model,value=value,lo=lo,hi=hi,n_units=n,note=note))
tag='Uri sensitivity (ERCOT estimate, ERCO 2021 included)'
add('U_uri',tag+': Uri window rows / replaced / left excluded','all',int(inwin.sum()),n=int(cov.sum()),note=f'{int(unc.sum())} row(s) outside ERCOT file stay excluded; hour-ending Central, UTC=local+6h')
add('U_uri',tag+': scale ratio (rule 3 not applicable; estimate used unscaled)','all',np.nan,note='file has no actual-load column')
add('U_uri',tag+': exploratory median estimate / (EIA demand + hourly mean LOAD SHED MW)','all',float(ratio),n=int(cov.sum()))
CR,rec,inr,out,dd=c1(dst)
er=rec[(rec.BA=='ERCO')&(rec.Y==2021)]
add('U_uri',tag+': ERCO 2021 record hours / >2C past / events','all',len(er),n=int((er.delta>2).sum()),note=f'{er.ev.nunique()} events in ERCO 2021; sample total {len(rec)} record hours, {rec.ev.nunique()} events, {len(inr)} in-range hours, {(rec.delta>2).sum()} hours >2C')
print('record hours',len(rec),'events',rec.ev.nunique(),'ERCO21',len(er),(er.delta>2).sum(),er.ev.nunique(),'max delta',er.delta.max())
ph=perhour_boot(rec,inr,MOD)
for m in MOD:
    add('U_uri',tag+': cold-record error % (pooled hours)',m,out[m][0],*out[m][3],len(rec),'95% bootstrap over weather events')
    add('U_uri',tag+': in-range cold error %',m,out[m][1])
    add('U_uri',tag+': per-hour ratio',m,ph[m][0],ph[m][1],ph[m][2],len(rec),'95% bootstrap over weather events')
    print(m,'rec %.2f inr %.2f ratio(ph) %.2f [%.2f,%.2f]'%(out[m][0],out[m][1],ph[m][0],ph[m][1],ph[m][2]))
add('U_uri',tag+': L2 net minus LightGBM record error','all',dd[0],dd[1][0],dd[1][1],len(rec),f'share below 0 = {dd[2]:.3f}')
print('mlp-lgbm',dd[0],dd[1])
o=cold_c23(dst); print('op-years',o['opys'],o['n_rec'])
for tg in ('5','4'):
    d=o[tg]; lab='5 models' if tg=='5' else '4 models (LightGBM excluded)'
    add('U_uri',f'{tag}: {lab}: mean within-op-year rho pseudo raw vs real raw','all',d['p1'],*d['ci']['fixed']['pseudo'],len(o['opys']),'event bootstrap')
    add('U_uri',f'{tag}: {lab}: mean within-op-year rho in-range vs real raw','all',d['inr'],*d['ci']['fixed']['inr'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: difference (event bootstrap)','all',d['diffbase'],*d['ci']['fixed']['diff'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: joint bootstrap pseudo','all',d['p1'],*d['ci']['joint']['pseudo'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: joint bootstrap in-range','all',d['inr'],*d['ci']['joint']['inr'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: joint bootstrap difference','all',d['diffbase'],*d['ci']['joint']['diff'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: op-years with within rho >= 0.7','all',d['n_ge07'],n=len(o['opys']))
    add('U_uri',f'{tag}: {lab}: pooled rho pairing 1','all',d['pooled1'])
    add('U_uri',f'{tag}: {lab}: mean within-op-year rho pairing 2','all',d['p2'],*d['p2_ci'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: pairing 1 minus pairing 2','all',d['diff12'],*d['diff12_ci'],len(o['opys']))
    add('U_uri',f'{tag}: {lab}: pooled rho pairing 2','all',d['pooled2'])
    print(tg,'p1 %.3f inr %.3f diff %.3f fixedCI %s jointCI %s ge07 %d p2 %.3f diff12 %.3f %s'%(d['p1'],d['inr'],d['diffbase'],tuple(round(x,2) for x in d['ci']['fixed']['diff']),tuple(round(x,2) for x in d['ci']['joint']['diff']),d['n_ge07'],d['p2'],d['diff12'],tuple(round(x,2) for x in d['diff12_ci'])))
print(o['5']['p1_each'])
for k,v in o['n_rec'].items(): add('U_uri_units',tag+': record hours in operator-year',k,v)
for k,v in o['5']['p1_each'].items(): add('U_uri_units',tag+': within rho (5 models)',k,float(v))
pd.DataFrame(ROWS).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'paper1_numbers_amend5.csv'),index=False)
# --- check added on review: level gap after rotating outages ended ---
locd=real['te'].copy(); locd.index=locd.index-pd.Timedelta(hours=6)
hs=shed.resample('1h',closed='right',label='right').mean()
G=pd.DataFrame({'eia':pd.Series(old,index=locd.index),'est':est,'shed':hs}).loc['2021-02-18 12:00':'2021-02-20 00:00']
G=G[G.shed.fillna(0)==0].dropna(subset=['eia','est'])
gap=float(np.median((G.est/G.eia-1)*100))
U=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'paper1_numbers_amend5.csv'))
U=U[~U.item.str.contains('after rotating outages ended')]
U=pd.concat([U,pd.DataFrame([dict(section='U_uri',item=tag+': median % by which estimate exceeds EIA-930 demand after rotating outages ended (18 Feb 12:00 to 20 Feb 00:00, shed = 0)',model='all',value=gap,n_units=len(G),note='exploratory')])],ignore_index=True)
U.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'paper1_numbers_amend5.csv'),index=False); print('post-shed gap',round(gap,1),len(G))
