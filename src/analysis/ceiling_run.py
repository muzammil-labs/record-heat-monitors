import os,sys,glob,pickle,itertools,numpy as np,pandas as pd
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import amend4_lib as A
M5=A.M5; M4=A.M4
PS2=pickle.load(open(wd+'/.cache/pilot2_PS.pkl','rb')); PS2=PS2[PS2.k>=2].reset_index(drop=True)
def files_for(s):
    d='robust3000_cut' if s==0 else f'robust3000_cut_s{s}'
    return {os.path.basename(p)[:-4]:p for p in glob.glob(f'{wd}/.cache/{d}/*.pkl')}
def build_P(seed):
    Q=A.pseudo_rows_neural([files_for(seed)]).sort_values(['BA','Y','k'],kind='stable').reset_index(drop=True)
    assert (PS2[['BA','Y','k']].values==Q[['BA','Y','k']].values).all() and np.abs(PS2.delta.values-Q.delta.values).max()<1e-9
    for m in ['lgbm','lgbm_lin','cdd']: Q[m+'_cut']=PS2[m+'_cut'].values
    return Q[Q.delta.round(6)>=2].reset_index(drop=True)
PQ={s:build_P(s) for s in (0,1,2)}
opys=sorted(set(zip(PQ[0].BA,PQ[0].Y))); print('op-years',len(opys))
def pseudo_vec(s):
    return {(b,y):{m:PQ[s][(PQ[s].BA==b)&(PQ[s].Y==y)][m+'_cut'].mean() for m in M5} for b,y in opys}
PV={s:pseudo_vec(s) for s in PQ}
# real per seed
RV={s:{} for s in range(5)}
for p in sorted(glob.glob(wd+'/.cache/robust3000/*.pkl')):
    r=pickle.load(open(p,'rb')); m=r['meta']; te=r['te']; d=te.demand.values
    if (m['ba'],m['Y']) not in opys: continue
    msk=((te.temp.values-m['tmax'])>0)
    for s in range(5):
        v={nm:A.perr(r['pred'][(nm,s)],d)[msk].mean() for nm in A.NEU}
        for nm in ['lgbm','lgbm_lin','cdd']: v[nm]=A.perr(r['pred'][(nm,0)],d)[msk].mean()
        RV[s][(m['ba'],m['Y'])]=v
print('real op-years',len(RV[0]))
def rel(V,seeds,mods):
    out=[];sw=[]
    for a,b in itertools.combinations(seeds,2):
        rs=[]; ss=[]
        for o in opys:
            x=[V[a][o][m] for m in mods]; y=[V[b][o][m] for m in mods]
            rs.append(A.within_rho(np.array(x),np.array(y)))
            ss.append(np.sign(V[a][o]['eng']-V[a][o]['mlp'])!=np.sign(V[b][o]['eng']-V[b][o]['mlp']))
        out.append(np.nanmean(rs)); sw.append(np.mean(ss))
    return np.mean(out),out,np.mean(sw)
rows=[]
def add(item,model,value,note=''): rows.append(dict(section='Y_ceiling',item=item,model=model,value=value,lo=np.nan,hi=np.nan,n_units=len(opys),note=note))
res={}
for tag,mods in (('5 models',M5),('4 models (LightGBM excluded)',M4)):
    rp,rpl,swp=rel(PV,[0,1,2],mods); rr,rrl,swr=rel(RV,[0,1,2,3,4],mods)
    ceil=np.sqrt(max(rp,0)*max(rr,0)) if rp>0 and rr>0 else np.nan
    res[tag]=(rp,rr,ceil,swp,swr)
    add(f'{tag}: test-retest rho of pseudo-record ranking (single seeds, mean over 3 seed pairs)','all',rp,'within operator-year Spearman, hours >=2C past cut-off, k=2..5')
    add(f'{tag}: test-retest rho of real-record ranking (single seeds, mean over 10 seed pairs)','all',rr,'within operator-year Spearman, record hours')
    add(f'{tag}: attenuation ceiling sqrt(rel_pseudo x rel_real)','all',ceil,'single-seed reliabilities; observed transfer uses seed-averaged errors')
    add(f'{tag}: share of op-year x seed pairs where engression and L2 net swap order (pseudo)','all',swp)
    add(f'{tag}: share of op-year x seed pairs where engression and L2 net swap order (real)','all',swr)
    print(tag,'rel_pseudo %.3f (%s) rel_real %.3f ceiling %.3f swap pseudo %.3f real %.3f'%(rp,np.round(rpl,2),rr,ceil,swp,swr))
# eng<mlp share per seed
for nm,V,seeds in (('pseudo',PV,[0,1,2]),('real',RV,range(5))):
    sh=[np.mean([V[s][o]['eng']<V[s][o]['mlp'] for o in opys]) for s in seeds]
    add(f'share of operator-years where engression error < L2 net error ({nm}), per seed','all',float(np.mean(sh)),'per-seed values: '+', '.join(f'{x:.2f}' for x in sh))
    print(nm,'eng<mlp share per seed',np.round(sh,2))
out=pd.DataFrame(rows); out.to_csv(wd+'/.cache/ceiling_rows.csv',index=False)
