import os,sys,glob,pickle,numpy as np,pandas as pd
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0,wd+'/.cache')
import amend4_lib as A
M5=A.M5; M4=A.M4
PS2=pickle.load(open(wd+'/.cache/pilot2_PS.pkl','rb')); PS2=PS2[PS2.k>=2].reset_index(drop=True)
def files_for(s):
    d='robust3000_cut' if s==0 else f'robust3000_cut_s{s}'
    return {os.path.basename(p)[:-4]:p for p in glob.glob(f'{wd}/.cache/{d}/*.pkl')}
PN=A.pseudo_rows_neural([files_for(s) for s in (0,1,2)]).sort_values(['BA','Y','k'],kind='stable').reset_index(drop=True)
assert (PS2[['BA','Y','k']].values==PN[['BA','Y','k']].values).all() and np.abs(PS2.delta.values-PN.delta.values).max()<1e-9
Q=PN.copy()
for m in ['lgbm','lgbm_lin','cdd']: Q[m+'_cut']=PS2[m+'_cut'].values; Q[m+'_ctrl']=PS2[m+'_ctrl'].values
P2=Q[Q.delta.round(6)>=2].reset_index(drop=True)
RE=pd.read_pickle(wd+'/.cache/robust_RE.pkl'); IR=pd.read_pickle(wd+'/.cache/robust_IR.pkl')
real=RE.copy(); real['opy']=real.BA+real.Y.astype(str); real['grp']=real.ev
ps=P2.copy(); ps['opy']=ps.BA+ps.Y.astype(str); ps['grp']=ps.opy+ps.date.astype(str)
for m in M5: ps[m]=ps[m+'_cut']
ir=IR.copy(); ir['opy']=ir.BA+ir.Y.astype(str); ir['grp']=ir.opy+ir.date.astype(str)
rows=[]
def add(item,value,lo=np.nan,hi=np.nan,n=np.nan,note=''): rows.append(dict(section='W_mdd',item=item,model='all',value=value,lo=lo,hi=hi,n_units=n,note=note))
METH='MDD = (1.96+0.84) x SD of the joint-bootstrap draws of the difference (pseudo minus in-range); 5% two-sided, 80% power; heat: 2000 draws seed 3, cold: 4000 draws seed 0'
res={}
for tag,mods in (('heat 5 models',M5),('heat 4 models (LightGBM excluded)',M4)):
    o=A.transfer_boot(real,ps,ir,mods,B=2000,seed=3,joint=True)
    sd=float(np.nanstd(o['diff'],ddof=1)); res[tag]=(np.nanmean(o['pseudo']),np.nanmean(o['inr']),np.nanmean(o['diff']),A.ci(o['diff']),sd)
    print(tag,'pseudo %.3f inr %.3f diff %.3f CI %s SD %.4f MDD %.3f'%(res[tag][0],res[tag][1],res[tag][2],tuple(round(x,3) for x in res[tag][3]),sd,2.8*sd))
    add(f'{tag}: SD of joint-bootstrap difference',sd,n=13,note=METH)
    add(f'{tag}: minimum detectable difference',2.8*sd,n=13,note=METH)
    add(f'{tag}: reproduced difference and joint interval',res[tag][2],*res[tag][3],13,'reproduction check')
rec,inr,P,psr,keep=A.cold_transfer(wd+'/.cache/cold',True)
o=A.transfer_boot(rec,psr,inr,M5,B=4000,seed=0,joint=True)
sd=float(np.nanstd(o['diff'],ddof=1)); print('cold 5: diff %.3f CI %s SD %.4f MDD %.3f'%(np.nanmean(o['diff']),tuple(round(x,3) for x in A.ci(o['diff'])),sd,2.8*sd))
add('cold 5 models: SD of joint-bootstrap difference',sd,n=len(keep),note=METH)
add('cold 5 models: minimum detectable difference',2.8*sd,n=len(keep),note=METH)
add('cold 5 models: reproduced difference and joint interval',float(np.nanmean(o['diff'])),*A.ci(o['diff']),len(keep),'reproduction check')
pd.DataFrame(rows).to_csv(wd+'/.cache/mdd_rows.csv',index=False)
