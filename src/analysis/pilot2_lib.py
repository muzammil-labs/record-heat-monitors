
import os, numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn, warnings, time
warnings.filterwarnings('ignore')
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import norm
wd=os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))
hol=set(USFederalHolidayCalendar().holidays('2017-01-01','2025-12-31').date)
FEATS=['temp','rh','hour','dow','month','hol','t1','t2','t3','dmax','dem48','dem168','trend']
OPYEARS=[('AZPS',2023),('BPAT',2021),('CISO',2022),('DUK',2022),('ERCO',2022),('ERCO',2023),('NEVP',2021),('NEVP',2024),('PACW',2021),('PGE',2021),('PNM',2021),('SCL',2021),('SRP',2023)]

def load_panel(): return pd.read_pickle(wd+'/.cache/panel.pkl')

def build(panel,ba):
    d=panel[panel.BA==ba].set_index('ts').sort_index()
    d=d[~d.index.duplicated()]
    d=d.reindex(pd.date_range(d.index.min(),d.index.max(),freq='h'))
    d.loc[d.demand<=0,'demand']=np.nan
    for k in (1,2,3): d[f't{k}']=d.temp.shift(k)
    d['dem48']=d.demand.shift(48); d['dem168']=d.demand.shift(168)
    d=d[d.local.notna()].copy()
    d['date']=d.local.dt.date
    d['dmax']=d.groupby('date').temp.transform('max')
    d['hour']=d.local.dt.hour; d['dow']=d.local.dt.dayofweek; d['month']=d.local.dt.month
    d['hol']=d.date.isin(hol).astype(int)
    d['trend']=(d.index-pd.Timestamp('2018-01-01')).days/365.25
    d['year']=d.index.year
    return d[d.demand.notna()&d.temp.notna()]

LGBP=dict(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.9,n_jobs=1,verbose=-1)
def fit_lgbm(tr,seed=0):
    m=lgb.LGBMRegressor(random_state=seed,**LGBP).fit(tr[FEATS],tr.demand); return lambda d:m.predict(d[FEATS])
def fit_lgbm_lin(tr,seed=0):
    p=dict(LGBP); p.update(n_estimators=250,num_leaves=15,linear_tree=True,linear_lambda=1.0)
    m=lgb.LGBMRegressor(random_state=seed,**p).fit(tr[FEATS],tr.demand); return lambda d:m.predict(d[FEATS])

class CDD:
    """cooling-degree regression: hinge in temperature (balance point by grid) + calendar + lags, OLS"""
    def design(s,d,T0):
        hot=np.maximum(d.temp.values-T0,0); cold=np.maximum(T0-d.temp.values,0); dhot=np.maximum(d.dmax.values-T0,0)
        hw=(d.hour.values*2+(d.dow.values>=5)).astype(int)
        H=np.eye(48)[hw][:,1:]; M=np.eye(13)[d.month.values.astype(int)][:,2:]
        l48=d.dem48.fillna(s.m48).values; l168=d.dem168.fillna(s.m168).values
        return np.column_stack([np.ones(len(d)),hot,cold,dhot,d.rh.values*hot/100,d.trend.values,d.hol.values,l48,l168,H,M])
    def fit(s,tr):
        s.m48=tr.dem48.median(); s.m168=tr.dem168.median(); y=tr.demand.values; best=None
        for T0 in range(10,27,2):
            A=s.design(tr,T0); b=np.linalg.lstsq(A,y,rcond=None)[0]; r=((A@b-y)**2).sum()
            if best is None or r<best[0]: best=(r,T0,b)
        s.T0,s.b=best[1],best[2]; return s
    def predict(s,d): return s.design(d,s.T0)@s.b
def fit_cdd(tr,seed=0):
    m=CDD().fit(tr); return m.predict

def prep_nn(tr):
    med=tr[FEATS].median(); mu=tr[FEATS].fillna(med).mean(); sd=tr[FEATS].fillna(med).std().replace(0,1)
    f=lambda d:((d[FEATS].fillna(med)-mu)/sd).values.astype('float32')
    return f
def mkmlp(d,h=100):
    return nn.Sequential(nn.Linear(d,h),nn.BatchNorm1d(h),nn.ReLU(),nn.Linear(h,h),nn.BatchNorm1d(h),nn.ReLU(),nn.Linear(h,1))
def fit_mlp(tr,seed=0,steps=800):
    torch.manual_seed(seed); torch.set_num_threads(1)
    f=prep_nn(tr); X=torch.tensor(f(tr)); ym,ys=tr.demand.mean(),tr.demand.std(); y=torch.tensor(((tr.demand-ym)/ys).values.astype('float32'))[:,None]
    net=mkmlp(X.shape[1]); opt=torch.optim.Adam(net.parameters(),1e-3); n=len(X); g=torch.Generator().manual_seed(seed)
    net.train()
    for i in range(steps):
        idx=torch.randint(0,n,(1024,),generator=g); opt.zero_grad(); l=((net(X[idx])-y[idx])**2).mean(); l.backward(); opt.step()
    net.eval()
    def pred(d):
        with torch.no_grad(): return net(torch.tensor(f(d))).numpy()[:,0]*ys+ym
    return pred
def fit_eng(tr,seed=0,steps=800):
    from engression import engression as E
    torch.manual_seed(seed); torch.set_num_threads(1); np.random.seed(seed)
    f=prep_nn(tr); X=torch.tensor(f(tr)); y=torch.tensor(tr.demand.values.astype('float32'))[:,None]
    spe=int(np.ceil(len(X)/1024)); ep=int(np.ceil(steps/spe))
    m=E(X,y,num_layer=3,hidden_dim=100,noise_dim=100,num_epochs=ep,batch_size=1024,lr=1e-3,device='cpu',verbose=False)
    def pred(d): return m.predict(torch.tensor(f(d)),target='mean',sample_size=100).numpy()[:,0]
    return pred

# ---- univariate pre-additive model for delta* (training data only) ----
def calendar_adjust(tr):
    def D(d):
        hw=(d.hour.values*2+(d.dow.values>=5)).astype(int); H=np.eye(48)[hw]
        return np.column_stack([H,d.hol.values,d.trend.values])
    A=D(tr); y=np.log(tr.demand.values); b=np.linalg.lstsq(A,y,rcond=None)[0]
    return y-A@b
class PreANM(nn.Module):
    def __init__(s):
        super().__init__()
        s.g=nn.Sequential(nn.Linear(1,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
        s.beta=nn.Parameter(torch.zeros(1)); s.pa=nn.Parameter(torch.tensor(0.0)); s.pb=nn.Parameter(torch.tensor(-1.0)); s.pc=nn.Parameter(torch.tensor(0.0))
    def h(s,z):
        a=nn.functional.softplus(s.pa); b=nn.functional.softplus(s.pb); c=nn.functional.softplus(s.pc)
        return a*z+b*torch.sinh(c*z)
    def forward(s,x,z): return s.g(x+s.h(z))+s.beta*x
def fit_delta_star(tr,seed=0,steps=1500):
    torch.manual_seed(seed); torch.set_num_threads(1)
    T=tr.temp.values.astype('float32'); mu,sd=T.mean(),T.std(); x=torch.tensor(((T-mu)/sd)[:,None])
    ya=calendar_adjust(tr); ym,ys=ya.mean(),ya.std(); y=torch.tensor(((ya-ym)/ys).astype('float32'))[:,None]
    net=PreANM(); opt=torch.optim.Adam(net.parameters(),3e-3); n=len(x)
    for i in range(steps):
        idx=torch.randint(0,n,(2048,)); xb,yb=x[idx],y[idx]
        z1=torch.randn(len(idx),1); z2=torch.randn(len(idx),1)
        p1=net(xb,z1); p2=net(xb,z2)
        loss=(yb-p1).abs().mean()/2+(yb-p2).abs().mean()/2-0.5*(p1-p2).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): eta_s=float(net.h(torch.tensor(1.959964)))
    return eta_s*sd, float(loss), T.max()
