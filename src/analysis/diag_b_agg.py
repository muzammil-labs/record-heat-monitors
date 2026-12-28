import glob, pickle, os, numpy as np, pandas as pd

wd = os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))
M = ['mlp', 'eng']


def per_opyear(files, key):
    rows = []
    for p in files:
        r = pickle.load(open(p, 'rb')); te = r['te']; m = r['meta']; dem = te.demand.values; tmax = m['tmax']
        rec = (te.temp > tmax).values; inr = ((te.temp <= tmax) & (te.temp > tmax - 5)).values
        for nm in M:
            e = np.mean([np.abs(r['pred'][(nm, s)] - dem) / dem * 100 for s in m['seeds']], axis=0)
            rows.append(dict(variant=key, BA=m['ba'], Y=m['Y'], model=nm, inr=e[inr].mean(), rec=e[rec].mean() if rec.any() else np.nan,
                             n_rec=int(rec.sum()), n_inr=int(inr.sum()), rec_sum=e[rec].sum(), inr_sum=e[inr].sum()))
    return pd.DataFrame(rows)


def load():
    out = []
    for v in ('B1', 'B2'):
        out.append(per_opyear(sorted(glob.glob(f'{wd}/.cache/diagb/{v}_*.pkl')), v))
    out.append(per_opyear(sorted(glob.glob(f'{wd}/.cache/window/W1_*.pkl')), 'current'))
    return pd.concat(out, ignore_index=True)


def summarize(D):
    rows = []
    for (v, nm), g in D.groupby(['variant', 'model']):
        rows.append(dict(section='B_inrange_hot_error', item=v, model=nm, value=g.inr.median(), lo=g.inr.min(), hi=g.inr.max(), n_units=len(g),
                         note='median over operator-years of per-op-year mean error %; lo/hi = min/max'))
        rows.append(dict(section='B_inrange_hot_error_pooled', item=v, model=nm, value=g.inr_sum.sum() / g.n_inr.sum(), n_units=len(g), note='pooled over hours'))
        gr = g[g.n_rec > 0]
        rows.append(dict(section='B_real_record_error_pooled', item=v, model=nm, value=gr.rec_sum.sum() / gr.n_rec.sum(), n_units=len(gr), note='pooled over %d record hours' % gr.n_rec.sum()))
        rows.append(dict(section='B_ops_inrange_below_6pct', item=v, model=nm, value=float((g.inr < 6).sum()), n_units=len(g), note='count of op-years'))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    D = load()
    print(D.groupby(['variant']).size())
    S = summarize(D)
    pd.set_option('display.width', 200)
    print(S.round(2).to_string())
