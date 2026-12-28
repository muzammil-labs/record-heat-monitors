"""Analysis B (AMENDMENT-3): refit one-year L2 net and engression with the trend feature
removed (B1) or clipped to its training maximum at test time (B2). Usage: python diag_b_run.py SHARD NSHARDS"""
import os, sys, pickle, time, numpy as np, pandas as pd

wd = os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work'))
sys.path.insert(0, wd + '/.cache')
import pilot2_lib as L

SEEDS = (0, 1, 2, 3, 4)
STEPS = 3000
FEATS_ALL = list(L.FEATS)
OPYRS = sorted(os.path.basename(p)[3:-4] for p in os.listdir(wd + '/.cache/window') if p.startswith('W1_'))


def run(panel, ba, Y, variant):
    out = f'{wd}/.cache/diagb/{variant}_{ba}_{Y}.pkl'
    if os.path.exists(out):
        return
    os.makedirs(wd + '/.cache/diagb', exist_ok=True)
    d = L.build(panel, ba)
    tr = d[(d.year >= Y - 1) & (d.year <= Y - 1)].copy()
    te = d[(d.year == Y) & d.month.between(5, 9)].copy()
    if variant == 'B1':
        L.FEATS[:] = [f for f in FEATS_ALL if f != 'trend']
    else:
        L.FEATS[:] = FEATS_ALL
        te['trend'] = np.minimum(te['trend'], tr['trend'].max())
    res = {'meta': dict(ba=ba, Y=Y, variant=variant, tmax=float(tr.temp.max()), steps=STEPS, seeds=list(SEEDS), feats=list(L.FEATS)),
           'te': te[['temp', 'demand', 'fcst', 'date']].copy(), 'pred': {}}
    t0 = time.time()
    for s in SEEDS:
        res['pred'][('mlp', s)] = np.asarray(L.fit_mlp(tr, s, STEPS)(te))
        res['pred'][('eng', s)] = np.asarray(L.fit_eng(tr, s, STEPS)(te))
    L.FEATS[:] = FEATS_ALL
    pickle.dump(res, open(out, 'wb'))
    print(variant, ba, Y, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    panel = L.load_panel()
    jobs = [(k.split('_')[0], int(k.split('_')[1]), v) for k in OPYRS for v in ('B1', 'B2')]
    for i, (ba, Y, v) in enumerate(jobs):
        if i % n == shard:
            run(panel, ba, Y, v)
    print('shard', shard, 'done', flush=True)
