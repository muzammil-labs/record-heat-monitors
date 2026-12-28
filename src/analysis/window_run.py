import os, sys, pickle, time, numpy as np
wd = os.environ.get('RHM_WORKDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); sys.path.insert(0, wd + '/.cache')
import pilot2_lib as L

def run(panel, ba, Y, W, steps=3000, seeds=(0, 1, 2, 3, 4)):
    out = wd + f'/.cache/window/W{W}_{ba}_{Y}.pkl'
    if os.path.exists(out):
        return
    os.makedirs(wd + '/.cache/window', exist_ok=True)
    d = L.build(panel, ba); tr = d[(d.year >= Y - W) & (d.year <= Y - 1)]; te = d[(d.year == Y) & d.month.between(5, 9)]
    res = {'meta': dict(ba=ba, Y=Y, W=W, tmax=float(tr.temp.max()), steps=steps, seeds=list(seeds)),
           'te': te[['temp', 'demand', 'fcst', 'date']].copy(), 'pred': {}}
    t0 = time.time()
    for s in seeds:
        res['pred'][('mlp', s)] = np.asarray(L.fit_mlp(tr, s, steps)(te))
        res['pred'][('eng', s)] = np.asarray(L.fit_eng(tr, s, steps)(te))
    for nm, fn in [('lgbm', L.fit_lgbm), ('lgbm_lin', L.fit_lgbm_lin), ('cdd', L.fit_cdd)]:
        res['pred'][(nm, 0)] = np.asarray(fn(tr)(te))
    pickle.dump(res, open(out, 'wb'))
    print(f'W{W} {ba} {Y} {round(time.time() - t0)} s', flush=True)
