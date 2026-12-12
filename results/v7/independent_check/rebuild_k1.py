"""Rebuild host NCM(aug) new-class accuracy at K1 and K5 for all folds from binary features + recorded shots (no exp/ code)."""
import json, numpy as np
from scipy import stats
ROOT = '/home/umut/DEV/Radar-Classification'
def tie_credit(S, y):
    ism = S == S.max(1, keepdims=True); return ism[np.arange(len(y)), y] / ism.sum(1)
out = {1: [], 5: []}
for fo in range(8):
    f = np.load(f'{ROOT}/runs_v7/EOC_f{fo}/feat/f_clite.npz'); y = f['yte']; new = y >= 35
    d = json.load(open(f'{ROOT}/runs_v7/EOC_f{fo}/host/host_aug.json'))
    Ftr, ytr = f['Ftr'].astype(np.float64), f['ytr']
    Xn = f['Fte'].astype(np.float64); Xn /= np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-12)
    B = np.stack([Ftr[ytr == c].mean(0) for c in range(35)])
    for Kq in (1, 5):
        runs = [r for r in d['runs'] if r['K'] == Kq and r['mode'] == 'step' and r['shot_mode'] == 'acq']
        assert sorted(r['rep'] for r in runs) == list(range(30))
        v = []
        for run in runs:
            N = [np.concatenate([f['Fnp'][run['shots'][str(c)]], f['Fnp_aug'][run['shots'][str(c)]].reshape(-1, 2048)]).astype(np.float64).mean(0) for c in range(35, 40)]
            assert all(len(run['shots'][str(c)]) == Kq for c in range(35, 40))
            P = np.concatenate([B, np.stack(N)]); P /= np.linalg.norm(P, axis=1, keepdims=True)
            v.append(100*tie_credit(Xn @ P.T, y)[new].mean())
        out[Kq].append(np.mean(v))
    print(fo, out[1][-1], out[5][-1], flush=True)
k1, k5 = np.array(out[1]), np.array(out[5]); dd = k5 - k1
infl = np.sqrt(1/8 + 0.125/0.875); T = dd.mean()/(dd.std(ddof=1)*infl)
print('S5(b) rebuilt: mean', dd.mean(), 'T', T, 'p', stats.t.sf(T, 7))
h = k5 - 2.5; print('S5(a) rebuilt LB', h.mean() - stats.t.ppf(0.975, 7)*h.std(ddof=1)*infl)
